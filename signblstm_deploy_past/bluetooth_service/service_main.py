from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

from bt_api import BluetoothApi, TextCodec
from bt_ipc import IpcConfig, IpcServer
from bt_resource_manager import InstanceLock, default_lock_path, wait_for_file_disappear
from bt_stack import BleGattConfig, BleStack


UINT32_MOD = 2**32
FRAME_FIELD_COUNT = 72
IMU_FIELD_COUNT = 69


@dataclass
class BleFrame:
    timestamp_ms: int
    hand_type: str
    frame_seq: int
    imu: list[int]
    local_timestamp: float
    interpolated: bool = False


@dataclass
class PairedSample:
    frame_seq: int
    left: BleFrame
    right: BleFrame
    interpolated: bool


def parse_frame(text: str, local_ts: float) -> Optional[BleFrame]:
    log = logging.getLogger("ble_parser")
    if not text.startswith("[DATA]"):
        log.warning("discard frame without [DATA] prefix: %r", text)
        return None

    body = text[len("[DATA]") :]
    parts = body.split(",")
    if len(parts) != FRAME_FIELD_COUNT:
        log.warning("discard frame with invalid field count: got=%d text=%r", len(parts), text)
        return None

    try:
        timestamp_ms = int(parts[0])
        hand_type = parts[1]
        frame_seq = int(parts[2]) % UINT32_MOD
        if hand_type not in ("left", "right"):
            log.warning("discard frame with invalid hand_type: %r", hand_type)
            return None
        imu = [int(value) for value in parts[3:]]
    except ValueError as exc:
        log.warning("discard frame with parse error: %s text=%r", exc, text)
        return None

    if len(imu) != IMU_FIELD_COUNT:
        log.warning("discard frame with invalid imu count: got=%d", len(imu))
        return None

    return BleFrame(
        timestamp_ms=timestamp_ms,
        hand_type=hand_type,
        frame_seq=frame_seq,
        imu=imu,
        local_timestamp=local_ts,
    )


def seq_distance(a: int, b: int) -> int:
    delta = (b - a) % UINT32_MOD
    if delta < 2**31:
        return delta
    return delta - UINT32_MOD


def interpolate_frame(prev: BleFrame, next_frame: BleFrame, seq: int) -> BleFrame:
    total = seq_distance(prev.frame_seq, next_frame.frame_seq)
    if total <= 0:
        raise ValueError("invalid interpolation range")

    step = seq_distance(prev.frame_seq, seq)
    t = step / total
    imu = [
        int(round(left + (right - left) * t))
        for left, right in zip(prev.imu, next_frame.imu)
    ]
    timestamp_ms = int(round(prev.timestamp_ms + (next_frame.timestamp_ms - prev.timestamp_ms) * t))
    return BleFrame(
        timestamp_ms=timestamp_ms,
        hand_type=prev.hand_type,
        frame_seq=seq % UINT32_MOD,
        imu=imu,
        local_timestamp=(prev.local_timestamp + next_frame.local_timestamp) / 2.0,
        interpolated=True,
    )


class FrameBuffer:
    MAX_SIZE = 128

    def __init__(self, hand: str) -> None:
        self.hand = hand
        self._frames: dict[int, BleFrame] = {}
        self._seq_order: Deque[int] = deque()
        self._use_ts_fallback = False
        self._last_seq: Optional[int] = None
        self._log = logging.getLogger(f"frame_buffer.{hand}")

    def add(self, frame: BleFrame) -> None:
        if frame.frame_seq in self._frames:
            self._log.warning("duplicate frame_seq on %s: %u", self.hand, frame.frame_seq)
            self._use_ts_fallback = True
            return

        if self._last_seq is not None and seq_distance(self._last_seq, frame.frame_seq) < -10:
            self._log.warning(
                "severely out-of-order frame on %s: last=%u got=%u",
                self.hand,
                self._last_seq,
                frame.frame_seq,
            )
            self._use_ts_fallback = True

        self._frames[frame.frame_seq] = frame
        self._seq_order.append(frame.frame_seq)
        while len(self._frames) > self.MAX_SIZE:
            oldest = self.oldest_seq()
            if oldest is None:
                break
            self.pop(oldest)
        self._last_seq = frame.frame_seq

    def get(self, seq: int) -> Optional[BleFrame]:
        return self._frames.get(seq)

    def pop(self, seq: int) -> Optional[BleFrame]:
        frame = self._frames.pop(seq, None)
        while self._seq_order and self._seq_order[0] not in self._frames:
            self._seq_order.popleft()
        while self._seq_order and self._seq_order[-1] not in self._frames:
            self._seq_order.pop()
        return frame

    def oldest_seq(self) -> Optional[int]:
        while self._seq_order and self._seq_order[0] not in self._frames:
            self._seq_order.popleft()
        return self._seq_order[0] if self._seq_order else None

    def newest_seq(self) -> Optional[int]:
        while self._seq_order and self._seq_order[-1] not in self._frames:
            self._seq_order.pop()
        return self._seq_order[-1] if self._seq_order else None

    def clear(self) -> None:
        self._frames.clear()
        self._seq_order.clear()
        self._use_ts_fallback = False
        self._last_seq = None


class PairAligner:
    INTERP_MAX_GAP = 3
    TS_FALLBACK_MAX_SEQ_OFFSET = 8
    TS_FALLBACK_MAX_DELTA_S = 1.0

    def __init__(self) -> None:
        self.left = FrameBuffer("left")
        self.right = FrameBuffer("right")
        self._pairs: Deque[PairedSample] = deque(maxlen=256)
        self._log = logging.getLogger("pair_aligner")

    def add_frame(self, frame: BleFrame) -> None:
        if frame.hand_type == "left":
            self.left.add(frame)
        else:
            self.right.add(frame)
        self._try_align()

    def _buffer_target(self, left_seq: int, right_seq: int) -> int:
        # Take the older seq so both sides can reach the target without large gaps.
        return left_seq if seq_distance(left_seq, right_seq) >= 0 else right_seq

    def _nearest_by_timestamp(
        self,
        source: FrameBuffer,
        other: FrameBuffer,
        max_delta_s: Optional[float] = None,
    ) -> Optional[PairedSample]:
        src_seq = source.oldest_seq()
        if src_seq is None:
            return None
        src_frame = source.get(src_seq)
        if src_frame is None:
            return None

        candidates = list(other._frames.values())
        if not candidates:
            return None

        match = min(candidates, key=lambda frame: abs(frame.local_timestamp - src_frame.local_timestamp))
        delta_s = abs(match.local_timestamp - src_frame.local_timestamp)
        if max_delta_s is not None and delta_s > max_delta_s:
            return None

        source.pop(src_frame.frame_seq)
        other.pop(match.frame_seq)
        left = src_frame if src_frame.hand_type == "left" else match
        right = match if src_frame.hand_type == "left" else src_frame
        return PairedSample(
            frame_seq=left.frame_seq if src_frame.hand_type == "left" else right.frame_seq,
            left=left,
            right=right,
            interpolated=left.interpolated or right.interpolated,
        )

    def _find_interp_neighbors(
        self, buffer: FrameBuffer, target_seq: int
    ) -> Optional[Tuple[BleFrame, BleFrame, int]]:
        prev_frame: Optional[BleFrame] = None
        next_frame: Optional[BleFrame] = None
        prev_dist: Optional[int] = None
        next_dist: Optional[int] = None

        for seq, frame in buffer._frames.items():
            to_target = seq_distance(seq, target_seq)
            if to_target > 0 and (prev_dist is None or to_target < prev_dist):
                prev_frame = frame
                prev_dist = to_target
            elif to_target < 0:
                forward = -to_target
                if next_dist is None or forward < next_dist:
                    next_frame = frame
                    next_dist = forward

        if prev_frame is None or next_frame is None:
            return None

        total_gap = seq_distance(prev_frame.frame_seq, next_frame.frame_seq) - 1
        if total_gap < 1:
            return None
        return prev_frame, next_frame, total_gap

    def _pair_from_seq(self, target_seq: int) -> bool:
        left_frame = self.left.get(target_seq)
        right_frame = self.right.get(target_seq)

        if left_frame is not None and right_frame is not None:
            left_frame = self.left.pop(target_seq)
            right_frame = self.right.pop(target_seq)
            if left_frame is None or right_frame is None:
                return False
            self._pairs.append(
                PairedSample(
                    frame_seq=target_seq,
                    left=left_frame,
                    right=right_frame,
                    interpolated=left_frame.interpolated or right_frame.interpolated,
                )
            )
            return True

        missing = self.left if left_frame is None else self.right
        present = self.right if missing is self.left else self.left
        present_frame = present.get(target_seq)
        if present_frame is None:
            return False

        neighbors = self._find_interp_neighbors(missing, target_seq)
        if neighbors is None:
            return False

        prev_frame, next_frame, gap = neighbors
        if gap > self.INTERP_MAX_GAP:
            self._log.warning(
                "skip interpolation on %s: target=%u gap=%d exceeds max=%d",
                missing.hand,
                target_seq,
                gap,
                self.INTERP_MAX_GAP,
            )
            return False

        synthesized = interpolate_frame(prev_frame, next_frame, target_seq)
        present_frame = present.pop(target_seq)
        if present_frame is None:
            return False

        if missing is self.left:
            left_frame = synthesized
            right_frame = present_frame
        else:
            left_frame = present_frame
            right_frame = synthesized

        self._pairs.append(
            PairedSample(
                frame_seq=target_seq,
                left=left_frame,
                right=right_frame,
                interpolated=True,
            )
        )
        return True

    def _try_align(self) -> None:
        while True:
            if self.left._use_ts_fallback or self.right._use_ts_fallback:
                pair = self._nearest_by_timestamp(self.right, self.left)
                if pair is None:
                    pair = self._nearest_by_timestamp(self.left, self.right)
                if pair is None:
                    return
                self._pairs.append(pair)
                continue

            left_seq = self.left.oldest_seq()
            right_seq = self.right.oldest_seq()
            if left_seq is None or right_seq is None:
                return

            target_seq = self._buffer_target(left_seq, right_seq)
            if not self._pair_from_seq(target_seq):
                seq_gap = abs(seq_distance(left_seq, right_seq))
                if seq_gap <= self.TS_FALLBACK_MAX_SEQ_OFFSET:
                    pair = self._nearest_by_timestamp(
                        self.right,
                        self.left,
                        self.TS_FALLBACK_MAX_DELTA_S,
                    )
                    if pair is None:
                        pair = self._nearest_by_timestamp(
                            self.left,
                            self.right,
                            self.TS_FALLBACK_MAX_DELTA_S,
                        )
                    if pair is not None:
                        self._log.warning(
                            "paired by timestamp fallback: left_seq=%u right_seq=%u gap=%d",
                            left_seq,
                            right_seq,
                            seq_gap,
                        )
                        self._pairs.append(pair)
                        continue
                return

    def fetch_pair(self) -> Optional[PairedSample]:
        if not self._pairs:
            return None
        return self._pairs.popleft()

    def pending_count(self) -> int:
        return len(self._pairs)

    def clear(self) -> None:
        self.left.clear()
        self.right.clear()
        self._pairs.clear()


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


@dataclass
class TargetConfig:
    id: str
    device_name: str
    device_address: str
    scan_timeout_s: float
    connect_timeout_s: float
    reconnect_interval_s: float
    gatt: BleGattConfig
    adapter: str = "hci0"


@dataclass
class AppConfig:
    targets: List[TargetConfig]
    codec: TextCodec
    ipc: IpcConfig
    log_level: str = "INFO"


def load_config(path: str) -> AppConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    encoding = raw.get("encoding", {})
    ipc = raw.get("ipc", {})
    logging_cfg = raw.get("logging", {})

    targets_raw = raw.get("targets", [])
    if not isinstance(targets_raw, list) or not targets_raw:
        raise ValueError("config must contain non-empty array: targets")

    targets: List[TargetConfig] = []
    for t in targets_raw:
        if not isinstance(t, dict):
            raise ValueError("each targets[] entry must be an object")

        tid = str(t.get("id", "")).strip()
        if not tid:
            raise ValueError("each targets[] entry must have non-empty 'id'")

        gatt = t.get("gatt", {})
        if not isinstance(gatt, dict):
            raise ValueError(f"targets[{tid}].gatt must be an object")

        targets.append(
            TargetConfig(
                id=tid,
                device_name=str(t.get("device_name", "")).strip(),
                device_address=str(t.get("device_address", "")).strip(),
                scan_timeout_s=float(t.get("scan_timeout_s", 8)),
                connect_timeout_s=float(t.get("connect_timeout_s", 15)),
                reconnect_interval_s=float(t.get("reconnect_interval_s", 3)),
                adapter=str(t.get("adapter", "hci0")),
                gatt=BleGattConfig(
                    service_uuid=str(gatt.get("service_uuid", "")).strip(),
                    tx_char_uuid=str(gatt.get("tx_char_uuid", "")).strip(),
                    rx_char_uuid=str(gatt.get("rx_char_uuid", "")).strip(),
                    write_with_response=bool(gatt.get("write_with_response", True)),
                ),
            )
        )

    # Ensure ids are unique.
    ids = [t.id for t in targets]
    if len(set(ids)) != len(ids):
        raise ValueError("targets[].id must be unique")

    return AppConfig(
        targets=targets,
        codec=TextCodec(
            codec=str(encoding.get("codec", "utf-8")),
            newline=str(encoding.get("newline", "\n")),
        ),
        ipc=IpcConfig(
            unix_socket_path=str(ipc.get("unix_socket_path", "/run/bluetooth_service.sock")),
            tcp_host=str(ipc.get("tcp_host", "127.0.0.1")),
            tcp_port=int(ipc.get("tcp_port", 8765)),
        ),
        log_level=str(logging_cfg.get("level", "INFO")),
    )


async def _connect_loop(stack: BleStack, reconnect_interval_s: float, label: str) -> None:
    log = logging.getLogger("bluetooth_service")
    while True:
        try:
            await stack.ensure_connected()
            await stack.wait_disconnected()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.warning("BLE loop error (%s): %s", label, e)
        await asyncio.sleep(reconnect_interval_s)


async def _announce_when_all_connected(
    stacks: Dict[str, BleStack],
    apis: Dict[str, BluetoothApi],
    *,
    text: str = "蓝牙已连接",
    stable_s: float = 2.0,
    cooldown_s: float = 30.0,
) -> None:
    log = logging.getLogger("bluetooth_service")
    left_targets = [tid for tid in sorted(apis.keys()) if "IMU-L" in tid]
    target = left_targets[0] if left_targets else (sorted(apis.keys())[0] if apis else "")
    if not target:
        log.warning("skip connected announcement: no BLE target configured")
        return

    stable_since: Optional[float] = None
    announced_for_current_connection = False
    last_announce_ts = 0.0

    while True:
        now = time.monotonic()
        all_connected = bool(stacks) and all(stack.is_connected for stack in stacks.values())
        target_sendable = target in stacks and stacks[target].can_send

        if all_connected and target_sendable:
            if stable_since is None:
                stable_since = now
            stable_long_enough = (now - stable_since) >= max(0.0, float(stable_s))
            cooldown_ok = (now - last_announce_ts) >= max(0.0, float(cooldown_s))
            if stable_long_enough and not announced_for_current_connection and cooldown_ok:
                try:
                    await apis[target].send_text(text, add_newline=False)
                    last_announce_ts = now
                    announced_for_current_connection = True
                    log.info("sent connected announcement to %s: %s", target, text)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    log.warning("connected announcement failed (%s): %s", target, exc)
        else:
            stable_since = None
            announced_for_current_connection = False

        await asyncio.sleep(0.5)


async def _run(cfg: AppConfig) -> None:
    log = logging.getLogger("bluetooth_service")

    # Build per-target stacks/APIs.
    stacks: Dict[str, BleStack] = {}
    apis: Dict[str, BluetoothApi] = {}
    aligner = PairAligner()

    for t in cfg.targets:
        stack = BleStack(
            target_name=t.device_name,
            target_address=t.device_address,
            scan_timeout_s=t.scan_timeout_s,
            connect_timeout_s=t.connect_timeout_s,
            gatt=t.gatt,
            adapter=t.adapter,
        )
        api = BluetoothApi(stack, cfg.codec)

        async def _on_msg(text: str, tid: str = t.id) -> None:
            frame = parse_frame(text, time.monotonic())
            if frame is None:
                return
            expected = "left" if "IMU-L" in tid else "right" if "IMU-R" in tid else None
            if expected and frame.hand_type != expected:
                log.warning(
                    "hand_type mismatch: adapter=%s expected=%s got=%s",
                    tid,
                    expected,
                    frame.hand_type,
                )
            aligner.add_frame(frame)
            if aligner.pending_count() > 0:
                log.debug("pair ready, pending=%d", aligner.pending_count())
            await asyncio.sleep(0)

        api.on_message(_on_msg)

        stacks[t.id] = stack
        apis[t.id] = api

    async def handle_ipc(req: Dict[str, Any]) -> Dict[str, Any]:
        cmd = str(req.get("cmd", "")).lower()

        if cmd in ("ping", "health"):
            return {
                "status": "ok",
                "targets": {
                    tid: {
                        "ble_connected": stacks[tid].is_connected,
                        "can_send": stacks[tid].can_send,
                    }
                    for tid in sorted(stacks.keys())
                },
            }

        if cmd == "send":
            text = req.get("text", "")
            if not isinstance(text, str):
                raise ValueError("'text' must be a string")

            add_newline = bool(req.get("add_newline", True))
            target: Optional[str] = None
            if "target" in req and req.get("target") is not None:
                target = str(req.get("target", "")).strip()

            if target:
                if target not in apis:
                    raise ValueError(f"unknown target id: {target}")
                if not stacks[target].can_send:
                    raise ValueError(f"target '{target}' is receive-only (no tx_char_uuid)")
                await apis[target].send_text(text, add_newline=add_newline)
                return {"sent": len(text), "targets": [target]}

            # No target => broadcast to all send-capable targets.
            sendable = [tid for tid in sorted(apis.keys()) if stacks[tid].can_send]
            if not sendable:
                raise ValueError("no send-capable targets configured")

            await asyncio.gather(
                *[apis[tid].send_text(text, add_newline=add_newline) for tid in sendable]
            )
            return {"sent": len(text), "targets": sendable}

        if cmd == "op_cmd":
            op = str(req.get("op", "")).strip().lower()
            target_raw = str(req.get("target", "both")).strip()
            target_key = target_raw.lower()

            op_map = {
                "start": "CMD:START",
                "stop": "CMD:STOP",
                "reset_seq": "CMD:RESET_SEQ",
                "reset-seq": "CMD:RESET_SEQ",
            }
            if op not in op_map:
                raise ValueError(f"unknown op: {op}. Allowed: start, stop, reset_seq")

            command_text = op_map[op]

            if target_key in ("left", "right"):
                expected = "IMU-L" if target_key == "left" else "IMU-R"
                resolved = [tid for tid in sorted(apis.keys()) if expected in tid]
                if not resolved:
                    raise ValueError(f"no target found for: {target_raw}")
            elif target_key == "both":
                resolved = sorted(apis.keys())
            elif target_raw in apis:
                resolved = [target_raw]
            else:
                raise ValueError(f"unknown target: {target_raw}")

            sendable = [tid for tid in sorted(apis.keys()) if stacks[tid].can_send]
            targets = [t for t in resolved if t in sendable]
            if not targets:
                raise ValueError("no send-capable targets resolved")

            await asyncio.gather(
                *[apis[tid].send_text(command_text, add_newline=True) for tid in targets]
            )
            return {
                "status": "ok",
                "op": op,
                "command": command_text,
                "targets": targets,
            }

        if cmd == "fetch_pair":
            sample = aligner.fetch_pair()
            if sample is None:
                return {"status": "ok", "pair": None}
            return {
                "status": "ok",
                "pair": {
                    "frame_seq": sample.frame_seq,
                    "interpolated": sample.interpolated,
                    "left": {
                        "timestamp_ms": sample.left.timestamp_ms,
                        "frame_seq": sample.left.frame_seq,
                        "imu": sample.left.imu,
                    },
                    "right": {
                        "timestamp_ms": sample.right.timestamp_ms,
                        "frame_seq": sample.right.frame_seq,
                        "imu": sample.right.imu,
                    },
                },
            }

        if cmd in ("clear", "clear_pairs", "reset_buffer"):
            aligner.clear()
            return {
                "status": "ok",
                "cleared": True,
            }

        raise ValueError(f"unknown cmd: {cmd}")

    ipc_server = IpcServer(cfg.ipc, handle_ipc)
    await ipc_server.start()

    # Keep all targets connected.
    tasks = [
        asyncio.create_task(_connect_loop(stacks[t.id], t.reconnect_interval_s, t.id))
        for t in cfg.targets
    ]
    # Do not inject status text into the ArtPi command channel. The same
    # writable characteristic carries CMD:* control messages, so unsolicited
    # text can corrupt the receiver's line-oriented parser.

    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def main_async() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    cfg_path = os.environ.get("BT_SERVICE_CONFIG", os.path.join(here, "service_config.json"))
    cfg = load_config(cfg_path)

    _setup_logging(cfg.log_level)
    log = logging.getLogger("bluetooth_service")
    log.info("config: %s", cfg_path)
    log.info("targets: %s", [t.id for t in cfg.targets])

    lock_path = default_lock_path()
    wait_for_file_disappear(lock_path, timeout_s=0.3)
    lock = InstanceLock(lock_path)
    lock.acquire()

    stop_evt = asyncio.Event()

    def _stop(*_args: Any) -> None:
        stop_evt.set()

    loop = asyncio.get_running_loop()
    for sig in (getattr(signal, "SIGTERM", None), getattr(signal, "SIGINT", None)):
        if sig is None:
            continue
        try:
            loop.add_signal_handler(sig, _stop)
        except NotImplementedError:
            pass

    task = asyncio.create_task(_run(cfg))
    await stop_evt.wait()

    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    finally:
        lock.release()


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
