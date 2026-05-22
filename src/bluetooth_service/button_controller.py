from __future__ import annotations

import argparse
import asyncio
import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .ipc_client import IpcClient, IpcClientConfig


# Linux input_event (see include/uapi/linux/input.h)
_INPUT_EVENT_STRUCT = struct.Struct("llHHI")  # timeval(sec,usec), type, code, value
_EV_KEY = 0x01
_KEY_DOWN = 1
_DEFAULT_BUTTON_KEY_CODES = "28"


@dataclass
class PairedSampleLite:
    left_ts_ms: int
    right_ts_ms: int
    left_imu: List[int]
    right_imu: List[int]


def _auto_pick_input_device() -> Optional[str]:
    base = Path("/dev/input")
    if not base.exists():
        return None
    candidates = sorted(base.glob("event*"))
    if not candidates:
        return None

    # Heuristic: prefer names containing gpio/keys/power.
    best: Tuple[int, Optional[Path]] = (-1, None)
    for p in candidates:
        score = 0
        name_path = Path("/sys/class/input") / p.name / "device" / "name"
        try:
            name = name_path.read_text(encoding="utf-8", errors="ignore").lower()
        except Exception:
            name = ""
        if "gpio" in name:
            score += 3
        if "key" in name or "keys" in name:
            score += 2
        if "power" in name:
            score += 1
        if score > best[0]:
            best = (score, p)

    return str(best[1]) if best[1] is not None else str(candidates[0])


class LinuxButton:
    def __init__(
        self,
        device: str,
        *,
        key_codes: Optional[Iterable[int]],
        debounce_ms: int = 200,
    ) -> None:
        self._device = device
        self._key_codes = None if key_codes is None else set(int(x) for x in key_codes)
        self._debounce_ms = int(debounce_ms)
        self._fd: Optional[int] = None
        self._last_down_ts = 0.0

    def open(self) -> None:
        self._fd = os.open(self._device, os.O_RDONLY | os.O_NONBLOCK)

    def close(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except Exception:
                pass
            self._fd = None

    def poll_press(self) -> bool:
        """Non-blocking poll. Returns True if a debounced key-down occurs."""
        if self._fd is None:
            raise RuntimeError("button not opened")

        try:
            data = os.read(self._fd, _INPUT_EVENT_STRUCT.size)
        except BlockingIOError:
            return False
        except OSError:
            return False

        if len(data) != _INPUT_EVENT_STRUCT.size:
            return False

        _sec, _usec, etype, code, value = _INPUT_EVENT_STRUCT.unpack(data)
        if etype != _EV_KEY:
            return False
        if self._key_codes is not None and int(code) not in self._key_codes:
            return False
        if int(value) != _KEY_DOWN:
            return False

        now = time.monotonic()
        if (now - self._last_down_ts) * 1000.0 < self._debounce_ms:
            return False
        self._last_down_ts = now
        return True


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="按键/流程控制器：start/stop 会话并触发推理后发给左手")

    p.add_argument(
        "--socket",
        default=os.environ.get("BT_SERVICE_SOCKET", "/run/bluetooth_service.sock"),
        help="unix socket path (Linux). Default: /run/bluetooth_service.sock",
    )
    p.add_argument(
        "--host",
        default=os.environ.get("BT_SERVICE_HOST", "127.0.0.1"),
        help="tcp host (Windows/dev). Default: 127.0.0.1",
    )
    p.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("BT_SERVICE_PORT", "8765")),
        help="tcp port (Windows/dev). Default: 8765",
    )

    p.add_argument(
        "--button_device",
        default=os.environ.get("BT_BUTTON_DEVICE", ""),
        help="/dev/input/eventX. Omit to auto-pick on Linux",
    )
    p.add_argument(
        "--button_key_codes",
        default=os.environ.get("BT_BUTTON_KEY_CODES", _DEFAULT_BUTTON_KEY_CODES),
        help="key codes comma-separated. Default 28 (KEY_ENTER). Use 'any' only for probing",
    )
    p.add_argument(
        "--debounce_ms",
        type=int,
        default=int(os.environ.get("BT_BUTTON_DEBOUNCE_MS", "200")),
        help="debounce window in ms",
    )

    p.add_argument(
        "--left_target",
        default=os.environ.get("BT_LEFT_TARGET", "ART-Pi2-IMU-L"),
        help="IPC send target id for left-hand ArtPi",
    )
    p.add_argument(
        "--send_newline",
        action="store_true",
        help="append newline when sending result text",
    )

    # Inference options (mapped to continuous_infer.infer_from_csv)
    p.add_argument("--model", default=os.environ.get("BT_MODEL", "models/signblstm_best.pth"))
    p.add_argument("--mean_std_dir", default=os.environ.get("BT_MEAN_STD_DIR", "data/processed/final_blstm_dataset/normalize"))
    p.add_argument("--active_hand", default=os.environ.get("BT_ACTIVE_HAND", "right"), choices=["left", "right"])
    p.add_argument("--timeline", default=os.environ.get("BT_TIMELINE", "auto"), choices=["auto", "timestamp", "frame_id"])
    p.add_argument("--endpoint", default=os.environ.get("BT_ENDPOINT", "auto"), choices=["auto", "off"])
    p.add_argument("--remove_words", default=os.environ.get("BT_REMOVE_WORDS", ""))

    # LLM assemble
    p.add_argument("--no_assemble", action="store_true", help="disable LLM assemble even if key exists")
    p.add_argument("--assemble_api_key", default=os.environ.get("DEEPSEEK_API_KEY", ""))
    p.add_argument("--assemble_base_url", default=os.environ.get("BT_ASSEMBLE_BASE_URL", "https://api.deepseek.com"))
    p.add_argument("--assemble_model", default=os.environ.get("BT_ASSEMBLE_MODEL", "deepseek-chat"))

    # Capture/polling
    p.add_argument("--poll_sleep_ms", type=int, default=20)
    p.add_argument("--stop_drain_ms", type=int, default=400, help="after STOP, keep draining pairs for this time")
    p.add_argument("--out_csv", default=os.environ.get("BT_SESSION_CSV", "over/session_latest.csv"))

    return p


def _parse_int_csv(s: str) -> List[int]:
    out: List[int] = []
    for part in str(s).replace("，", ",").split(","):
        part = part.strip()
        if not part:
            continue
        out.append(int(part))
    return out


def _parse_key_codes(s: str) -> Optional[List[int]]:
    value = str(s).strip()
    if not value or value.lower() == "any":
        return None
    return _parse_int_csv(value)


async def _fetch_all_pairs(client: IpcClient, *, max_items: int = 10_000) -> List[PairedSampleLite]:
    items: List[PairedSampleLite] = []
    for _ in range(max_items):
        data = await client.request({"cmd": "fetch_pair"}, timeout=2.0)
        pair = data.get("pair")
        if pair is None:
            break
        left = pair["left"]
        right = pair["right"]
        items.append(
            PairedSampleLite(
                left_ts_ms=int(left["timestamp_ms"]),
                right_ts_ms=int(right["timestamp_ms"]),
                left_imu=[int(x) for x in left["imu"]],
                right_imu=[int(x) for x in right["imu"]],
            )
        )
    return items


def _write_session_csv(path: str, samples: List[PairedSampleLite]) -> None:
    # Import from continuous_infer to ensure column names match exactly.
    from src.src_core.continuous_infer import FEATURE_COLS  # type: ignore

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    header = ["timestamp/ms", "hand_type", "frame_id", *FEATURE_COLS]

    def _row(ts_ms: int, hand: str, frame_id: int, imu: List[int]) -> str:
        if len(imu) != len(FEATURE_COLS):
            raise ValueError(f"imu length must be {len(FEATURE_COLS)} but got {len(imu)}")
        return ",".join([str(ts_ms), hand, str(frame_id), *[str(x) for x in imu]])

    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(",".join(header) + "\n")
        for i, s in enumerate(samples):
            f.write(_row(s.left_ts_ms, "left", i, s.left_imu) + "\n")
            f.write(_row(s.right_ts_ms, "right", i, s.right_imu) + "\n")


async def _infer_sentence_from_csv(args: argparse.Namespace) -> str:
    from src.src_core import continuous_infer  # type: ignore

    result = continuous_infer.infer_from_csv(
        args.out_csv,
        model_path=args.model,
        active_hand=args.active_hand,
        mean_std_dir=args.mean_std_dir,
        timeline_mode=args.timeline,
        endpoint=args.endpoint,
        remove_words=args.remove_words,
        enable_llm_assemble=False if args.no_assemble else None,
        assemble_api_key=args.assemble_api_key,
        assemble_base_url=args.assemble_base_url,
        assemble_model=args.assemble_model,
        save_intermediate=False,
    )
    return str(result.get("sentence", "")).strip()


async def _main_async(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)

    cfg = IpcClientConfig(
        unix_socket_path=args.socket,
        tcp_host=args.host,
        tcp_port=args.port,
    )
    client = IpcClient(cfg)

    # Button
    button: Optional[LinuxButton] = None
    if os.name != "nt":
        dev = str(args.button_device).strip()
        if not dev:
            dev = _auto_pick_input_device() or ""
        if not dev:
            raise RuntimeError("cannot find /dev/input/eventX; please pass --button_device")
        key_codes = _parse_key_codes(args.button_key_codes)
        button = LinuxButton(dev, key_codes=key_codes, debounce_ms=args.debounce_ms)
        button.open()
        print(f"[controller] button device: {dev} key_codes={key_codes if key_codes is not None else 'ANY'}")
    else:
        print("[controller] Windows 模式：未实现 /dev/input 按键读取（可在 Linux 上运行）")
        raise RuntimeError("button controller must run on Linux")

    recording = False

    try:
        print("[controller] ready. Press button: 1st=START, 2nd=STOP+INFER+SEND")
        while True:
            assert button is not None
            if button.poll_press():
                if not recording:
                    # Session start
                    await client.request({"cmd": "clear_pairs"}, timeout=2.0)
                    await client.request({"cmd": "op_cmd", "op": "reset_seq", "target": "both"}, timeout=2.0)
                    await client.request({"cmd": "op_cmd", "op": "start", "target": "both"}, timeout=2.0)
                    recording = True
                    print("[controller] START")
                else:
                    # Session stop
                    await client.request({"cmd": "op_cmd", "op": "stop", "target": "both"}, timeout=2.0)
                    print("[controller] STOP, draining...")

                    # Drain pairs for a short time window
                    samples: List[PairedSampleLite] = []
                    deadline = time.monotonic() + (max(0, int(args.stop_drain_ms)) / 1000.0)
                    while True:
                        samples.extend(await _fetch_all_pairs(client, max_items=500))
                        if time.monotonic() >= deadline:
                            break
                        await asyncio.sleep(max(1, int(args.poll_sleep_ms)) / 1000.0)

                    _write_session_csv(args.out_csv, samples)
                    print(f"[controller] captured pairs={len(samples)} csv={args.out_csv}")

                    sentence = await _infer_sentence_from_csv(args)
                    print(f"[controller] infer sentence: {sentence!r}")

                    if sentence:
                        await client.request(
                            {
                                "cmd": "send",
                                "text": sentence,
                                "target": args.left_target,
                                "add_newline": bool(args.send_newline),
                            },
                            timeout=3.0,
                        )
                        print(f"[controller] sent to left: {args.left_target}")
                    else:
                        print("[controller] empty sentence, skip send")

                    recording = False

            if recording:
                # Keep draining so the server queue doesn't overflow.
                _ = await _fetch_all_pairs(client, max_items=100)

            await asyncio.sleep(max(1, int(args.poll_sleep_ms)) / 1000.0)
    finally:
        try:
            await client.close()
        except Exception:
            pass
        if button is not None:
            button.close()

    return 0


def main() -> None:
    raise SystemExit(asyncio.run(_main_async()))


if __name__ == "__main__":
    main()
