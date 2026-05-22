from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import sys
import time
from typing import Any, Dict, List, Optional


def _load_bt_modules() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    svc_dir = os.path.join(here, "bluetooth_service")
    if svc_dir not in sys.path:
        sys.path.insert(0, svc_dir)


_load_bt_modules()

from button_controller import (  # type: ignore  # noqa: E402
    LinuxButton,
    PairedSampleLite,
    _auto_pick_input_device,
    _fetch_all_pairs,
    _parse_int_csv,
    _parse_key_codes,
    _parse_str_list,
)
from ipc_client import IpcClient, IpcClientConfig  # type: ignore  # noqa: E402


DEFAULT_ASSEMBLE_API_KEY = "sk-c186c954dc4f4f4fa11c72988f391c7e"


class RttUdpClient:
    def __init__(self, host: str, port: int, timeout_s: float) -> None:
        self._host = host
        self._port = int(port)
        self._timeout_s = float(timeout_s)

    async def request(self, obj: Dict[str, Any]) -> Dict[str, Any]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._request_sync, obj)

    def _request_sync(self, obj: Dict[str, Any]) -> Dict[str, Any]:
        payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.settimeout(self._timeout_s)
            sock.sendto(payload, (self._host, self._port))
            data, _addr = sock.recvfrom(2048)
        text = data.decode("utf-8", errors="replace").strip()
        out = json.loads(text)
        if not isinstance(out, dict):
            raise RuntimeError(f"bad RTT response: {text!r}")
        if out.get("ok") is False:
            raise RuntimeError(f"RTT rejected {obj!r}: {out}")
        return out


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Rock Linux orchestrator: pwr button -> RTT state machine -> "
            "WiFi ArtPi collection -> RKNN inference -> send sentence to left ArtPi"
        )
    )

    p.add_argument("--rtt_host", default=os.environ.get("RTT_HOST", "10.10.10.30"))
    p.add_argument("--rtt_port", type=int, default=int(os.environ.get("RTT_PORT", "9100")))
    p.add_argument("--rtt_timeout_s", type=float, default=float(os.environ.get("RTT_TIMEOUT_S", "5")))

    p.add_argument(
        "--socket",
        default=os.environ.get("BT_SERVICE_SOCKET", "/run/bluetooth_service.sock"),
        help="wireless service unix socket path",
    )
    p.add_argument(
        "--button_device",
        default=os.environ.get("BT_BUTTON_DEVICE", ""),
        help="/dev/input/eventX. Omit to auto-pick",
    )
    p.add_argument(
        "--button_key_codes",
        default=os.environ.get("BT_BUTTON_KEY_CODES", "116"),
        help="key codes comma-separated. Default 116 (KEY_POWER). Use 'any' only for probing",
    )
    p.add_argument("--debounce_ms", type=int, default=int(os.environ.get("BT_BUTTON_DEBOUNCE_MS", "200")))

    p.add_argument("--left_target", default=os.environ.get("BT_LEFT_TARGET", "ART-Pi2-IMU-L"))
    p.add_argument(
        "--send_newline",
        action="store_true",
        help="append newline when sending final sentence to left ArtPi",
    )

    p.add_argument("--rknn", default=os.environ.get("BT_RKNN", os.path.join("models", "signblstm_rk3588.rknn")))
    p.add_argument(
        "--dataset_dir",
        default=os.environ.get("BT_DATASET_DIR", os.path.join("data", "processed", "final_blstm_dataset")),
    )
    p.add_argument("--active_hand", default=os.environ.get("BT_ACTIVE_HAND", "right"), choices=["left", "right", "both"])
    p.add_argument("--remove_words", default=os.environ.get("BT_REMOVE_WORDS", ""))
    p.add_argument(
        "--win_len_ensemble",
        default=os.environ.get("BT_WIN_LEN_ENSEMBLE", "auto"),
        choices=["auto", "off"],
    )
    p.add_argument("--win_len_candidates", default=os.environ.get("BT_WIN_LEN_CANDIDATES", "16,20"))
    p.add_argument("--win_len", type=int, default=int(os.environ.get("BT_WIN_LEN", "20")))
    p.add_argument("--step", type=int, default=int(os.environ.get("BT_STEP", "1")))
    p.add_argument("--conf_low", type=float, default=float(os.environ.get("BT_CONF_LOW", "0.30")))
    p.add_argument("--energy_threshold", type=float, default=float(os.environ.get("BT_ENERGY_TH", "0.0")))
    p.add_argument("--min_consecutive_windows", type=int, default=int(os.environ.get("BT_MIN_CONSEC", "2")))
    p.add_argument("--gap_merge_max", type=int, default=int(os.environ.get("BT_GAP_MERGE", "5")))
    p.add_argument("--endpoint", default=os.environ.get("BT_ENDPOINT", "auto"), choices=["auto", "off"])
    p.add_argument("--tail_drop_frames", type=int, default=int(os.environ.get("BT_TAIL_DROP_FRAMES", "8")))

    p.add_argument("--poll_sleep_ms", type=int, default=20)
    p.add_argument("--stop_drain_ms", type=int, default=400)
    p.add_argument("--stop_drain_idle_ms", type=int, default=160)
    p.add_argument("--artpi_cmd_gap_ms", type=int, default=int(os.environ.get("BT_ARTPI_CMD_GAP_MS", "300")))
    p.add_argument(
        "--assemble",
        action="store_true",
        help="enable LLM sentence assembly; also auto-enabled when --assemble_api_key is set",
    )
    p.add_argument(
        "--no_assemble",
        action="store_true",
        help="disable LLM sentence assembly even when an API key is present",
    )
    p.add_argument("--assemble_api_key", default=os.environ.get("DEEPSEEK_API_KEY", DEFAULT_ASSEMBLE_API_KEY))
    p.add_argument("--assemble_base_url", default=os.environ.get("ASSEMBLE_BASE_URL", "https://api.deepseek.com"))
    p.add_argument("--assemble_model", default=os.environ.get("ASSEMBLE_MODEL", "deepseek-chat"))
    p.add_argument("--assemble_timeout", type=float, default=float(os.environ.get("ASSEMBLE_TIMEOUT", "2")))
    return p


async def _send_artpi_op(client: IpcClient, op: str, target: str = "both") -> Dict[str, Any]:
    # This deliberately preserves the existing ArtPi text protocol in service_main:
    # start -> CMD:START, stop -> CMD:STOP, reset_seq -> CMD:RESET_SEQ.
    return await client.request({"cmd": "op_cmd", "op": op, "target": target}, timeout=3.0)


async def _wait_artpi_sendable(
    client: IpcClient,
    *,
    timeout_s: float = 10.0,
    poll_s: float = 0.2,
) -> bool:
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    last_targets: Dict[str, Any] = {}
    while True:
        try:
            ping = await client.request({"cmd": "ping"}, timeout=3.0)
            last_targets = ping.get("targets", {})
            if last_targets and all(bool(v.get("can_send")) for v in last_targets.values()):
                return True
            if last_targets:
                not_ready = {
                    str(k): v
                    for k, v in last_targets.items()
                    if not bool(v.get("can_send"))
                }
                if not_ready:
                    last_targets = {"not_ready": not_ready}
        except Exception as exc:
            last_targets = {"error": repr(exc)}

        if time.monotonic() >= deadline:
            print(f"[orchestrator] ArtPi not sendable after wait: {last_targets!r}")
            return False
        await asyncio.sleep(max(0.05, float(poll_s)))


async def _send_sentence_with_retry(
    client: IpcClient,
    *,
    text: str,
    target: str,
    add_newline: bool,
    attempts: int = 3,
) -> Dict[str, Any]:
    last_exc: Optional[BaseException] = None
    for attempt in range(1, max(1, int(attempts)) + 1):
        try:
            ping = await client.request({"cmd": "ping"}, timeout=3.0)
            target_state = ping.get("targets", {}).get(target, {})
            print(f"[orchestrator] send precheck attempt={attempt} target={target} state={target_state}")
            resp = await client.request(
                {
                    "cmd": "send",
                    "text": text,
                    "target": target,
                    "add_newline": bool(add_newline),
                },
                timeout=3.0,
            )
            print(f"[orchestrator] send response attempt={attempt}: {resp}")
            return resp
        except Exception as exc:
            last_exc = exc
            print(f"[orchestrator] send failed attempt={attempt}: {exc!r}")
            await asyncio.sleep(0.5)
    raise RuntimeError(f"send sentence failed after {attempts} attempts: {last_exc!r}")


async def _infer_result(args: argparse.Namespace, samples: List[PairedSampleLite]) -> Dict[str, Any]:
    from continuous_infer_runtime_rknn import infer_sentence_from_pairs

    remove_words = _parse_str_list(args.remove_words)
    win_len_candidates = tuple(_parse_int_csv(args.win_len_candidates))

    left_imu = [s.left_imu for s in samples]
    right_imu = [s.right_imu for s in samples]

    start = time.monotonic()
    out = infer_sentence_from_pairs(
        left_imu,
        right_imu,
        rknn_path=args.rknn,
        dataset_dir=args.dataset_dir,
        active_hand=args.active_hand,
        win_len_ensemble=args.win_len_ensemble,
        win_len_candidates=win_len_candidates,
        win_len=int(args.win_len),
        step=int(args.step),
        conf_low=float(args.conf_low),
        energy_threshold=float(args.energy_threshold),
        min_consecutive_windows=int(args.min_consecutive_windows),
        gap_merge_max=int(args.gap_merge_max),
        endpoint=str(args.endpoint),
        remove_words=remove_words,
        enable_llm_assemble=(False if args.no_assemble else (bool(args.assemble) or bool(args.assemble_api_key))),
        assemble_api_key=str(args.assemble_api_key or ""),
        assemble_base_url=str(args.assemble_base_url),
        assemble_model=str(args.assemble_model),
        assemble_timeout=float(args.assemble_timeout) if args.assemble_timeout is not None else None,
        tail_drop_frames=int(args.tail_drop_frames),
    )
    out["infer_elapsed_ms"] = int((time.monotonic() - start) * 1000)
    return out


async def _main_async(argv: Optional[List[str]] = None) -> int:
    if os.name == "nt":
        raise RuntimeError("rtt_ble_orchestrator must run on Rock Linux")

    args = _build_parser().parse_args(argv)

    dev = str(args.button_device).strip()
    if not dev:
        dev = _auto_pick_input_device() or ""
    if not dev:
        raise RuntimeError("cannot find /dev/input/eventX; pass --button_device")

    key_codes = _parse_key_codes(args.button_key_codes)
    button = LinuxButton(dev, key_codes=key_codes, debounce_ms=args.debounce_ms)
    button.open()

    bt = IpcClient(IpcClientConfig(unix_socket_path=args.socket))
    rtt = RttUdpClient(args.rtt_host, args.rtt_port, args.rtt_timeout_s)
    recording = False
    samples: List[PairedSampleLite] = []

    try:
        print(f"[orchestrator] button device: {dev} key_codes={key_codes if key_codes is not None else 'ANY'}")
        print(f"[orchestrator] RTT: {args.rtt_host}:{args.rtt_port}")
        print("[orchestrator] ready. 1st press=START, 2nd press=STOP+INFER+SEND")

        await bt.request({"cmd": "ping"}, timeout=3.0)
        await rtt.request({"cmd": "status"})

        while True:
            if button.poll_press():
                if not recording:
                    print("[orchestrator] START requested")
                    if not await _wait_artpi_sendable(bt):
                        print("[orchestrator] START skipped: ArtPi TCP command channel not ready")
                        continue
                    samples = []
                    await bt.request({"cmd": "clear_pairs"}, timeout=2.0)
                    await _send_artpi_op(bt, "reset_seq", "both")
                    await asyncio.sleep(max(0, int(args.artpi_cmd_gap_ms)) / 1000.0)
                    rtt_resp = await rtt.request({"cmd": "start"})
                    print(f"[orchestrator] RTT start: {rtt_resp}")
                    await asyncio.sleep(max(0, int(args.artpi_cmd_gap_ms)) / 1000.0)
                    await _send_artpi_op(bt, "start", "both")
                    recording = True
                    print("[orchestrator] ArtPi start sent")
                else:
                    print("[orchestrator] STOP requested")
                    rtt_resp = await rtt.request({"cmd": "stop"})
                    print(f"[orchestrator] RTT stop: {rtt_resp}")
                    await _send_artpi_op(bt, "stop", "both")
                    print("[orchestrator] ArtPi stop sent, draining...")

                    deadline = time.monotonic() + (max(0, int(args.stop_drain_ms)) / 1000.0)
                    idle_s = max(0.02, int(args.stop_drain_idle_ms) / 1000.0)
                    last_new_sample = time.monotonic()
                    while True:
                        drained = await _fetch_all_pairs(bt, max_items=1000)
                        if drained:
                            samples.extend(drained)
                            last_new_sample = time.monotonic()
                            print(f"[orchestrator] drained batch={len(drained)} total={len(samples)}")

                        now = time.monotonic()
                        if now >= deadline:
                            break
                        if now - last_new_sample >= idle_s:
                            break
                        await asyncio.sleep(max(1, int(args.poll_sleep_ms)) / 1000.0)

                    infer_out = await _infer_result(args, samples)
                    sentence = str(infer_out.get("sentence", "")).strip()
                    print(f"[orchestrator] infer sentence: {sentence!r} pairs={len(samples)}")
                    print(f"[orchestrator] infer elapsed_ms: {infer_out.get('infer_elapsed_ms')!r}")
                    print(f"[orchestrator] llm assemble: {infer_out.get('llm_assemble', {})!r}")
                    print(f"[orchestrator] recognized words: {infer_out.get('recognized_words', [])!r}")
                    print(f"[orchestrator] segments: {infer_out.get('segments', [])!r}")
                    print(f"[orchestrator] candidates: {infer_out.get('candidates', [])!r}")

                    if sentence:
                        response_text = sentence if sentence.startswith("SAY:") else f"SAY:{sentence}"
                        await _send_sentence_with_retry(
                            bt,
                            text=response_text,
                            target=args.left_target,
                            add_newline=True,
                        )
                        print(f"[orchestrator] sent SAY sentence to left target: {args.left_target} text={response_text!r}")
                    else:
                        print("[orchestrator] empty sentence, skip send")

                    recording = False

            if recording:
                new_samples = await _fetch_all_pairs(bt, max_items=200)
                if new_samples:
                    samples.extend(new_samples)
                    print(f"[orchestrator] captured batch={len(new_samples)} total={len(samples)}")

            await asyncio.sleep(max(1, int(args.poll_sleep_ms)) / 1000.0)
    finally:
        try:
            await bt.close()
        except Exception:
            pass
        button.close()

    return 0


def main() -> None:
    raise SystemExit(asyncio.run(_main_async()))


if __name__ == "__main__":
    main()
