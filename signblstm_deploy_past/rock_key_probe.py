from __future__ import annotations

import argparse
import os
import select
import struct
import time
from pathlib import Path
from typing import Dict, List, Tuple


INPUT_EVENT = struct.Struct("llHHI")
EV_KEY = 0x01

KEY_NAMES: Dict[int, str] = {
    1: "KEY_ESC",
    28: "KEY_ENTER",
    57: "KEY_SPACE",
    102: "KEY_HOME",
    103: "KEY_UP",
    105: "KEY_LEFT",
    106: "KEY_RIGHT",
    107: "KEY_END",
    108: "KEY_DOWN",
    114: "KEY_VOLUMEDOWN",
    115: "KEY_VOLUMEUP",
    116: "KEY_POWER",
    139: "KEY_MENU",
    158: "KEY_BACK",
    352: "KEY_OK",
    272: "BTN_LEFT",
    273: "BTN_RIGHT",
    274: "BTN_MIDDLE",
}


def _event_name(path: Path) -> str:
    name_path = Path("/sys/class/input") / path.name / "device" / "name"
    try:
        return name_path.read_text(encoding="utf-8", errors="ignore").strip()
    except Exception:
        return ""


def _list_devices() -> List[Tuple[Path, str]]:
    base = Path("/dev/input")
    if not base.exists():
        return []
    return [(p, _event_name(p)) for p in sorted(base.glob("event*"))]


def _open_devices(device: str) -> List[Tuple[Path, str, int]]:
    devices = _list_devices()
    if device and device.lower() != "all":
        target = Path(device)
        devices = [(p, n) for p, n in devices if p == target]
    opened: List[Tuple[Path, str, int]] = []
    for path, name in devices:
        try:
            fd = os.open(str(path), os.O_RDONLY | os.O_NONBLOCK)
        except PermissionError:
            print(f"[skip] {path} {name!r}: permission denied, try sudo")
            continue
        except OSError as exc:
            print(f"[skip] {path} {name!r}: {exc}")
            continue
        opened.append((path, name, fd))
    return opened


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe Linux /dev/input key codes on ROCK5B")
    parser.add_argument("--device", default="all", help="/dev/input/eventX or all")
    parser.add_argument("--seconds", type=float, default=30.0)
    args = parser.parse_args()

    devices = _list_devices()
    if not devices:
        raise RuntimeError("没有找到 /dev/input/event*")

    print("发现 input 设备：")
    for path, name in devices:
        print(f"  {path}  name={name!r}")

    opened = _open_devices(args.device)
    if not opened:
        raise RuntimeError("没有可读取的 input 设备；可以尝试 sudo 运行")

    fd_to_meta = {fd: (path, name) for path, name, fd in opened}
    print("")
    print("开始监听按键。现在请按一下你想使用的物理 KEY 按键。")
    print("value=1 表示按下，value=0 表示松开，value=2 表示长按重复。")
    print("")

    deadline = time.monotonic() + max(1.0, float(args.seconds))
    try:
        while time.monotonic() < deadline:
            timeout = max(0.0, min(0.5, deadline - time.monotonic()))
            readable, _, _ = select.select(list(fd_to_meta.keys()), [], [], timeout)
            for fd in readable:
                while True:
                    try:
                        data = os.read(fd, INPUT_EVENT.size)
                    except BlockingIOError:
                        break
                    if len(data) != INPUT_EVENT.size:
                        break
                    _sec, _usec, ev_type, code, value = INPUT_EVENT.unpack(data)
                    if ev_type != EV_KEY:
                        continue
                    path, name = fd_to_meta[fd]
                    key_name = KEY_NAMES.get(int(code), f"KEY_{code}")
                    print(
                        f"device={path} name={name!r} code={int(code)} "
                        f"name={key_name} value={int(value)}"
                    )
    finally:
        for _path, _name, fd in opened:
            try:
                os.close(fd)
            except OSError:
                pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
