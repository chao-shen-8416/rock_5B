import argparse
import json
import os
import platform
import select
import struct
import sys
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from preprocess_runtime import preprocess_frames


DEVICE_COMPATIBLE_NODE = "/proc/device-tree/compatible"


def _configure_line_buffered_stdio() -> None:
    """让 print() 在被重定向到文件时也尽量及时落盘。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            # Python 3.7+: TextIOWrapper.reconfigure
            stream.reconfigure(line_buffering=True)
        except Exception:
            pass


# ====== Linux 按键输入（/dev/input/eventX）最小实现：无第三方依赖 ======

EV_KEY = 0x01


def _strtobool(v: str) -> bool:
    return str(v).strip() not in {"0", "false", "False", "no", "NO", "off", "OFF"}


def _list_linux_input_event_devices() -> List[Tuple[str, str, str]]:
    """返回 [(event_path, name, phys)]。仅在 Linux 上有效。"""
    out: List[Tuple[str, str, str]] = []
    if platform.system() != "Linux":
        return out

    base = "/sys/class/input"
    try:
        entries = sorted(os.listdir(base))
    except OSError:
        return out

    for ent in entries:
        if not ent.startswith("event"):
            continue
        sysfs = os.path.join(base, ent, "device")
        name_path = os.path.join(sysfs, "name")
        phys_path = os.path.join(sysfs, "phys")
        try:
            with open(name_path, "r", encoding="utf-8", errors="ignore") as f:
                name = f.read().strip()
        except OSError:
            name = ""
        try:
            with open(phys_path, "r", encoding="utf-8", errors="ignore") as f:
                phys = f.read().strip()
        except OSError:
            phys = ""
        event_path = os.path.join("/dev/input", ent)
        if os.path.exists(event_path):
            out.append((event_path, name, phys))
    return out


def _auto_pick_button_event_device() -> Optional[str]:
    """尽量自动选择 gpio-keys / powerkey 等设备。"""
    devs = _list_linux_input_event_devices()
    if not devs:
        return None

    def score(item: Tuple[str, str, str]) -> int:
        _, name, phys = item
        text = f"{name} {phys}".lower()
        s = 0
        for kw, w in [
            ("gpio", 50),
            ("keys", 50),
            ("pwr", 30),
            ("power", 30),
            ("adc", 10),
            ("rockchip", 10),
            ("rk", 5),
        ]:
            if kw in text:
                s += w
        return s

    devs_sorted = sorted(devs, key=score, reverse=True)
    # 如果最高分仍为 0，就退化为第一个 event 设备（产品环境通常也就一个）
    best = devs_sorted[0]
    return best[0]


class _LinuxInputEventReader:
    """读取 /dev/input/eventX 的 EV_KEY 事件。

    只做我们需要的最小功能：检测按键按下(value=1)，并做简单防抖。
    """

    def __init__(self, event_path: str, *, debounce_ms: int = 300, grab: bool = False):
        if platform.system() != "Linux":
            raise RuntimeError("Linux input event reader 仅支持 Linux")
        self._path = event_path
        self._f = open(event_path, "rb", buffering=0)
        self._debounce_s = max(0.0, float(debounce_ms) / 1000.0)
        self._last_press_t = 0.0
        self._grabbed = False

        # struct input_event 在 64-bit Linux 上通常为: long, long, u16, u16, u32 (24 bytes)
        # 32-bit 则常见: int, int, u16, u16, u32 (16 bytes)
        # 不同系统/用户态位数可能导致大小不同；这里做自动探测，并在探测成功后固定格式。
        self._formats = [struct.Struct("llHHI"), struct.Struct("iiHHI")]
        self._active_fmt: Optional[struct.Struct] = None

        try:
            os.set_blocking(self._f.fileno(), False)
        except Exception:
            # 旧 Python/环境下不支持 set_blocking 时，让 read() 阻塞也能工作（select 控制）
            pass

        if grab:
            self._grabbed = self._set_grab(True)

    def _set_grab(self, on: bool) -> bool:
        """尝试对输入设备做 EVIOCGRAB 独占。

        用途：当监听 KEY_POWER 等按键时，避免 systemd-logind 等系统组件同时处理该按键（可能触发 suspend/shutdown）。
        注意：需要足够权限；失败则返回 False。
        """
        if platform.system() != "Linux":
            return False
        try:
            import fcntl  # Linux-only
        except Exception:
            return False

        # EVIOCGRAB = _IOW('E', 0x90, int)
        EVIOCGRAB = 0x40044590
        try:
            fcntl.ioctl(self.fd, EVIOCGRAB, 1 if on else 0)
            return True
        except Exception:
            return False

    @property
    def fd(self) -> int:
        return self._f.fileno()

    @property
    def path(self) -> str:
        return self._path

    def close(self):
        try:
            if self._grabbed:
                self._set_grab(False)
            self._f.close()
        except Exception:
            pass

    def poll_key_presses(self, *, allowed_key_codes: Optional[set] = None) -> List[int]:
        """非阻塞地读取所有可读事件，返回本次检测到的按下(code)列表。"""
        pressed: List[int] = []

        # 用 select 做轻量轮询，避免阻塞主循环。
        try:
            r, _, _ = select.select([self.fd], [], [], 0)
        except Exception:
            r = []
        if not r:
            return pressed

        # evdev 设备要求 read() 的 size 必须是 struct input_event 大小的整数倍。
        # 某些系统如果用错 size 会直接返回 EINVAL；因此这里先自动探测格式，之后固定使用。
        fmt_candidates: List[struct.Struct]
        if self._active_fmt is not None:
            fmt_candidates = [self._active_fmt]
        else:
            fmt_candidates = self._formats

        while True:
            fmt_used: Optional[struct.Struct] = None
            data: bytes = b""
            for fmt in fmt_candidates:
                try:
                    data = os.read(self.fd, fmt.size)
                except BlockingIOError:
                    data = b""
                except OSError as e:
                    # EINVAL: 读的 size 不符合设备要求（很可能是格式大小不对）
                    if getattr(e, "errno", None) == 22 and self._active_fmt is None:
                        continue
                    raise

                # 读到数据则说明该 fmt 大小可用
                fmt_used = fmt
                break

            if fmt_used is None:
                return pressed

            event_size = fmt_used.size
            if not data or len(data) < event_size:
                break

            if self._active_fmt is None:
                self._active_fmt = fmt_used

            _sec, _usec, etype, code, value = fmt_used.unpack(data)
            if etype != EV_KEY:
                continue
            if value != 1:
                continue
            if allowed_key_codes is not None and code not in allowed_key_codes:
                continue

            now = time.monotonic()
            if self._debounce_s > 0 and (now - self._last_press_t) < self._debounce_s:
                continue
            self._last_press_t = now
            pressed.append(int(code))

        return pressed

# 自动检测当前运行环境的硬件平台类型
def get_host() -> str:
    system = platform.system()
    machine = platform.machine()
    os_machine = system + "-" + machine
    if os_machine == "Linux-aarch64":
        try:
            with open(DEVICE_COMPATIBLE_NODE, "r", encoding="utf-8") as f:
                device_compatible_str = f.read()
            if "rk3588" in device_compatible_str:
                return "RK3588"
            if "rk3562" in device_compatible_str:
                return "RK3562"
            return "RK3566_RK3568"
        except OSError:
            return os_machine
    return os_machine

# 读取JSON文件的简单工具函数
def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

# 主要用于数据帧解析时，把文本中的数值字段安全地转成浮点数
def _try_parse_float(token: str) -> Optional[float]:
    token = token.strip()
    if not token:
        return None
    try:
        return float(token)
    except ValueError:
        return None

# 结构体，主要用于串口数据流解析后，临时存储一帧的所有关键信息，便于后续批量处理和推理
@dataclass
class ParsedFrame:
    frame_id: Optional[int]
    hand: Optional[str]
    values: np.ndarray  # (F,)

# 保证每次输出的都是完整、合法的一帧动作数据
class DataFrameAssembler:
    """把串口文本流拼成帧。

    约定：每帧以 "[DATA]" 开头，后续字段以逗号分隔：
      [DATA]146,right,13778,-2318,...

    注意：同一帧可能被换行拆开；本类会把直到下一条 [DATA] 出现前的内容都视为同一帧。
    """

    def __init__(self, feature_dim: int = 69):
        self._feature_dim = feature_dim
        self._current_parts: List[str] = []

    def push_line(self, line: str) -> List[ParsedFrame]:
        out: List[ParsedFrame] = []
        line = line.strip()
        if not line:
            return out

        if line.startswith("[DATA]"):
            if self._current_parts:
                pf = self._finalize_current_frame()
                if pf is not None:
                    out.append(pf)
            self._current_parts = [line]
            return out

        if self._current_parts:
            self._current_parts.append(line)
        return out

    def flush(self) -> List[ParsedFrame]:
        out: List[ParsedFrame] = []
        if self._current_parts:
            pf = self._finalize_current_frame()
            if pf is not None:
                out.append(pf)
        self._current_parts = []
        return out

    def _finalize_current_frame(self) -> Optional[ParsedFrame]:
        joined = ",".join(self._current_parts)
        joined = joined.replace("[DATA]", "", 1)
        tokens = [t.strip() for t in joined.split(",") if t.strip()]
        if len(tokens) < 3:
            return None

        frame_id: Optional[int] = None
        try:
            frame_id = int(tokens[0])
        except ValueError:
            frame_id = None

        hand: Optional[str] = tokens[1] if tokens[1] else None

        numeric: List[float] = []
        for t in tokens[2:]:
            v = _try_parse_float(t)
            if v is not None:
                numeric.append(v)

        if len(numeric) < self._feature_dim:
            return None

        # 有些协议可能带额外字段，保守起见取最后 feature_dim 个数值。
        values = np.asarray(numeric[-self._feature_dim :], dtype=np.float32)
        return ParsedFrame(frame_id=frame_id, hand=hand, values=values)

# 计算输入向量的 softmax 概率分布，常用于多分类模型输出
def softmax(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float32, copy=False)
    x = x - np.max(x)
    exp = np.exp(x)
    return exp / np.sum(exp)

# 封装了单段动作数据的全部推理流程，从预处理、归一化到模型推理和结果解码，输出详细的推理结果和中间形状信息，便于主流程调用和调试。
def infer_one(
    *,
    rknn_lite,
    host: str,
    mean: np.ndarray,
    std: np.ndarray,
    label2class,
    x: np.ndarray,
    seq_len: int,
) -> Tuple[int, str, float, Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
    """对一段原始帧 x(T,F) 做一次推理。"""
    x_proc = preprocess_frames(x, seq_len=seq_len)
    x_norm = (x_proc - mean) / std
    xb = np.expand_dims(x_norm.astype(np.float32, copy=False), axis=0)

    outputs = rknn_lite.inference(inputs=[xb])
    logits = outputs[0].reshape(-1)
    probs = softmax(logits)

    pred_id = int(np.argmax(probs))
    pred_prob = float(probs[pred_id])
    pred_name = label2class.get(str(pred_id), label2class.get(pred_id, str(pred_id)))
    pred_name = str(pred_name).strip()

    return (
        pred_id,
        str(pred_name),
        pred_prob,
        tuple(x.shape),
        tuple(x_proc.shape),
        tuple(xb.shape),
    )


def main():
    _configure_line_buffered_stdio()
        # ====== 1. 解析命令行参数（功能：配置串口、模型、数据目录、控制命令等） ======
    parser = argparse.ArgumentParser(description="串口接收 [DATA] 帧并用 RKNNLite 推理（板端）")
    parser.add_argument("--port", default="/dev/ttyACM0", help="串口设备，例如 /dev/ttyACM0 /dev/ttyACM0")
    parser.add_argument("--baud", type=int, default=115200, help="波特率")
    parser.add_argument(
        "--rknn",
        default=os.path.join("models", "signblstm_rk3588.rknn"),
        help="RKNN 模型路径（默认 models/signblstm_rk3588.rknn）",
    )
    parser.add_argument(
        "--dataset_dir",
        default=os.path.join("data", "processed", "final_blstm_dataset"),
        help="包含 normalize/ meta/ 的目录（默认 data/processed/final_blstm_dataset）",
    )
    parser.add_argument("--feature_dim", type=int, default=69, help="每帧特征维度（默认 69）")
    parser.add_argument("--seq_len", type=int, default=40, help="模型期望序列长度（默认 40）")
    parser.add_argument(
        "--send_start",
        default="data_start\n",
        help="打开串口后发送给下位机的启动命令（默认 data_start\\n；设为空则不发送）",
    )
    parser.add_argument(
        "--send_stop",
        default="data_stop\n",
        help="脚本退出前发送给下位机的停止命令（默认 data_stop\\n；设为空则不发送）",
    )
    parser.add_argument(
        "--interactive",
        default="1",
        help="是否从终端(stdin)接收 data_start/end 控制：1=开启，0=关闭（默认 1）",
    )
    # 新增，按键实现

    parser.add_argument(
        "--start_mode",
        default="auto",
        choices=["auto", "wait", "capture"],
        help=(
            "启动后的采集状态：auto=保持旧行为(交互模式等待/非交互直接采集)，"
            "wait=启动后不采集(等待 stdin/按键)，capture=启动后立刻采集（默认 auto）"
        ),
    )

    parser.add_argument(
        "--button_device",
        default="",
        help=(
            "可选：监听板载按键的 Linux input 设备，例如 /dev/input/event2；"
            "设为 auto 表示自动选择 gpio-keys/powerkey；留空表示关闭按键控制"
        ),
    )
    parser.add_argument(
        "--button_key_codes",
        default="116",
        help=(
            "允许触发的按键 key code 列表(逗号/空格分隔，支持 0x 前缀)，"
            "默认 116(KEY_POWER)。设为 any 表示任意按键都触发"
        ),
    )
    parser.add_argument(
        "--button_debounce_ms",
        type=int,
        default=300,
        help="按键防抖时间(ms)，默认 300",
    )
    parser.add_argument(
        "--button_grab",
        default="0",
        help=(
            "是否对 /dev/input/event* 做独占 grab：1=独占（阻止系统同时处理按键），0=不独占（默认 0）。"
            "当使用 KEY_POWER(116) 且按键会触发系统休眠/关机时建议开启。"
        ),
    )
    parser.add_argument(
        "--button_list",
        default="0",
        help="列出 /dev/input/event* 名称并退出：1=列出，0=不列出（默认 0）",
    )
    # 新增，按键实现
    parser.add_argument(
        "--cmd_start",
        default="data_start",
        help="交互模式下：输入该命令开始采集（默认 data_start）",
    )
    parser.add_argument(
        "--cmd_end",
        default="data_stop",
        help="交互模式下：输入该命令结束采集并推理（默认 data_stop）",
    )
    parser.add_argument(
        "--cmd_quit",
        default="data_quit",
        help="交互模式下：输入该命令退出程序（默认 data_quit）",
    )
    parser.add_argument(
        "--forward_cmd",
        default="1",
        help="交互模式下：是否把终端输入的命令原样转发到下位机串口：1=转发，0=不转发（默认 1）",
    )
    parser.add_argument(
        "--idle_timeout",
        type=float,
        default=0.0,
        help="超过多少秒未收到新帧则认为一段结束并触发推理；0 表示禁用（默认 0）",
    )
    parser.add_argument(
        "--end_token",
        default="",
        help="可选：收到该行（去空白后完全匹配）则认为一段结束，例如 END。默认空表示禁用。",
    )
    parser.add_argument(
        "--save_npy",
        default="",
        help="可选：把收到的原始帧保存为 .npy（shape=(T,feature_dim)）",
    )
    parser.add_argument(
        "--send_pred",
        default="1",
        help="是否把推理结果回发到串口：1=发送，0=不发送（默认 1）",
    )
    parser.add_argument(
        "--pred_format",
        default="{name}\n",
        help="回发格式模板，支持 {id} {name} {prob}（默认只发 name + 换行，适合小屏显示）",
    )

    parser.add_argument(
        "--serial_exclusive",
        default="1",
        help="是否以独占方式打开串口：1=独占（避免多进程同时打开），0=不独占（默认 1）",
    )
    parser.add_argument(
        "--serial_reconnect",
        default="1",
        help="串口读失败/断连时是否自动重连：1=重连，0=直接抛异常退出（默认 1）",
    )
    parser.add_argument(
        "--serial_reconnect_wait",
        type=float,
        default=1.0,
        help="串口重连失败后的等待时间(秒)，默认 1.0",
    )
    parser.add_argument(
        "--serial_reconnect_max_tries",
        type=int,
        default=0,
        help="串口重连最大尝试次数；0 表示一直重试（默认 0）",
    )

    args = parser.parse_args()

    # 便于现场定位：把关键开关打印出来（不会影响逻辑）
    try:
        print(
            "--> Args: "
            + f"interactive={args.interactive} forward_cmd={args.forward_cmd} "
            + f"send_pred={args.send_pred} pred_format={args.pred_format!r} "
            + f"cmd_start={args.cmd_start!r} cmd_end={args.cmd_end!r} cmd_quit={args.cmd_quit!r}"
        )
    except Exception:
        pass

    # ====== 0. 可选：列出按键设备，方便现场映射 ======
    if _strtobool(args.button_list):
        if platform.system() != "Linux":
            print("--button_list 仅在 Linux 板端可用")
            return
        devs = _list_linux_input_event_devices()
        if not devs:
            print("未发现 /dev/input/event* 设备（可能需要权限或内核未启用 gpio-keys）")
            return
        print("Linux input devices:")
        for p, name, phys in devs:
            print(f"- {p}: name='{name}' phys='{phys}'")
        print("提示：按键 key code 需要用 evtest 或本脚本日志确认；默认使用 116(KEY_POWER)。")
        return

    # ====== 2. 导入串口依赖（功能：确保 pyserial 可用，否则报错） ======
    try:
        import serial  # type: ignore
    except Exception as e:
        raise RuntimeError("缺少依赖：请在板端执行 pip3 install pyserial") from e

    # ====== 3. 加载归一化参数和类别映射（功能：为后续数据归一化和ID转中文做准备） ======
    mean_path = os.path.join(args.dataset_dir, "normalize", "normalize_mean.npy")
    std_path = os.path.join(args.dataset_dir, "normalize", "normalize_std.npy")
    label2class_path = os.path.join(args.dataset_dir, "meta", "label2class.json")

    mean = np.load(mean_path).astype(np.float32, copy=False)  # 归一化均值
    std = np.load(std_path).astype(np.float32, copy=False)    # 归一化方差
    std[std == 0] = 1e-8
    label2class = load_json(label2class_path)                 # 类别ID到中文名

    # ====== 4. 加载RKNN模型（功能：初始化推理引擎，准备后续推理） ======
    from rknnlite.api import RKNNLite  # type: ignore

    host = get_host()
    rknn_lite = RKNNLite()

    print("--> Load RKNN model")
    ret = rknn_lite.load_rknn(args.rknn)
    if ret != 0:
        raise RuntimeError(f"Load RKNN model failed: ret={ret}")

    print("--> Init runtime")
    if host == "RK3588":
        ret = rknn_lite.init_runtime(core_mask=RKNNLite.NPU_CORE_0)
        if ret != 0:
            ret = rknn_lite.init_runtime()
    else:
        ret = rknn_lite.init_runtime()

    if ret != 0:
        raise RuntimeError(f"Init runtime failed: ret={ret}")

    # ====== 5. 打开串口，准备帧拼装器（功能：建立与ArtPi的物理连接，准备数据帧组装工具） ======
    assembler = DataFrameAssembler(feature_dim=args.feature_dim)

    # ser 需要先定义，方便重连逻辑在“首次打开失败”时也能工作
    ser = None  # type: ignore

    def _open_serial_once():
        kwargs = {"timeout": 0.1}
        if _strtobool(args.serial_exclusive):
            kwargs["exclusive"] = True
        try:
            return serial.Serial(args.port, args.baud, **kwargs)
        except TypeError:
            # 某些旧版 pyserial 没有 exclusive 参数
            kwargs.pop("exclusive", None)
            return serial.Serial(args.port, args.baud, **kwargs)

    def _reopen_serial_with_retry(reason: str):
        nonlocal ser, buf
        max_tries = int(args.serial_reconnect_max_tries)
        wait_s = max(0.05, float(args.serial_reconnect_wait))
        tries = 0
        while True:
            tries += 1
            try:
                try:
                    if ser is not None:
                        ser.close()
                except Exception:
                    pass
                print(f"[WARN] Serial reconnect ({reason}): try {tries} ...")
                ser = _open_serial_once()
                try:
                    ser.reset_input_buffer()
                except Exception:
                    pass
                buf = ""
                print("[WARN] Serial reconnected.")
                return
            except Exception as e:
                if max_tries > 0 and tries >= max_tries:
                    raise RuntimeError(f"Serial reconnect failed after {tries} tries: {e}")
                time.sleep(wait_s)

    print(f"--> Open serial: {args.port} @ {args.baud}")
    try:
        ser = _open_serial_once()
    except Exception as e:
        if _strtobool(args.serial_reconnect):
            _reopen_serial_with_retry(f"initial open failed: {e}")
        else:
            raise

    interactive = _strtobool(args.interactive)
    forward_cmd = _strtobool(args.forward_cmd)
    cmd_start = args.cmd_start.strip()
    cmd_end = args.cmd_end.strip()
    cmd_quit = args.cmd_quit.strip()

    # ====== 5.1 启动模式：兼容旧行为，同时支持 systemd 无TTY + 按键控制 ======
    start_mode = str(args.start_mode).strip().lower()
    if start_mode == "auto":
        capturing = not interactive
        autostart_send = not interactive
    elif start_mode == "wait":
        capturing = False
        autostart_send = False
    else:  # capture
        capturing = True
        autostart_send = True

    if autostart_send and args.send_start:
        try:
            ser.write(args.send_start.encode("utf-8", errors="ignore"))
            ser.flush()
        except Exception:
            pass

    send_pred = _strtobool(args.send_pred)
    end_token = args.end_token.strip()

    # ====== 6. 交互模式说明（功能：支持终端输入命令控制采集/推理/退出，命令可转发到ArtPi） ======
    # ====== 6.1 可选：初始化按键监听 ======
    button_reader: Optional[_LinuxInputEventReader] = None
    allowed_key_codes: Optional[set] = None
    button_device = str(args.button_device).strip()
    if button_device:
        if platform.system() != "Linux":
            print("[WARN] button_device 仅在 Linux 可用，已忽略")
        else:
            picked = button_device
            if button_device.lower() == "auto":
                picked = _auto_pick_button_event_device() or ""
            if not picked:
                print("[WARN] 未能自动找到按键 input 设备（/dev/input/event*）。")
            else:
                # 解析允许的 key code
                key_codes_str = str(args.button_key_codes).strip()
                if key_codes_str and key_codes_str.lower() != "any":
                    codes: set = set()
                    for tok in key_codes_str.replace(",", " ").split():
                        try:
                            codes.add(int(tok, 0))
                        except ValueError:
                            pass
                    allowed_key_codes = codes if codes else None
                try:
                    want_grab = _strtobool(args.button_grab)
                    button_reader = _LinuxInputEventReader(
                        picked,
                        debounce_ms=args.button_debounce_ms,
                        grab=want_grab,
                    )
                    print(
                        f"--> Button control enabled: device={picked}"
                        + (f", key_codes={sorted(list(allowed_key_codes))}" if allowed_key_codes else ", key_codes=ANY")
                    )
                    if want_grab:
                        # 不改变默认行为：grab 失败仅告警，不中断程序。
                        if not getattr(button_reader, "_grabbed", False):
                            print("[WARN] button_grab=1 但未能独占按键设备（可能权限不足）；系统仍可能响应电源键。")
                except Exception as e:
                    print(f"[WARN] 打开按键设备失败：{picked} ({e})")
                    button_reader = None

    if interactive:
        print("--> Interactive mode enabled")
        print(f"    - type '{cmd_start}' then Enter: start capture")
        print(f"    - type '{cmd_end}' then Enter: stop capture + infer")
        print(f"    - type '{cmd_quit}' then Enter: quit")
        if button_reader is not None:
            print("    - press button: start -> stop+infer -> send")
        print("--> Waiting for command...")
    else:
        if capturing:
            print("--> Receiving frames... (Ctrl+C to stop; will send stop cmd before exit)")
        else:
            print("--> Waiting for start (button/stdin)...")

    if args.idle_timeout > 0:
        print(f"--> Segment by idle timeout: {args.idle_timeout}s")
    if end_token:
        print(f"--> Segment by end token: '{end_token}'")

    # ====== 7. 主循环变量（功能：缓存串口数据、帧、采集状态等） ======
    buf = ""  # 串口接收缓冲
    last_rx_t = time.monotonic()  # 上次收到数据时间

    seg_idx = 0  # 已推理段计数
    frames: List[np.ndarray] = []  # 当前段累计帧

    # 按键三段式状态：第2次按键推理但不发送；第3次按键才发送上一次推理结果
    button_pending_send = False
    button_cached_payload: Optional[str] = None

    # ====== 8. 推理主流程（功能：每收到一段动作帧就做一次推理、输出、回发） ======
    def _send_payload(payload: str) -> bool:
        """把 payload 发到串口（payload 应包含末尾换行）。"""
        try:
            payload_bytes = payload.encode("utf-8")
            print(f"[DEBUG] send to ArtPi: {payload.strip()}")
            print(f"[DEBUG] payload repr: {payload!r}")
            n = ser.write(payload_bytes)
            ser.flush()
            print(f"[DEBUG] wrote {n} bytes to serial")
            return True
        except Exception as e:
            print(f"[DEBUG] send pred failed: {e}")
            return False

    def run_segment_if_ready(reason: str, *, send_now: bool = True) -> Optional[str]:
        nonlocal seg_idx, frames
        # 尝试解析最后一帧
        # 1. 补齐最后一帧，组装成完整动作段
        for pf in assembler.flush():
            frames.append(pf.values)

        if not frames:
            print(f"[INFO] Segment skipped ({reason}): no frames buffered.")
            return None

        seg_idx += 1
        x = np.stack(frames, axis=0).astype(np.float32, copy=False)  # (T,69)

        # 2. 可选保存原始帧（功能：调试/复现用）
        save_path = ""
        if args.save_npy:
            root, ext = os.path.splitext(args.save_npy)
            if ext.lower() != ".npy":
                root = args.save_npy
            save_path = f"{root}_seg{seg_idx:04d}.npy"
            np.save(save_path, x)

        # 3. 预处理（功能：平滑、端点检测、插值补齐，输出固定长度）
        # 4. 归一化（功能：与训练一致的数据标准化）
        # 5. RKNN 推理（功能：NPU模型推理，输出logits）
        # 6. ID转中文（功能：将预测类别ID映射为中文类别名）
        pred_id, pred_name, pred_prob, raw_shape, proc_shape, rknn_shape = infer_one(
            rknn_lite=rknn_lite,
            host=host,
            mean=mean,
            std=std,
            label2class=label2class,
            x=x,
            seq_len=args.seq_len,
        )

        # 7. 输出结果到终端（功能：便于开发调试和日志记录）
        print(f"\n=== Segment {seg_idx} ({reason}) ===")
        print(f"host: {host}")
        print(f"raw frames: {raw_shape} -> preprocessed: {proc_shape} -> rknn input: {rknn_shape}")
        if save_path:
            print(f"saved: {save_path}")
        print(f"predict: id={pred_id} name={pred_name} prob={pred_prob:.4f}")

        # 8. 生成回发 payload（默认仅 {name}\n，适合小屏显示）
        payload = args.pred_format.format(id=pred_id, name=pred_name, prob=pred_prob)

        # 9. 可选回发结果到串口（功能：让ArtPi或上位机收到推理结果）
        if send_now and send_pred:
            _send_payload(payload)

        # 10. 清空帧缓存，准备下一段（功能：支持多段连续推理）
        frames = []

        return payload

    # ====== 9. 命令转发到下位机（功能：将终端输入的控制命令发给ArtPi） ======
    def _forward_line_to_device(line: str):
        if not forward_cmd:
            return
        try:
            ser.write((line.strip() + "\n").encode("utf-8", errors="ignore"))
            ser.flush()
        except Exception:
            pass

    # ====== 10. 停止采集后短暂吸收残留帧（功能：确保最后几帧不会丢失） ======
    def _drain_serial(duration_s: float = 0.2):
        """在 stop 后短暂吸收残留输出，尽量把最后几帧也收进来。"""
        nonlocal buf, last_rx_t
        end_t = time.monotonic() + max(0.0, duration_s)
        while time.monotonic() < end_t:
            try:
                data = ser.read(4096)
            except Exception as e:
                if _strtobool(args.serial_reconnect):
                    _reopen_serial_with_retry(f"drain_serial read failed: {e}")
                    continue
                raise
            if not data:
                time.sleep(0.01)
                continue
            last_rx_t = time.monotonic()
            buf += data.decode("utf-8", errors="ignore")
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                parsed = assembler.push_line(line)
                for pf in parsed:
                    frames.append(pf.values)

    # ====== 11. 主循环：串口收帧+终端命令控制（功能：持续监听串口和终端，按命令采集/推理/退出） ======
    try:
        while True:
            # ====== 按键控制：按一下 start，再按一下 stop+infer ======
            if button_reader is not None:
                pressed_codes = button_reader.poll_key_presses(allowed_key_codes=allowed_key_codes)
                if pressed_codes:
                    # 只处理一次切换（防止同一轮读到多个 code）
                    code0 = pressed_codes[0]
                    if not capturing and not button_pending_send:
                        # 1st press: start capture
                        frames = []
                        assembler.flush()
                        capturing = True
                        button_cached_payload = None
                        button_pending_send = False
                        _forward_line_to_device(cmd_start)
                        print(f"--> capture started (button code={code0})")
                    elif capturing:
                        # 2nd press: stop capture + infer (do NOT send yet)
                        _forward_line_to_device(cmd_end)
                        _drain_serial(0.2)
                        capturing = False
                        button_cached_payload = run_segment_if_ready(f"button infer (code={code0})", send_now=False)
                        button_pending_send = button_cached_payload is not None
                        if button_pending_send:
                            print(f"--> inferred (button code={code0}); press again to send result")
                        else:
                            print(f"--> capture stopped (button code={code0}); no frames to infer")
                        if interactive:
                            print("--> waiting for next command...")
                    else:
                        # 3rd press: send cached result
                        if button_pending_send and button_cached_payload is not None:
                            if send_pred:
                                _send_payload(button_cached_payload)
                            else:
                                print("[WARN] send_pred=0, cached result will not be sent")
                        else:
                            print("[WARN] no cached result to send; please start capture first")
                        button_pending_send = False
                        button_cached_payload = None
                        if interactive:
                            print("--> waiting for next command...")

            if interactive:
                try:
                    r, _, _ = select.select([sys.stdin], [], [], 0)
                except Exception:
                    r = []

                if r:
                    cmd_line = sys.stdin.readline()
                    if not cmd_line:
                        time.sleep(0.02)
                    else:
                        cmd = cmd_line.strip()
                        if cmd:
                            print(f"[CMD] recv: {cmd!r} (capturing={capturing}, buffered_frames={len(frames)})")
                        if cmd == cmd_quit:
                            break
                        if cmd == cmd_start:
                            frames = []
                            assembler.flush()
                            capturing = True
                            _forward_line_to_device(cmd)
                            print("--> capture started")
                            continue
                        if cmd == cmd_end:
                            if not capturing:
                                print("[WARN] cmd_end received but capturing is already False; will still try infer buffered frames.")
                            _forward_line_to_device(cmd)
                            _drain_serial(0.2)
                            capturing = False
                            run_segment_if_ready("cmd_end")
                            print("--> waiting for next command...")
                            continue
                        # 其它命令也可以选择转发
                        if cmd:
                            _forward_line_to_device(cmd)

            # ====== 串口收数据（功能：从ArtPi持续读取原始数据） ======
            try:
                data = ser.read(4096)
            except Exception as e:
                if _strtobool(args.serial_reconnect):
                    _reopen_serial_with_retry(f"main loop read failed: {e}")
                    # 重连后继续主循环
                    continue
                raise
            if data:
                last_rx_t = time.monotonic()
                buf += data.decode("utf-8", errors="ignore")
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)

                    # 未开始采集则跳过（功能：只在采集状态下处理数据）
                    if not capturing:
                        continue

                    # 收到 end_token 也可触发推理（功能：支持自定义分段标记）
                    if end_token and line.strip() == end_token:
                        run_segment_if_ready("end_token")
                        continue

                    # 数据帧拼装（功能：将串口文本流组装成一帧帧动作数据）
                    parsed = assembler.push_line(line)
                    for pf in parsed:
                        frames.append(pf.values)
            else:
                # 空闲超时也可触发推理（功能：支持超时自动分段推理）
                if capturing and args.idle_timeout > 0 and frames:
                    if (time.monotonic() - last_rx_t) >= args.idle_timeout:
                        run_segment_if_ready("idle_timeout")

    except KeyboardInterrupt:
        # 仍然允许 Ctrl+C 退出：把最后一段也跑掉（功能：安全退出，数据不丢失）
        run_segment_if_ready("keyboard_interrupt")
    finally:
        # 退出前发停止命令，关闭串口（功能：确保下位机和串口资源安全释放）
        if args.send_stop:
            try:
                ser.write(args.send_stop.encode("utf-8", errors="ignore"))
                ser.flush()
            except Exception:
                pass
        ser.close()
        if button_reader is not None:
            button_reader.close()

    if seg_idx == 0:
        print("No segments inferred (no complete frames received).")
    rknn_lite.release()


if __name__ == "__main__":
    main()
