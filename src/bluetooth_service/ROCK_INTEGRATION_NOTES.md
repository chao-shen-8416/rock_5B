# ROCK BLE Integration Notes

本文档给 ROCK 端同学使用，说明当前 `ROCK/bluetooth_service` 与双手 ART-Pi2 固件对齐后的注意事项，以及后续需要接入的真实接口。

## 当前目标

当前阶段先完成模式二手动控制闭环：

1. ROCK 连接左右手 ART-Pi2 BLE。
2. ROCK 向左右手 Text Characteristic 写入控制命令。
3. ART-Pi2 根据命令开始或停止 BLE IMU Notify。
4. ROCK 接收双手 IMU Notify，解析、分流、按 `frame_seq` 对齐。
5. 模型接口先使用 stub，后续再接真实推理。

自动模式、本地特殊动作阈值、真实模型推理均不在当前最小闭环内。

## BLE UUID

左右手使用同一套 GATT UUID：

```text
Service UUID:     A74D0001-B4E7-4C5F-9D2A-F163E80ACB00
IMU Notify UUID:  A74D0002-B4E7-4C5F-9D2A-F163E80ACB00
Channel UUID:     A74D0003-B4E7-4C5F-9D2A-F163E80ACB00
Text UUID:        A74D0004-B4E7-4C5F-9D2A-F163E80ACB00
```

ROCK 写控制命令时必须写入 Text Characteristic：

```text
A74D0004-B4E7-4C5F-9D2A-F163E80ACB00
```

不要向 IMU Notify Characteristic 写命令。

## 设备配置

当前 `service_config.json` 中目标设备为：

```text
Left:
  id: ART-Pi2-IMU-L
  name: ART-Pi2-IMU-L
  address: C0:4E:51:05:34:33
  adapter: hci0

Right:
  id: ART-Pi2-IMU-R
  name: ART-Pi2-IMU-R
  address: C0:31:51:05:34:33
  adapter: hci1
```

如果真机上的 BLE 地址或适配器绑定不同，只改 `service_config.json`，不要改 UUID。

## ART-Pi2 控制命令

ART-Pi2 固件支持 3 个精确命令：

```text
CMD:START
CMD:STOP
CMD:RESET_SEQ
```

语义：

```text
CMD:START
  - ART-Pi2 清空本机 BLE frame_seq 为 0
  - 进入 running
  - BLE IMU Notify 按 90 ms 发送

CMD:STOP
  - ART-Pi2 停止 BLE IMU Notify
  - 清空本机 BLE frame_seq 为 0
  - 回到当前模式对应 sleep/standby

CMD:RESET_SEQ
  - ART-Pi2 只清空本机 BLE frame_seq 为 0
  - 不停止 BLE Notify
  - 不改变运行状态
```

关键注意：命令必须是不带换行的精确文本。

错误示例：

```text
CMD:START\n
CMD:STOP\r\n
```

正确示例：

```text
CMD:START
CMD:STOP
CMD:RESET_SEQ
```

固件会拦截所有 `CMD:` 前缀文本。未知命令会被忽略，不会进入左手语音播报路径。

## ROCK IPC: op_cmd

`service_main.py` 已新增语义化 IPC 命令：

```json
{"cmd": "op_cmd", "op": "start", "target": "both"}
{"cmd": "op_cmd", "op": "stop", "target": "both"}
{"cmd": "op_cmd", "op": "reset_seq", "target": "both"}
```

支持的 `op`：

```text
start      -> CMD:START
stop       -> CMD:STOP
reset_seq  -> CMD:RESET_SEQ
reset-seq  -> CMD:RESET_SEQ
```

支持的 `target`：

```text
both
left
right
ART-Pi2-IMU-L
ART-Pi2-IMU-R
```

`op_cmd` 内部会强制：

```python
add_newline=False
```

不要绕过 `op_cmd` 手工发送带换行的 `CMD:*`。

返回示例：

```json
{
  "status": "ok",
  "op": "start",
  "command": "CMD:START",
  "targets": ["ART-Pi2-IMU-L", "ART-Pi2-IMU-R"]
}
```

## ROCK CLI: btctl op

可以通过 CLI 发送控制命令：

```bash
python3 -m bluetooth_service.btctl op start --target both
python3 -m bluetooth_service.btctl op reset-seq --target both
python3 -m bluetooth_service.btctl op stop --target both
```

也可以只控制单手：

```bash
python3 -m bluetooth_service.btctl op start --target left
python3 -m bluetooth_service.btctl op stop --target right
python3 -m bluetooth_service.btctl op reset-seq --target ART-Pi2-IMU-L
```

`op` 子命令不提供 `--no-newline` 参数，因为控制命令固定必须无换行发送。

## BLE IMU Payload

ART-Pi2 BLE Notify payload 格式：

```text
[DATA]<timestamp_ms>,<hand_type>,<frame_seq>,ch0_ax,ch0_ay,ch0_az,ch0_gx,ch0_gy,ch0_gz,...,ch10_ax,ch10_ay,ch10_az,ch10_gx,ch10_gy,ch10_gz,ch10_mx,ch10_my,ch10_mz\n
```

字段数：

```text
72 fields after [DATA]
1 timestamp_ms
1 hand_type
1 frame_seq
60 fields for ch0-ch9
9 fields for ch10
```

BLE 路径发送 raw unfiltered integer values。TCP 路径仍是独立链路，不由本状态机控制。

## 当前 Pair/Inference 接口

`service_main.py` 已有：

```python
class BleFrame:
    timestamp_ms: int
    hand_type: str
    frame_seq: int
    imu: list[int]
    local_timestamp: float
    interpolated: bool = False

class PairedSample:
    frame_seq: int
    left: BleFrame
    right: BleFrame
    interpolated: bool
```

`fetch_pair` IPC 会返回一个已对齐的左右手样本：

```json
{"cmd": "fetch_pair"}
```

无数据时：

```json
{"status": "ok", "pair": null}
```

有数据时包含：

```text
pair.frame_seq
pair.interpolated
pair.left.timestamp_ms
pair.left.frame_seq
pair.left.imu
pair.right.timestamp_ms
pair.right.frame_seq
pair.right.imu
```

## 模型 Stub

当前真实模型还未接入。`service_main.py` 中提供了占位接口：

```python
class SignModel:
    async def predict(self, sample: PairedSample) -> ModelResult:
        return ModelResult(
            label="TODO_MODEL_OUTPUT",
            confidence=0.0,
            text=None,
            is_special_action=False,
        )
```

后续真实模型应替换：

```python
SignModel.predict()
```

输入：

```python
sample: PairedSample
```

可用数据：

```python
sample.left.imu       # left hand 69 raw IMU ints
sample.right.imu      # right hand 69 raw IMU ints
sample.frame_seq
sample.interpolated
sample.left.timestamp_ms
sample.right.timestamp_ms
```

输出建议保持：

```python
ModelResult(
    label=<识别标签>,
    confidence=<置信度>,
    text=<需要回写给左手播报的文本或 None>,
    is_special_action=<是否为特殊动作>
)
```

当前 `infer_once` IPC 用 stub 跑一次推理：

```json
{"cmd": "infer_once"}
```

无 pair 时：

```json
{"status": "ok", "result": null}
```

有 pair 时返回 stub 结果和 `frame_seq`。

## 后续真实接口需要补齐

### 1. 真实模型推理接口

需要 ROCK 同学确认：

```text
模型文件路径
模型运行框架
输入 shape
输入归一化方式
输出 label 映射表
推理是否同步或异步
是否需要滑动窗口
窗口大小和步长
```

建议先把真实模型封装在 `SignModel.predict()` 内，不要把模型代码散落到 BLE 接收和 IPC 逻辑中。

### 2. 推理循环

当前已有 `infer_once`，但还没有持续推理循环。

后续可选设计：

```text
BLE notify -> PairAligner -> paired queue -> inference loop -> result handler
```

结果处理：

```text
普通识别文本:
  ROCK 写左手 Text Characteristic，payload 为普通 UTF-8 文本，不带 CMD: 前缀

特殊动作:
  ROCK 根据自动模式流程向左右手写 CMD:RESET_SEQ / CMD:START / CMD:STOP
```

### 3. 左手播报文本回写

非命令文本仍通过左手 Text Characteristic 写入。

示例：

```bash
python3 -m bluetooth_service.btctl send "你好" --target ART-Pi2-IMU-L --no-newline
```

注意：

```text
不要让普通翻译文本以 CMD: 开头。
```

否则固件会把它当命令前缀并忽略或处理。

### 4. 自动模式特殊动作流程

自动模式后续逻辑还未完成，当前只实现了模式二最小闭环。

后续自动模式的 ROCK 侧流程大致为：

```text
1. ROCK 发现左右手都开始发送 BLE IMU
2. ROCK 向双手发送 CMD:RESET_SEQ
3. ROCK 用模型判断当前是否为特殊动作
4. 若确认开始动作，向双手发送 CMD:START
5. 后续再次检测到结束动作，向双手发送 CMD:STOP
```

具体特殊动作阈值和模型判断规则待定。

## 模式二真机测试建议

前提：

```text
左右手 ART-Pi2 已烧录带 operation_mode 的固件
左右手已上电
ROCK 已连接左右手 BLE
左右手 PC6 按键可用
```

测试步骤：

```bash
# 1. 查看连接状态
python3 -m bluetooth_service.btctl ping

# 2. 左右手各按一次 PC6，切到 manual sleep

# 3. ROCK 下发开始
python3 -m bluetooth_service.btctl op start --target both

# 4. 验证 ROCK 开始收到双手 BLE IMU 数据
python3 -m bluetooth_service.btctl ping

# 5. 可选：取一帧 pair
# 当前 btctl 未必暴露 fetch_pair CLI；可通过 IPC 或临时脚本调用 {"cmd":"fetch_pair"}

# 6. 测试清帧号但不停发
python3 -m bluetooth_service.btctl op reset-seq --target both

# 7. 测试停止
python3 -m bluetooth_service.btctl op stop --target both
```

预期：

```text
CMD:START 后双手开始 90 ms BLE Notify
CMD:RESET_SEQ 后 BLE 不停止，frame_seq 从 0 重新开始
CMD:STOP 后双手停止 BLE Notify
```

## 当前不要做的事

```text
不要修改 ART-Pi2 固件 UUID
不要修改 BLE payload 字段顺序
不要向 Notify Characteristic 写命令
不要给 CMD:* 自动追加换行
不要把真实模型逻辑写进 bt_stack.py / bt_api.py
不要把普通翻译文本写成 CMD: 前缀
不要假设 TCP 路径受 BLE 状态机控制
```

