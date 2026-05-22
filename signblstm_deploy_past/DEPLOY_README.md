# ROCK5B RTT/Linux 最终部署说明

## 1. 最终运行逻辑

最终逻辑必须按下面这条链路走：

```text
1. ROCK5B 启动后，RTT 自动连接两个 ART-Pi。
2. ROCK 端按键第一次按下：
   RTT 向两个 ART-Pi 发送开始采集指令。
3. 采集期间：
   RTT 接收两只手 BLE 数据。
   RTT 负责左右手拼接。
   RTT 把拼好的 paired samples 持续发送给 Linux。
4. ROCK 端按键第二次按下：
   RTT 向两个 ART-Pi 发送结束采集指令。
   RTT 向 Linux 发送 session end。
5. Linux 收到 end 后：
   使用 RK3588 NPU / RKNN 推理成句子或单词。
   Linux 把结果返回 RTT。
6. RTT 收到结果后：
   RTT 自动把句子或单词发送给左手 ART-Pi。
```

职责边界：

```text
RTT：按键、蓝牙、start/stop、左右手拼接、结果回发 ART-Pi
Linux：只接收 RTT 数据、缓存一段采集、收到 end 后推理、返回结果
```

最终部署时不要让 Linux 打开蓝牙。

## 2. 拷贝目录

把整个 `signblstm_deploy_past` 文件夹拷到 ROCK5B Linux 侧，例如：

```bash
/home/rock/signblstm_deploy_past
```

进入目录：

```bash
cd /home/rock/signblstm_deploy_past
```

## 3. 安装依赖

基础依赖：

```bash
pip3 install numpy pyserial
```

安装和板端 Python 版本匹配的 RKNN Lite wheel。

Python 3.8 示例：

```bash
pip3 install ./wheels/rknn_toolkit_lite2-1.5.2-cp38-cp38-linux_aarch64.whl
```

其他 Python 版本从这里选：

```bash
ls rknn_toolkit_lite2/packages/
```

例如：

```bash
pip3 install ./rknn_toolkit_lite2/packages/rknn_toolkit_lite2-1.5.2-cp39-cp39-linux_aarch64.whl
pip3 install ./rknn_toolkit_lite2/packages/rknn_toolkit_lite2-1.5.2-cp310-cp310-linux_aarch64.whl
```

## 4. 启动 Linux 推理服务

### TCP 模式

如果 RTT 和 Linux 之间有虚拟网络通道：

```bash
cd /home/rock/signblstm_deploy_past
python3 rtt_linux_infer_service.py \
  --transport tcp \
  --protocol binary \
  --host 0.0.0.0 \
  --port 9100 \
  --rknn models/signblstm_rk3588.rknn \
  --dataset_dir data/processed/final_blstm_dataset \
  --active_hand both
```

RTT 连接 Linux 的 `9100` 端口。

### 串口模式

如果 RTT/Linux 之间是 UART 或虚拟串口：

```bash
cd /home/rock/signblstm_deploy_past
python3 rtt_linux_infer_service.py \
  --transport serial \
  --protocol binary \
  --device /dev/ttyFIQ0 \
  --baud 921600 \
  --rknn models/signblstm_rk3588.rknn \
  --dataset_dir data/processed/final_blstm_dataset \
  --active_hand both
```

把 `/dev/ttyFIQ0` 改成实际 RTT/Linux 通道设备。

## 5. RTT 发给 Linux 的 JSON 调试协议

前期建议先用 JSON 调试：

```bash
python3 rtt_linux_infer_service.py \
  --transport tcp \
  --protocol json \
  --host 0.0.0.0 \
  --port 9100
```

RTT 第一次按键后，先发 `start`：

```json
{"cmd":"start","seq":1}
```

Linux 返回：

```json
{"ok":true,"data":{"status":"started","seq":1,"session_id":1,"sample_count":0}}
```

采集期间，RTT 持续发送 `append`。每条可以带一个或多个已经拼好的 sample：

```json
{
  "cmd": "append",
  "seq": 2,
  "samples": [
    {
      "frame_seq": 0,
      "left_ts_ms": 1000,
      "right_ts_ms": 1000,
      "interpolated": false,
      "left_imu": [69个整数],
      "right_imu": [69个整数]
    }
  ]
}
```

Linux 返回：

```json
{"ok":true,"data":{"status":"appended","session_id":1,"appended":1,"sample_count":1,"seq":2}}
```

RTT 第二次按键后，先向 ART-Pi 发结束采集指令，然后向 Linux 发 `end`：

```json
{"cmd":"end","seq":999}
```

Linux 推理完成后返回：

```json
{
  "ok": true,
  "data": {
    "seq": 999,
    "session_id": 1,
    "sentence": "...",
    "recognized_words": ["..."],
    "segments": [],
    "sample_count": 120,
    "frame_seq_first": 0,
    "frame_seq_last": 119,
    "latency_ms": 12.3
  }
}
```

RTT 取 `sentence`。如果 `sentence` 为空，可以取 `recognized_words`。然后 RTT 把结果发给左手 ART-Pi。

## 6. 二进制生产协议

生产环境建议使用 little-endian 二进制帧。

统一帧头：

```text
magic          4 bytes   "SBL1"
version        uint16    1
type           uint16
seq            uint32
sample_count   uint16
flags          uint16
payload_len    uint32
payload        bytes
crc32          uint32
```

CRC 计算范围：

```text
header + payload
```

消息类型：

```text
1 = TYPE_PAIRED_SAMPLE_BATCH   兼容旧逻辑：一包数据立刻推理
2 = TYPE_INFERENCE_RESULT      Linux 返回推理结果
3 = TYPE_SESSION_START         RTT 通知 Linux 开始一次采集
4 = TYPE_SESSION_APPEND        RTT 发送采集期间的 paired samples
5 = TYPE_SESSION_END           RTT 通知 Linux 结束采集并触发推理
6 = TYPE_ACK                   Linux 确认 start/append
255 = TYPE_ERROR               Linux 返回错误
```

`TYPE_SESSION_START`：

```text
sample_count = 0
payload_len = 0
```

`TYPE_SESSION_APPEND` 的 payload 是 `sample_count` 个 sample 连续排列。

每个 sample：

```text
frame_seq       uint32
left_ts_ms      uint32
right_ts_ms     uint32
interpolated    uint8
reserved        uint8[3]
left_imu        int32[69]
right_imu       int32[69]
```

`TYPE_SESSION_END`：

```text
sample_count = 0
payload_len = 0
```

Linux 对 `TYPE_SESSION_END` 返回 `TYPE_INFERENCE_RESULT`，payload 是 UTF-8 JSON：

```json
{
  "seq": 999,
  "session_id": 1,
  "sentence": "...",
  "recognized_words": ["..."],
  "sample_count": 120,
  "latency_ms": 12.3
}
```

## 7. RTT 侧状态机建议

RTT 侧建议实现如下状态机：

```text
BOOT:
  自动连接左手 ART-Pi
  自动连接右手 ART-Pi
  自动连接 Linux 推理服务
  状态进入 IDLE

IDLE:
  按键按下：
    清空 RTT 左右手缓存
    向 Linux 发 TYPE_SESSION_START
    向两个 ART-Pi 发 CMD:RESET_SEQ
    向两个 ART-Pi 发 CMD:START
    状态进入 RECORDING

RECORDING:
  持续接收两只手 BLE 数据
  RTT 按 frame_seq 拼接左右手
  拼好后立刻向 Linux 发 TYPE_SESSION_APPEND

  按键再次按下：
    向两个 ART-Pi 发 CMD:STOP
    向 Linux 发 TYPE_SESSION_END
    等 Linux 返回 TYPE_INFERENCE_RESULT
    取 sentence 或 recognized_words
    通过 BLE 发给左手 ART-Pi
    状态回到 IDLE
```

## 8. 不要启动旧 BLE 服务

最终部署不要启动：

```bash
python3 run_ble_service.py
```

这个旧脚本会让 Linux 使用 BlueZ/bleak 直接操作蓝牙，和最终架构冲突。

最终 Linux 侧只启动：

```bash
python3 rtt_linux_infer_service.py ...
```
