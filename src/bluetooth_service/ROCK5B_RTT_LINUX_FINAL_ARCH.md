# ROCK5B RTT/Linux 最终架构

## 目标

ROCK5B 使用 RK3588 八核 64 位处理器，包含 4 个 Cortex-A76、4 个 Cortex-A55，并集成 6TOPS NPU。最终部署采用虚拟化混合部署技术，使 RTT 和 Linux 同时运行。

最终职责边界：

- RTT 负责所有蓝牙行为。
- Linux 只负责 AI 推理。
- ART-Pi 不直接和 Linux 通信。
- Linux 不打开 BLE 适配器，不扫描 ART-Pi，不写 GATT。

目标链路：

```text
ART-Pi 左手/右手
  <BLE>
ROCK5B RTT 域
  - 开启/停止蓝牙采集
  - 接收 IMU notify 数据
  - 对齐左右手数据
  - 打包 paired samples
  <RTT/Linux IPC>
ROCK5B Linux 域
  - 使用 RK3588 NPU 做 RKNN 推理
  - 只返回推理结果
  <RTT/Linux IPC>
ROCK5B RTT 域
  - 通过 BLE 把结果转发给 ART-Pi
```

## 当前代码状态

`src/bluetooth_service` 不是最终 RTT/Linux 架构。

它目前是 Linux 侧 BLE 原型：

- `bt_stack.py` 使用 `bleak`/BlueZ。
- Linux 直接扫描并连接 ART-Pi。
- Linux 直接接收 BLE notify。
- Linux 目前在 `PairAligner` 中对齐左右手。
- Linux 可以通过 GATT 直接把结果写回 ART-Pi。

这套代码可以用于早期蓝牙连通性验证，但不能作为最终生产部署边界。

## 最终职责划分

### RTT 域

RTT 是 ROCK5B 系统的最外层城墙。

RTT 负责：

- BLE central/client 角色。
- 两个 ART-Pi 链路。
- start/stop/reset 命令。
- BLE notify 接收。
- `[DATA]` 文本帧解析，或等价二进制帧解析。
- 左右手配对。
- 单次会话缓存。
- 将 paired samples 发送给 Linux。
- 接收 Linux 推理结果。
- 将结果发送回 ART-Pi。

以下 BLE 命令只能由 RTT 侧发送：

```text
CMD:START
CMD:STOP
CMD:RESET_SEQ
```

### Linux 域

Linux 是内部推理域。

Linux 负责：

- RKNN runtime。
- RK3588 NPU 推理。
- 可选后处理和句子组装。
- 将紧凑推理结果返回 RTT。

Linux 不负责：

- BLE scan。
- BLE connect。
- BLE notify。
- GATT write。
- ART-Pi 生命周期。

## 推荐 RTT/Linux IPC 协议

RTT 和 Linux 之间建议使用带帧头和 CRC 的二进制协议。长期生产环境不要使用裸文本行作为主协议。

### 请求：paired IMU sample batch

RTT 发送给 Linux 的数据必须是已经对齐好的左右手 batch：

```text
magic          4 bytes   "SBL1"
version        uint16    1
type           uint16    1 = paired_sample_batch
seq            uint32
sample_count   uint16
flags          uint16
payload_len    uint32
payload        repeated samples
crc32          uint32
```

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

如果 ART-Pi 原始 IMU 值确认不会超过 `int16`，RTT 侧可以内部保存为 `int16`；但当前 Linux 服务按 `int32[69]` 解包，协议上以 `int32` 为准。

### 响应：inference result

Linux 返回同样的帧头。响应 payload 是 UTF-8 JSON：

```json
{
  "seq": 1,
  "sentence": "...",
  "recognized_words": [],
  "segments": [],
  "sample_count": 120,
  "frame_seq_first": 0,
  "frame_seq_last": 119,
  "latency_ms": 12.3
}
```

RTT 校验响应帧后解析 JSON，再决定如何通过 BLE 发给 ART-Pi。

## 迁移计划

1. 当前 Linux BLE 原型只保留为蓝牙 bring-up 测试工具。
2. 将 `parse_frame` 和 `PairAligner` 行为迁到 RTT，或用 C 按同样算法实现。
3. Linux 侧最终启动 `signblstm_deploy_past/rtt_linux_infer_service.py`。
4. Linux 推理服务复用 `signblstm_deploy_past/continuous_infer_runtime_rknn.py`。
5. 最终 Linux 部署移除 `bleak` 和 BlueZ 依赖。
6. 上板前用录制的 paired samples 做端到端测试。

## 部署规则

最终 ROCK5B 部署规则：

```text
RTT 开启蓝牙。
RTT 接收蓝牙。
RTT 拼接两只手。
RTT 发送 paired data 给 Linux。
Linux 执行 RKNN 推理。
Linux 返回推理结果给 RTT。
RTT 把结果发给 ART-Pi。
```

任何让 Linux 打开 `hci0`/`hci1` 的设计，都只能作为测试设计，不能作为最终部署设计。
