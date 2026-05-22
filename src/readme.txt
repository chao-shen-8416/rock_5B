preprocessed_code文件夹存储正式预处理之前的代码：
	check_timestamps用于检索数据集中的时间戳，避免有	异常时间戳进入后续训练
	
	math_num用于计算最大帧数，第二大帧数，最小帧数，	第二小帧数，平均帧数。

	guolv用于查找得出数据集中所有录数据者都录了的数据	集


推理/部署（Rock 5B / 本地联调）：
1) 训练后会生成模型权重：
	- models/signblstm_best.pth（验证集最好，推荐部署用）
	- models/signblstm_last.pth（最后一轮，便于对照）

2) 部署推理所需的“数据侧文件”（必须和训练一致）：
	- data/processed/final_blstm_dataset/normalize/normalize_mean.npy
	- data/processed/final_blstm_dataset/normalize/normalize_std.npy
	- data/processed/final_blstm_dataset/meta/label2class.json

3) 推理脚本：src/infer.py
	- 输入是一个 .npy 文件，shape=(T,F) 或 (1,T,F)。
	- 脚本内部会做：平滑 -> 端点检测 -> 定长(SEQ_LEN=40) -> 用训练 mean/std 归一化 -> 模型预测。

示例命令（用测试集样本做自检）：
python src/infer.py --input_npy data/processed/final_blstm_dataset/test/test_data.npy --ckpt models/signblstm_best.pth --dataset_dir data/processed/final_blstm_dataset --device cpu

备注：
- 如果你从串口/网络收到的是“逐帧流数据”，在推理前先把一段动作收集成二维数组 frames (T,69)，然后调用 src/preprocess_runtime.py 里的 preprocess_frames(frames) 即可。


ONNX 导出 + RKNN 转换（跑 NPU 的必经之路）：
关键概念：
- rknn_toolkit_lite2（你现在加进来的这个）：只能在板端加载 .rknn 并推理，不能把 onnx/pytorch 转成 rknn。
- rknn-toolkit2：只能在 PC 端（通常 x86_64 Ubuntu）做转换：ONNX -> .rknn。

步骤 A：导出 ONNX（在你当前训练环境/Windows 也能做）
1) 安装依赖：pip install onnx
2) 导出：
	python src/export_onnx.py --ckpt models/signblstm_best.pth --dataset_dir data/processed/final_blstm_dataset --output models/signblstm.onnx

步骤 B：ONNX -> RKNN（需要 x86_64 Ubuntu + rknn-toolkit2）
1) 在 Ubuntu 环境安装 rknn-toolkit2（按瑞芯微官方文档/版本要求安装）
2) 转换（以 Rock 5B=rk3588 为例）：
	python src/convert_to_rknn.py --onnx models/signblstm.onnx --output models/signblstm_rk3588.rknn --target rk3588

步骤 C：板端推理（Rock 5B 上用 rknn_toolkit_lite2）
1) 在板端安装对应的 rknn_toolkit_lite2 whl（aarch64）：
	pip install rknn_toolkit_lite2-*.whl
本目录各代码功能与使用阶段说明：

【数据预处理与分析】
- preprocessed_code/check_timestamps.py：检查原始数据集时间戳异常，避免异常数据进入训练。
- preprocessed_code/check_type.py：检查原始数据特征列类型，辅助数据清洗。
- preprocessed_code/guolv.py：筛选所有采集者都录制过的手语词汇，生成共用数据集。
- preprocessed_code/math_num.py：统计各采集者/动作的帧数，输出最大、最小、平均帧数等分析报告。

- blstm_data_pipeline.py：主数据流水线，完成原始数据的清洗、分组、归一化、切分训练/验证/测试集，生成最终训练用数据。

【模型训练与日志】
- model.py：定义SignBLSTM双向LSTM手语识别模型结构。
- train.py：训练主程序，加载数据集，训练模型并保存权重，输出训练日志。
- plot_train_log.py：绘制训练/验证损失与准确率曲线，生成训练过程可视化图片。

【推理与部署】
- preprocess_runtime.py：推理/部署阶段的轻量级数据预处理（平滑、端点检测、定长、归一化），与训练阶段保持一致。
- infer.py：本地PyTorch模型推理脚本，输入npy数据，输出识别结果。
- infer_rknn.py：RKNN Lite（如Rock 5B板端）推理脚本，调用.rknn模型进行推理。
- serial_infer_rknn.py：串口实时推理脚本，支持从串口接收流式数据并推理，适合嵌入式部署。

【模型导出与转换】
- export_onnx.py：将PyTorch权重导出为ONNX格式，便于后续NPU部署。
- convert_to_rknn.py：在Linux下将ONNX模型转换为RKNN格式（需rknn-toolkit2）。

【使用阶段说明】
1. 数据准备与分析：preprocessed_code/下各脚本、blstm_data_pipeline.py
2. 模型训练：train.py、model.py
3. 训练日志可视化：plot_train_log.py
4. 推理/部署：preprocess_runtime.py、infer.py、infer_rknn.py、serial_infer_rknn.py
5. 模型导出/转换：export_onnx.py、convert_to_rknn.py

详细用法请参考各脚本内注释和参数说明。
注意（很常见的坑）：
- 如果你是用 `sudo echo "" > logs_tuili.txt` / `sudo sh -c "> logs_tuili.txt"` 之类方式清空，往往会把文件属主变成 root，
	而你的 service 通常是 `User=rock`，这会导致后续 `>> logs_tuili.txt` 追加失败，看起来就像“推理没输出”。
- 推荐用同一个用户清空：`sudo -u rock truncate -s 0 /home/rock/signblstm_deploy/logs_tuili.txt`
- 如果已经写不进去了，先修复权限：
	- `sudo chown rock:rock /home/rock/signblstm_deploy/logs_tuili.txt`
	- `sudo chmod 664 /home/rock/signblstm_deploy/logs_tuili.txt`
	然后 `sudo systemctl restart signblstm-serial.service`
四、你之前的“接显示器就不自启”仍然成立，但要注意

如果你保留了我之前给的 ExecCondition（检测 HDMI/DP connected 就跳过启动），那就会符合你“接屏不自启”的需求
但这样也意味着：你接屏调试时，服务可能不会启动（属于预期行为）
你确认一下：你的 data_start/data_stop 是“停止/开始整个推理程序”，还是“程序内部的一个状态切换（不退出进程）”？如果是后者，我建议走方案 C（给脚本加一个无屏可用的控制口），我可以按你脚本现有结构给你最小改动实现。


五、用板载按键代替键盘输入（无屏也可用）

你们现在的目标是：
按键第一次：向 ArtPi 串口发送 data_start（开始采集）
按键第二次：向 ArtPi 串口发送 data_stop（停止采集），并立即对本段数据做一次推理

我已经把“监听 /dev/input/eventX 的按键 → 在脚本里切换 start/stop”的逻辑集成进 src/serial_infer_rknn.py，特点：
- 不依赖 python-evdev（直接读 Linux input event）
- systemd 后台启动也能接收按键（不需要 HDMI/键盘）
- 外接显示屏调试时，终端会打印按键触发与发送的命令

1）权限：让 rock 用户可读串口 + 可读按键输入设备
sudo usermod -aG dialout rock
sudo usermod -aG input rock
sudo reboot

2）先在板端列出可用的输入设备（找出板载按键属于哪个 event）
在板端执行（注意路径按你们部署目录调整）：
python3 serial_infer_rknn.py --button_list 1

输出会类似：
- /dev/input/event2: name='gpio-keys' phys=''

如果你看到 name 含 gpio-keys / keys / powerkey，一般就是它。

3）修改 systemd ExecStart：启用按键控制，并让脚本启动后先“等待按键”

核心参数说明：
- --button_device：/dev/input/eventX 或 auto（自动挑 gpio-keys/powerkey）
- --button_key_codes：允许触发的按键 key code。默认 116(KEY_POWER)。如果你用的不是电源键，需要换成对应 code
- --button_grab 1：对按键设备做独占 grab，尽量阻止系统同时处理该按键（尤其是电源键）
- --start_mode wait：启动后不采集，等待按键（第一次按下才发 data_start）
- --interactive 0：不依赖 stdin（systemd 下也不会有 TTY）
- --serial_exclusive 1：以独占方式打开串口，避免多进程/多服务同时打开同一 /dev/ttyACM0（默认已开启）
- --serial_reconnect 1：串口读失败/断连时自动重连并继续跑（默认已开启）

示例（推荐先用 auto + 默认 116 试一下；如果按电源键会触发系统休眠/关机，务必加 --button_grab 1）：
ExecStart=/usr/bin/python3 -u serial_infer_rknn.py --port /dev/ttyACM0 --baud 115200 --interactive 0 --start_mode wait --button_device auto --button_grab 1 --forward_cmd 1

调试提示：脚本默认使用串口独占打开（--serial_exclusive 1）。如果 service 已经在后台运行占用了 /dev/ttyACM0，你再手动运行会看到类似：
"Could not exclusively lock port /dev/ttyACM0: Resource temporarily unavailable"。
这时需要先 stop 服务再手动跑：
sudo systemctl stop signblstm-serial.service
或者仅用于临时调试时加参数关闭独占：--serial_exclusive 0（不推荐长期使用）。

如果你已经确定了 event 设备（例如 /dev/input/event2），建议写死并加等待：
ExecStartPre=/bin/sh -c 'until [ -e /dev/input/event2 ]; do sleep 1; done'
ExecStart=/usr/bin/python3 -u serial_infer_rknn.py --port /dev/ttyACM0 --baud 115200 --interactive 0 --start_mode wait --button_device /dev/input/event2 --button_key_codes 116 --button_grab 1 --forward_cmd 1

4）电源键注意事项（如果你打算用 Power Button 当控制键）
很多发行版默认“按电源键会关机/弹窗”，会抢走事件。
如果你确实要用电源键触发 data_start/data_stop：

优先建议：在脚本参数里开启 --button_grab 1（独占按键设备）。如果 grab 失败（通常是权限不足），再考虑改 logind。

建议把 logind 的电源键行为设为忽略（避免按键触发 suspend/shutdown，进而导致 USB 串口 /dev/ttyACM0 短暂断连，让程序在 ser.read() 报错退出）：

sudo sed -i 's/^#\?HandlePowerKey=.*/HandlePowerKey=ignore/' /etc/systemd/logind.conf
sudo sed -i 's/^#\?HandlePowerKeyLongPress=.*/HandlePowerKeyLongPress=ignore/' /etc/systemd/logind.conf
sudo systemctl restart systemd-logind

（如果你用的是 recovery/maskrom 这类 GPIO 按键，一般不需要改这项。）

5）如何确认按键 key code
我在脚本里默认用 116(KEY_POWER)。不同板子/内核映射可能不同。
最稳的方法是用 evtest 看 code：
sudo apt-get install -y evtest
sudo evtest /dev/input/event2
按一下你想用的按键，会看到类似 "code 116 (KEY_POWER), value 1"。
然后把 --button_key_codes 改成那个数字即可。
