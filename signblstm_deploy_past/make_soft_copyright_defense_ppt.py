from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


OUT = "双手IMU时序信号手语识别BLSTM注意力网络训练与推理软件V1.0_软著答辩5分钟.pptx"


def set_run(run, size=20, bold=False, color=(30, 41, 59), name="Microsoft YaHei"):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor(*color)


def add_title(slide, title, subtitle=None):
    box = slide.shapes.add_textbox(Inches(0.55), Inches(0.32), Inches(12.25), Inches(0.65))
    p = box.text_frame.paragraphs[0]
    p.text = title
    p.alignment = PP_ALIGN.LEFT
    set_run(p.runs[0], 26, True, (15, 23, 42))
    line = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.RECTANGLE, Inches(0.55), Inches(1.05), Inches(1.0), Inches(0.06)
    )
    line.fill.solid()
    line.fill.fore_color.rgb = RGBColor(37, 99, 235)
    line.line.color.rgb = RGBColor(37, 99, 235)
    if subtitle:
        sub = slide.shapes.add_textbox(Inches(1.75), Inches(0.97), Inches(10.8), Inches(0.22))
        p2 = sub.text_frame.paragraphs[0]
        p2.text = subtitle
        set_run(p2.runs[0], 10, False, (100, 116, 139))


def add_footer(slide, idx):
    box = slide.shapes.add_textbox(Inches(11.9), Inches(7.15), Inches(0.8), Inches(0.22))
    p = box.text_frame.paragraphs[0]
    p.text = str(idx)
    p.alignment = PP_ALIGN.RIGHT
    set_run(p.runs[0], 9, False, (148, 163, 184))


def bullet_box(slide, x, y, w, h, bullets, size=17, line_spacing=1.05):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    for i, text in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = text
        p.level = 0
        p.space_after = Pt(7)
        p.line_spacing = line_spacing
        set_run(p.runs[0], size, False, (30, 41, 59))
    return box


def card(slide, x, y, w, h, title, body, accent=(37, 99, 235)):
    shape = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor(248, 250, 252)
    shape.line.color.rgb = RGBColor(203, 213, 225)
    bar = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, Inches(x), Inches(y), Inches(0.08), Inches(h))
    bar.fill.solid()
    bar.fill.fore_color.rgb = RGBColor(*accent)
    bar.line.color.rgb = RGBColor(*accent)
    t = slide.shapes.add_textbox(Inches(x + 0.18), Inches(y + 0.12), Inches(w - 0.3), Inches(0.28))
    p = t.text_frame.paragraphs[0]
    p.text = title
    set_run(p.runs[0], 15, True, (15, 23, 42))
    b = slide.shapes.add_textbox(Inches(x + 0.18), Inches(y + 0.5), Inches(w - 0.3), Inches(h - 0.6))
    tf = b.text_frame
    tf.word_wrap = True
    p2 = tf.paragraphs[0]
    p2.text = body
    set_run(p2.runs[0], 12, False, (51, 65, 85))


def flow(slide, labels, x=0.65, y=2.25, box_w=1.75, gap=0.28):
    for i, label in enumerate(labels):
        bx = x + i * (box_w + gap)
        shp = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, Inches(bx), Inches(y), Inches(box_w), Inches(0.7))
        shp.fill.solid()
        shp.fill.fore_color.rgb = RGBColor(239, 246, 255)
        shp.line.color.rgb = RGBColor(147, 197, 253)
        tb = slide.shapes.add_textbox(Inches(bx + 0.08), Inches(y + 0.17), Inches(box_w - 0.16), Inches(0.35))
        p = tb.text_frame.paragraphs[0]
        p.text = label
        p.alignment = PP_ALIGN.CENTER
        set_run(p.runs[0], 12, True, (30, 64, 175))
        if i < len(labels) - 1:
            arr = slide.shapes.add_shape(
                MSO_AUTO_SHAPE_TYPE.RIGHT_ARROW,
                Inches(bx + box_w - 0.02),
                Inches(y + 0.23),
                Inches(gap + 0.04),
                Inches(0.24),
            )
            arr.fill.solid()
            arr.fill.fore_color.rgb = RGBColor(100, 116, 139)
            arr.line.color.rgb = RGBColor(100, 116, 139)


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # 1
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(s, "双手IMU时序信号手语识别BLSTM注意力网络训练与推理软件V1.0", "中国软件著作权答辩｜5分钟汇报")
    hero = s.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, Inches(0.75), Inches(1.55), Inches(11.85), Inches(4.6))
    hero.fill.solid()
    hero.fill.fore_color.rgb = RGBColor(248, 250, 252)
    hero.line.color.rgb = RGBColor(203, 213, 225)
    bullet_box(
        s,
        1.1,
        1.9,
        10.9,
        2.7,
        [
            "软件目标：采集左右手多传感器数据，完成连续手语识别，并把识别文本发送至终端播报。",
            "运行环境：Rock-5B Linux + ART-Pi 双手端 + RK3588 NPU 推理。",
            "核心能力：双手数据接入、按键触发录制、帧级配对、RKNN 推理、结果回传。",
        ],
        20,
    )
    bullet_box(s, 1.1, 5.02, 10.9, 0.8, ["答辩重点：我主要说明实际运行文件、模块分工和完整业务闭环。"], 17)
    add_footer(s, 1)

    # 2
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(s, "系统总体架构", "从双手采集到识别结果播报")
    flow(s, ["左手 ART-Pi", "右手 ART-Pi", "Rock WiFi服务", "按键调度器", "RKNN推理", "左手播报"], x=0.55, y=1.55, box_w=1.72, gap=0.33)
    card(s, 0.75, 3.0, 3.7, 1.35, "通信层", "Rock 分别监听 9101/9102；ART-Pi 作为 TCP 客户端连接并上传 [DATA] 帧。", (37, 99, 235))
    card(s, 4.82, 3.0, 3.7, 1.35, "控制层", "Linux 电源键触发 START/STOP；调度器向 ART-Pi 下发 CMD:RESET_SEQ、CMD:START、CMD:STOP。", (5, 150, 105))
    card(s, 8.88, 3.0, 3.7, 1.35, "识别层", "左右手帧按 frame_seq 配对，输入 RKNN 模型，输出词序列和最终句子。", (124, 58, 237))
    bullet_box(
        s,
        0.9,
        5.0,
        11.7,
        1.0,
        ["答辩讲法：这不是单文件脚本，而是一个“采集服务 + 控制调度 + 推理模型 + 回传播报”的协同软件系统。"],
        16,
    )
    add_footer(s, 2)

    # 3
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(s, "完整业务流程", "一次按键测试对应的软件执行路径")
    flow(s, ["上电自启", "等待连接", "第一次按键", "采集数据", "第二次按键", "推理", "发送结果"], x=0.45, y=1.35, box_w=1.45, gap=0.25)
    bullet_box(
        s,
        0.8,
        2.55,
        12.0,
        3.5,
        [
            "1. systemd 启动 WiFi 服务和 orchestrator 服务。",
            "2. 左右手 ART-Pi 连接 Rock 的 9101/9102 端口，上传 IMU 数据帧。",
            "3. 第一次按键：清空缓存、重置序号、通知 ART-Pi 开始采集，同时通知 RTT 开始。",
            "4. 采集中：Rock 持续读取左右手 [DATA]，按 frame_seq 对齐成 paired samples。",
            "5. 第二次按键：停止采集、读取剩余样本、调用 RKNN 模型识别、发送结果给左手端播报。",
        ],
        17,
    )
    add_footer(s, 3)

    # 4
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(s, "实际参与运行的核心文件", "答辩时建议重点讲这页")
    files = [
        ("自启动入口", "/etc/systemd/system/signblstm-ble.service\n/etc/systemd/system/signblstm-orchestrator.service"),
        ("WiFi服务", "run_ble_service.py\nbluetooth_service/service_main_wifi.py\nbluetooth_service/service_config_wifi.json"),
        ("IPC与控制", "bluetooth_service/bt_ipc.py\nbluetooth_service/ipc_client.py\nbluetooth_service/btctl.py"),
        ("配对与解析", "bluetooth_service/service_main.py\nparse_frame / PairAligner / PairedSample"),
        ("调度与按键", "rtt_ble_orchestrator.py\nbluetooth_service/button_controller.py"),
        ("推理资源", "continuous_infer_runtime_rknn.py\npreprocess_runtime.py\nmodels/signblstm_rk3588.rknn\nnormalize_mean/std.npy、label2class.json"),
    ]
    for i, (title, body) in enumerate(files):
        x = 0.65 + (i % 2) * 6.2
        y = 1.35 + (i // 2) * 1.75
        card(s, x, y, 5.75, 1.35, title, body, [(37, 99, 235), (5, 150, 105), (124, 58, 237)][i % 3])
    add_footer(s, 4)

    # 5
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(s, "核心算法与数据处理", "连续手语识别的软件实现")
    card(s, 0.75, 1.45, 3.6, 1.4, "数据格式", "ART-Pi 上报 [DATA]：时间戳、左右手标识、frame_seq、69维 IMU 特征。", (37, 99, 235))
    card(s, 4.85, 1.45, 3.6, 1.4, "双手配对", "PairAligner 根据 frame_seq 对齐左右手数据，必要时处理丢帧和插值。", (5, 150, 105))
    card(s, 8.95, 1.45, 3.6, 1.4, "模型推理", "对窗口序列做平滑、归一化和长度调整，调用 RKNNLite 在 NPU 上推理。", (124, 58, 237))
    bullet_box(
        s,
        0.9,
        3.45,
        11.7,
        2.1,
        [
            "推理输出不是单帧分类，而是连续窗口预测：先得到窗口级词结果，再聚合为词段和最终句子。",
            "系统支持 active_hand、窗口长度候选、置信度阈值、动作端点检测等参数，便于实测调优。",
            "最终结果通过控制通道回发给 ART-Pi，用于屏幕显示或语音播报。",
        ],
        17,
    )
    add_footer(s, 5)

    # 6
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(s, "模型处理细节", "从双手 IMU 时序到连续手语文本")
    flow(s, ["原始IMU帧", "左右手配对", "平滑/归一化", "窗口切片", "BLSTM注意力", "词段合并", "句子输出"], x=0.45, y=1.25, box_w=1.45, gap=0.25)
    card(s, 0.75, 2.45, 3.75, 1.35, "输入张量", "每帧由左手 69 维 + 右手 69 维组成，合并为 138 维时序特征；连续动作形成 T x 138 序列。", (37, 99, 235))
    card(s, 4.8, 2.45, 3.75, 1.35, "预处理", "对时序信号进行因果滑动平均、端点裁剪、长度插值到固定窗口，并使用训练集 mean/std 做归一化。", (5, 150, 105))
    card(s, 8.85, 2.45, 3.75, 1.35, "模型推理", "训练阶段使用 BLSTM 与注意力机制建模前后时序依赖；部署阶段转换为 RKNN，在 RK3588 NPU 上执行推理。", (124, 58, 237))
    bullet_box(
        s,
        0.9,
        4.35,
        11.7,
        1.7,
        [
            "连续识别采用滑动窗口：每个窗口输出类别概率和置信度，低置信度窗口会被过滤。",
            "后处理按时间顺序聚类相同类别窗口，合并为词段，再映射 label2class 得到中文词语。",
            "最终句子由识别词序列组成，并支持根据候选窗口长度和置信度进行结果选择。",
        ],
        16,
    )
    add_footer(s, 6)

    # 7
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(s, "部署与验证方式", "说明软件已经具备工程运行能力")
    bullet_box(
        s,
        0.85,
        1.35,
        11.8,
        2.0,
        [
            "自启动：systemd 管理两个服务，Rock 上电后自动启动采集服务和按键调度器。",
            "在线检查：btctl.py ping 可查看左右手连接状态和可发送状态。",
            "日志定位：journalctl 分别观察 WiFi 服务和 orchestrator，定位连接、命令、推理、发送链路。",
        ],
        18,
    )
    card(s, 1.0, 4.0, 5.4, 1.35, "常用验证命令", "systemctl status\njournalctl -u signblstm-ble.service -f\njournalctl -u signblstm-orchestrator.service -f", (37, 99, 235))
    card(s, 6.9, 4.0, 5.4, 1.35, "链路验证命令", "python3 bluetooth_service/btctl.py ping\npython3 bluetooth_service/btctl.py send 'SAY:测试' --target ART-Pi2-IMU-L", (5, 150, 105))
    add_footer(s, 7)

    # 8
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(s, "总结", "答辩收尾")
    bullet_box(
        s,
        0.9,
        1.45,
        11.6,
        3.2,
        [
            "本软件实现了双手端传感器数据采集、按键控制、连续手语识别和结果回传的完整闭环。",
            "核心代码覆盖通信服务、数据解析配对、调度控制、NPU 推理和部署自启动，具备可运行、可测试、可维护的工程结构。",
            "软件著作权答辩建议强调：不是单纯模型文件，而是围绕实际硬件运行的完整软件系统。",
        ],
        20,
    )
    card(s, 1.2, 5.25, 10.8, 0.75, "一句话总结", "双 ART-Pi 采集，Rock-5B 协调控制，RKNN 模型识别，左手端完成结果反馈。", (37, 99, 235))
    add_footer(s, 8)

    prs.save(OUT)


if __name__ == "__main__":
    main()
