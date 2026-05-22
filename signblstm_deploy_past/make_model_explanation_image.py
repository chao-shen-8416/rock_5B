from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


OUT = Path("model_explanation_no_code.png")


def get_font(size: int, bold: bool = False):
    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def text_size(draw, text, font):
    box = draw.textbbox((0, 0), text, font=font)
    return box[2] - box[0], box[3] - box[1]


def wrap(draw, text, font, max_w):
    lines = []
    for raw in text.split("\n"):
        line = ""
        for ch in raw:
            trial = line + ch
            if text_size(draw, trial, font)[0] <= max_w:
                line = trial
            else:
                if line:
                    lines.append(line)
                line = ch
        if line:
            lines.append(line)
    return lines


def center_text(draw, rect, text, font, fill=(20, 20, 20), gap=6):
    x, y, w, h = rect
    lines = wrap(draw, text, font, w - 28)
    heights = [text_size(draw, line, font)[1] for line in lines]
    total = sum(heights) + gap * max(0, len(lines) - 1)
    cy = y + (h - total) / 2
    for line, th in zip(lines, heights):
        tw, _ = text_size(draw, line, font)
        draw.text((x + (w - tw) / 2, cy), line, font=font, fill=fill)
        cy += th + gap


def arrow(draw, p1, p2, color=(31, 41, 55), width=3):
    draw.line([p1, p2], fill=color, width=width)
    x1, y1 = p1
    x2, y2 = p2
    if abs(x2 - x1) >= abs(y2 - y1):
        if x2 >= x1:
            pts = [(x2, y2), (x2 - 13, y2 - 7), (x2 - 13, y2 + 7)]
        else:
            pts = [(x2, y2), (x2 + 13, y2 - 7), (x2 + 13, y2 + 7)]
    else:
        if y2 >= y1:
            pts = [(x2, y2), (x2 - 7, y2 - 13), (x2 + 7, y2 - 13)]
        else:
            pts = [(x2, y2), (x2 - 7, y2 + 13), (x2 + 7, y2 + 13)]
    draw.polygon(pts, fill=color)


def box(draw, rect, title, body, title_font, body_font, outline=(30, 30, 30), fill=(255, 255, 255)):
    x, y, w, h = rect
    draw.rounded_rectangle([x, y, x + w, y + h], radius=18, outline=outline, width=3, fill=fill)
    title_h = 42
    draw.rounded_rectangle([x, y, x + w, y + title_h], radius=18, outline=outline, width=0, fill=(245, 247, 250))
    draw.rectangle([x, y + title_h - 16, x + w, y + title_h], fill=(245, 247, 250))
    tw, th = text_size(draw, title, title_font)
    draw.text((x + (w - tw) / 2, y + 10), title, font=title_font, fill=(15, 23, 42))
    center_text(draw, (x + 8, y + title_h + 4, w - 16, h - title_h - 8), body, body_font)


def main():
    img = Image.new("RGB", (1600, 900), "white")
    draw = ImageDraw.Draw(img)

    title_font = get_font(38, True)
    sub_font = get_font(22)
    box_title = get_font(22, True)
    box_body = get_font(20)
    small = get_font(18)

    title = "双手IMU时序信号手语识别模型实现方案"
    tw, _ = text_size(draw, title, title_font)
    draw.text(((1600 - tw) / 2, 42), title, font=title_font, fill=(0, 0, 0))
    subtitle = "核心思想：双手时序特征融合 + 双向时序建模 + 注意力关键帧选择 + 窗口级连续识别"
    sw, _ = text_size(draw, subtitle, sub_font)
    draw.text(((1600 - sw) / 2, 98), subtitle, font=sub_font, fill=(65, 65, 65))

    # Main model chain
    top_y = 190
    bw, bh = 245, 160
    xs = [55, 365, 675, 985, 1295]
    main = [
        ("输入", "左右手IMU\n40帧时序片段\n每帧138维特征"),
        ("预处理", "平滑降噪\n时间对齐\n定长插值\n归一化"),
        ("BLSTM", "双层双向LSTM\n同时学习过去与未来\n动作变化模式"),
        ("注意力", "为每个时间帧分配权重\n突出关键姿态\n压缩成动作表示"),
        ("分类输出", "全连接分类\n输出各手语词概率\n选择最高置信类别"),
    ]
    for x, (t, b) in zip(xs, main):
        box(draw, (x, top_y, bw, bh), t, b, box_title, box_body)
    for i in range(4):
        arrow(draw, (xs[i] + bw, top_y + bh // 2), (xs[i + 1], top_y + bh // 2))

    # Layer detail band
    band_y = 410
    draw.rounded_rectangle([55, band_y, 1540, band_y + 130], radius=20, outline=(160, 160, 160), width=2, fill=(250, 250, 250))
    detail_title = "模型内部层次"
    draw.text((80, band_y + 18), detail_title, font=box_title, fill=(15, 23, 42))
    details = [
        "输入张量：B × 40 × 138",
        "双向时序特征：B × 40 × 384",
        "注意力权重：B × 40 × 1",
        "动作级表示：B × 384",
        "类别概率：B × 10",
    ]
    dx = 120
    for i, d in enumerate(details):
        x = dx + i * 285
        draw.ellipse([x, band_y + 65, x + 16, band_y + 81], fill=(30, 64, 175))
        draw.text((x + 25, band_y + 58), d, font=small, fill=(20, 20, 20))

    # Continuous recognition chain
    lower_y = 610
    lower = [
        ("连续动作流", "实际测试中是一段连续动作，不预先知道词边界"),
        ("滑动窗口", "把连续信号切成多个短窗口，每个窗口独立识别"),
        ("词段合并", "相邻同类窗口聚合，过滤低置信度噪声"),
        ("句子结果", "词序列映射为中文结果，用于显示或播报"),
    ]
    lw, lh = 305, 135
    lxs = [100, 475, 850, 1225]
    for x, (t, b) in zip(lxs, lower):
        box(draw, (x, lower_y, lw, lh), t, b, box_title, box_body, outline=(55, 65, 81), fill=(255, 255, 255))
    for i in range(3):
        arrow(draw, (lxs[i] + lw, lower_y + lh // 2), (lxs[i + 1], lower_y + lh // 2))

    arrow(draw, (1417, top_y + bh), (1417, lower_y), color=(90, 90, 90), width=3)
    bridge = "单窗口分类模型\n扩展为连续识别"
    center_text(draw, (1250, 465, 270, 85), bridge, small, fill=(55, 55, 55))

    note = "实现特点：不直接手写规则识别动作，而是让BLSTM学习动作时序；注意力层自动关注关键帧，后处理负责把窗口分类结果组合成连续文本。"
    nw, _ = text_size(draw, note, small)
    draw.text(((1600 - nw) / 2, 820), note, font=small, fill=(60, 60, 60))

    img.save(OUT)
    print(OUT.resolve())


if __name__ == "__main__":
    main()
