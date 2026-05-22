from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


OUT = Path("signblstm_blstm_attention_current_structure.png")


def font(size: int, bold: bool = False):
    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def wrap_text(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.FreeTypeFont, max_w: int):
    lines = []
    for raw in text.split("\n"):
        line = ""
        for ch in raw:
            trial = line + ch
            if draw.textbbox((0, 0), trial, font=fnt)[2] <= max_w:
                line = trial
            else:
                if line:
                    lines.append(line)
                line = ch
        lines.append(line)
    return lines


def centered_text(draw, box, text, fnt, fill=(0, 0, 0), line_gap=5):
    x, y, w, h = box
    lines = wrap_text(draw, text, fnt, w - 28)
    line_heights = [draw.textbbox((0, 0), line, font=fnt)[3] - draw.textbbox((0, 0), line, font=fnt)[1] for line in lines]
    total_h = sum(line_heights) + line_gap * (len(lines) - 1)
    cy = y + (h - total_h) / 2
    for line, lh in zip(lines, line_heights):
        tw = draw.textbbox((0, 0), line, font=fnt)[2]
        draw.text((x + (w - tw) / 2, cy), line, font=fnt, fill=fill)
        cy += lh + line_gap


def arrow(draw, start, end, width=3):
    draw.line([start, end], fill=(20, 20, 20), width=width)
    x1, y1 = start
    x2, y2 = end
    if x2 >= x1:
        pts = [(x2, y2), (x2 - 12, y2 - 7), (x2 - 12, y2 + 7)]
    else:
        pts = [(x2, y2), (x2 + 12, y2 - 7), (x2 + 12, y2 + 7)]
    draw.polygon(pts, fill=(20, 20, 20))


def down_arrow(draw, start, end, width=3):
    draw.line([start, end], fill=(110, 110, 110), width=width)
    x2, y2 = end
    draw.polygon([(x2, y2), (x2 - 7, y2 - 12), (x2 + 7, y2 - 12)], fill=(110, 110, 110))


def main():
    img = Image.new("RGB", (1280, 720), "white")
    draw = ImageDraw.Draw(img)

    title_font = font(28, True)
    box_font = font(22)
    small_font = font(19)
    tiny_font = font(17)

    title = "SignBLSTM注意力网络结构（双手IMU分类）"
    tw = draw.textbbox((0, 0), title, font=title_font)[2]
    draw.text(((1280 - tw) / 2, 70), title, font=title_font, fill=(0, 0, 0))

    boxes = [
        (35, 205, 210, 190, "Input\n(B,40,138)\n左手69维\n+右手69维"),
        (275, 205, 230, 190, "2-layer BiLSTM\nhidden=192, bidir\n输出(B,40,384)"),
        (535, 205, 215, 190, "Attention\nFC1:384→192\nFC2:192→1\nSoftmax(time)"),
        (785, 205, 190, 190, "Weighted Sum\nsum(h_t * α_t)\n输出(B,384)"),
        (1015, 205, 220, 190, "FC Linear\n(384→10)\nSoftmax+Argmax"),
    ]

    for x, y, w, h, text in boxes:
        draw.rounded_rectangle([x, y, x + w, y + h], radius=16, outline=(20, 20, 20), width=3, fill="white")
        centered_text(draw, (x, y, w, h), text, box_font)

    for i in range(len(boxes) - 1):
        x, y, w, h, _ = boxes[i]
        nx, ny, nw, nh, _ = boxes[i + 1]
        arrow(draw, (x + w, y + h // 2), (nx, ny + nh // 2))

    captions = [
        (140, 432, "输入shape"),
        (390, 432, "双向时序特征"),
        (642, 432, "注意力权重(B,40,1)"),
        (880, 432, "加权时序表示"),
        (1125, 432, "输出logits(B,10)"),
    ]
    for x, y, text in captions:
        down_arrow(draw, (x, 395), (x, 425), 2)
        bbox = draw.textbbox((0, 0), text, font=small_font)
        draw.text((x - (bbox[2] - bbox[0]) / 2, y), text, font=small_font, fill=(0, 0, 0))

    # Top bracket: preprocessing source.
    draw.line([(140, 172), (1125, 172)], fill=(20, 20, 20), width=3)
    down_arrow(draw, (140, 172), (140, 205), 3)
    down_arrow(draw, (1125, 172), (1125, 205), 3)
    top_note = "预处理：左右手帧配对 → 平滑/端点检测 → 插值到40帧 → mean/std归一化"
    tb = draw.textbbox((0, 0), top_note, font=tiny_font)
    draw.text(((1280 - (tb[2] - tb[0])) / 2, 142), top_note, font=tiny_font, fill=(0, 0, 0))

    # Bottom dashed deployment/training note.
    dash_y = 550
    x0, x1 = 140, 1125
    dash = 12
    x = x0
    while x < x1:
        draw.line([(x, dash_y), (min(x + dash, x1), dash_y)], fill=(135, 135, 135), width=2)
        x += dash * 2
    down_arrow(draw, (140, 395), (140, 542), 2)
    down_arrow(draw, (1125, 395), (1125, 542), 2)
    bottom1 = "训练：BLSTM+Attention分类模型；Dropout=0.3（LSTM层间）"
    bottom2 = "部署：ONNX→RKNN，RK3588 NPU推理"
    draw.rectangle([330, 516, 950, 590], fill="white")
    for yy, bottom in [(528, bottom1), (558, bottom2)]:
        bb = draw.textbbox((0, 0), bottom, font=small_font)
        draw.text(((1280 - (bb[2] - bb[0])) / 2, yy), bottom, font=small_font, fill=(0, 0, 0))

    classes = "类别：{你，在，好，家，很，我，早上，认识，谢谢，高兴}"
    cb = draw.textbbox((0, 0), classes, font=small_font)
    draw.text(((1280 - (cb[2] - cb[0])) / 2, 615), classes, font=small_font, fill=(0, 0, 0))

    img.save(OUT)
    print(OUT.resolve())


if __name__ == "__main__":
    main()
