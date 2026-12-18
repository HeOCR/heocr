"""Original Hebrew event labels with independently removable quote strokes."""

from PIL import Image, ImageDraw, ImageOps

from heocr.ocr.tesseract import OcrLine, OcrWord


def edge(strokes, stop, low):
    tile = Image.new("L", (72, 36), 255)
    draw = ImageDraw.Draw(tile)
    x = 12 if stop else 0
    if stop:
        draw.rectangle((0, 27, 4, 31), fill=0)
    draw.line([(x + 8, 0), (x + 1, 10), (x + 1, 25), (x + 8, 35)], fill=0, width=3)
    for i in range(strokes):
        u, v = x + 14 + 10 * i, 17 if low else 5
        draw.rectangle((u, v, u + 4, v + 13), fill=0)
    draw.rectangle((x + 37, 5, x + 55, 31), outline=0, width=4)
    return tile


def caption(*, opening=2, closing=2, stop="", low=False, pair=True, mark='"', suffix=False):
    image = Image.new("L", (640, 800), 255)
    text = '("משחקי קופסה)' if pair else '("שחמט)'
    text = text.replace('"', mark) + stop
    left = 170 if pair else 350
    image.paste(edge(closing, stop, low), (left, 80))
    image.paste(ImageOps.mirror(edge(opening, False, False)), (458, 80))
    tokens = text.split()
    boxes = [[370, 80, 530, 116], [170, 80, 340, 116]] if pair else [[350, 80, 530, 116]]
    if suffix:
        boxes.append([80, 80, 140, 116])
        tokens.append("24")
        text += " 24"
    words = [OcrWord(t, box, 62) for t, box in zip(tokens, boxes, strict=True)]
    return image, OcrLine(text, [boxes[-1][0], 80, 530, 116], [62] * len(words), words=words)
