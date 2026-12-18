"""Invented RTL word boxes with independently controlled leg, roof and joining ink."""

from PIL import Image, ImageDraw

from heocr.ocr.tesseract import OcrLine, OcrWord


def sample(*, word="החול", bridge=None, gap=6, merge=False, dots=False, contrast=0):
    image = Image.new("L", (460, 420), 255)
    draw = ImageDraw.Draw(image)
    right, y = 320, 90
    x = right - 24 * len(word)
    anchor = OcrWord("צבע", [350, y, 418, y + 28], 96)
    target = OcrWord(word, [x, y, right, y + 28], 96)
    draw.rectangle(anchor.bbox, outline=0, width=3)
    for i, letter in enumerate(word):
        a = right - 24 * (i + 1)
        draw.rectangle((a, y, a + 19, y + 4), fill=contrast)
        draw.rectangle((a + 16, y, a + 19, y + 27), fill=contrast)
        if letter == "ה":
            draw.rectangle((a + 1, y + 5 + gap, a + 4, y + 27), fill=contrast)
            if bridge is not None:
                draw.line((a + 3, y + 5, a + 3, y + 5 + gap), fill=bridge)
            if dots:
                draw.rectangle((a + 9, y + 16, a + 11, y + 18), fill=contrast)
        else:
            draw.rectangle((a + 1, y + 4, a + 4, y + 27), fill=contrast)
    if merge:
        draw.line((x + 15, y + 2, x + 29, y + 2), fill=0)
    row = OcrLine("צבע " + word, [x, y, 418, y + 28], [96, 96], words=[anchor, target])
    return image, row
