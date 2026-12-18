"""Fictional craft workshop heading with short, wide letterforms."""

from PIL import Image, ImageDraw

from heocr.ocr.tesseract import OcrLine, OcrWord

DRAFT = "מועד, סד נה יצ ירה"
PRINTED = "מועד, סדנה יצירה"


def workshop(*, tall=False, separate=False, numeric=False):
    image = Image.new("L", (800, 950), 255)
    draw = ImageDraw.Draw(image)
    for x, count in ((440, 4), (336, 4), (208, 5)):
        for i in range(count):
            a = x + i * 22
            draw.rectangle((a, 68, a + 17, 71), fill=20)
            draw.rectangle((a + 14, 68, a + 17, 95 if tall else 87), fill=35)
    if separate:
        draw.rectangle((241, 68, 252, 87), fill=255)
        draw.rectangle((272, 68, 284, 87), fill=255)
    fragments = [("מועד,", 440, 524), ("סד", 380, 420), ("נה", 336, 376)]
    if numeric:
        fragments.extend([("יצ", 285, 314), ("47", 253, 271), ("רה", 208, 240)])
    else:
        fragments.extend([("יצ", 274, 314), ("ירה", 208, 270)])
    words = [OcrWord(text, [a, 61, b, 95], 38) for text, a, b in fragments]
    return image, OcrLine(" ".join(w.text for w in words), [208, 61, 524, 95], [38] * len(words), words=words)
