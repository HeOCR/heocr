"""Invented two-tone contact strip with a mock page reading of just its light words."""

from PIL import Image, ImageDraw

from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord

ADDRESS = "info@example.org"
PHONE = "202-5550141"
MAIL = f"(mailto:{ADDRESS})"
TEL = "(TEL:2025550141)"


def reading(words):
    box = [words[0].bbox[0], words[0].bbox[1], words[-1].bbox[2], words[0].bbox[3]]
    return OcrLine(" ".join(w.text for w in words), box, [w.confidence for w in words], words=words)


def strip(background=115, targets=True, url=False):
    image = Image.new("L", (900, 500), 255)
    draw = ImageDraw.Draw(image)
    draw.rectangle((10, 30, 860, 94), fill=background)
    words = [OcrWord(ADDRESS, [30, 60, 200, 80], 91), OcrWord(PHONE, [680, 60, 810, 80], 94)]
    for word in words:
        draw.text((word.bbox[0], 60), word.text, fill=255)
    if targets:
        draw.text((212, 60), MAIL, fill=0)
        draw.text((505, 60), TEL, fill=0)
    if url:
        draw.text((630, 42), "https://example.org/community/summer", fill=0)
    return image, reading(words)


def vote(tel=TEL, mail=MAIL, split=False):
    words = [OcrWord(mail, [25, 16, 240, 33], 78)]
    if split:
        words.extend([OcrWord(tel[:9], [311, 16, 395, 33], 74), OcrWord(tel[9:], [395, 16, 462, 33], 71)])
    else:
        words.append(OcrWord(tel, [311, 16, 462, 33], 88))
    return OcrResult([reading(words)])
