"""Invented club stationery with a perforated tile or a pair of eights."""

from PIL import Image, ImageDraw

from heocr.ocr.tesseract import OcrLine, OcrWord


def stationery(pattern="tile"):
    page = Image.new("L", (900, 1200), 255)
    draw = ImageDraw.Draw(page)
    if pattern == "tile":
        draw.rounded_rectangle((710, 40, 829, 159), radius=26, fill=0)
        for x in (722, 758, 794):
            for y in (53, 105):
                draw.ellipse((x, y, x + 23, y + 41), 255)
    else:
        if pattern == "frame":
            draw.rectangle((710, 40, 829, 159), outline=0, width=6)
        for x in (721, 770):
            for y in (51, 100):
                draw.ellipse((x, y, x + 48, y + 48), outline=0, width=13)

    def row(text, top, group, mark=False):
        right = 680
        words = [OcrWord("88", [710, 40, 830, 160], 42)] if mark else []
        for token in text.split():
            edge = right
            for _ in token:
                draw.rectangle((right - 12, top, right - 1, top + 21), fill=20)
                right -= 16
            words.append(OcrWord(token, [right + 4, top, edge, top + 22], 96))
            right -= 12
        return OcrLine(" ".join(w.text for w in words), [right, 40 if mark else top, 830 if mark else 680,
                       160 if mark else top + 22], [w.confidence for w in words], (group, "1"), words)

    return page, [row("מועדון הקרמיקה", 61, "one"), row("חוג יצירה", 111, "two", True)]
