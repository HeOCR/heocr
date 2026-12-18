"""Invented Hebrew storage instructions with detached punctuation."""

from PIL import Image, ImageDraw

from heocr.ocr.tesseract import OcrLine, OcrWord


def _row(items):
    words = [OcrWord(text, box, 94) for text, box in items]
    return OcrLine(" ".join(w.text for w in words),
                   [words[-1].bbox[0], 30, words[0].bbox[2], 46], [94] * len(words), words=words)


def stops(*, marker=False, dot=(0, 12, 3, 15)):
    label = _row([("אריזה", [204, 30, 246, 46]), ("סגורה.", [144, 30, 194, 46])])
    if marker:
        label.words[-1].text = "סגורה"
        label.text = "אריזה סגורה"
        rows = [_row([("24", [256, 30, 281, 46])]), label]
    else:
        rows = [label]
    page = Image.new("L", (400, 500), 255)
    draw = ImageDraw.Draw(page)
    target = rows[0].words[-1]
    for row in rows:
        for word in row.words:
            x, y, r, b = word.bbox
            if word is target:
                if dot:
                    a, top, end, bottom = dot
                    draw.rectangle((x + a, y + top, x + end, y + bottom), fill=0)
                x += 8
            for left in range(x, r, 9):
                draw.rectangle((left, y, min(r - 1, left + 6), b - 1), fill=0)
    return page, rows
