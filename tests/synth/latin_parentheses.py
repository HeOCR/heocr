"""Invented Hebrew captions with Latin insertions and drawn punctuation."""

from PIL import Image, ImageDraw

from heocr.ocr.tesseract import OcrLine, OcrWord


def _curve(draw, x, y, glyph):
    a, b = (x + 9, x + 1) if glyph == "(" else (x + 1, x + 9)
    draw.line([(a, y + 1), (b, y + 12), (b, y + 27), (a, y + 38)], fill=0, width=3)


def _letters(draw, x, y, count):
    for i in range(count):
        left = x + 13 * i
        draw.rectangle((left, y + 4, left + 9, y + 29), fill=0)


def _line(words):
    tokens = [OcrWord(text, list(box), 96) for text, box in words]
    boxes = [w.bbox for w in tokens]
    bounds = [min(b[0] for b in boxes), min(b[1] for b in boxes),
              max(b[2] for b in boxes), max(b[3] for b in boxes)]
    return OcrLine(" ".join(w.text for w in tokens), bounds, [w.confidence for w in tokens], words=tokens)


def ending(*, dot=(80, 68, 84, 72), opening="(", closing=")"):
    page = Image.new("L", (420, 540), 255)
    draw = ImageDraw.Draw(page)
    if dot:
        draw.rectangle(dot, fill=0)
    _curve(draw, 90, 42, opening)
    _letters(draw, 108, 42, 5)
    _curve(draw, 177, 42, closing)
    _letters(draw, 211, 42, 5)
    return page, [_line([("התחנה", [211, 42, 276, 82]), ("(Cedar)\u200f", [80, 42, 188, 82])])]


def wrapped(*, upper=")", lower="(", distance=16):
    page = Image.new("L", (420, 540), 255)
    draw = ImageDraw.Draw(page)
    _letters(draw, 60, 40, 4)
    _curve(draw, 126, 40, upper)
    _letters(draw, 155, 40, 6)
    y = 80 + distance
    _letters(draw, 106, y, 4)
    _curve(draw, 174, y, lower)
    _letters(draw, 192, y, 4)
    return page, [
        _line([("המסלול", [155, 40, 233, 80]), ("(", [126, 40, 137, 80]), ("Blue", [60, 40, 112, 80])]),
        _line([("(Lake\u200f", [174, y, 244, y + 40]), ("נסגר", [106, y, 158, y + 40])]),
    ]


def mixed_tail(*, dash=True, bracket="(", dot=True):
    page = Image.new("L", (420, 140), 255)
    draw = ImageDraw.Draw(page)
    if dot:
        draw.rectangle((80, 68, 84, 72), fill=0)
    _curve(draw, 90, 42, bracket)
    _letters(draw, 108, 42, 5)
    if dash:
        draw.rectangle((185, 59, 204, 62), fill=0)
    _letters(draw, 216, 42, 4)
    _letters(draw, 287, 42, 5)
    _curve(draw, 357, 42, ")")
    return page, _line([("(המסלול", [287, 42, 368, 82]), ("הקצר", [216, 42, 268, 82]),
                        ("–", [185, 59, 205, 63]), (".(Cedar\u200f", [80, 42, 170, 82])])
