"""Invented word boxes for a single mixed-direction contact line."""

from heocr.ocr.tesseract import OcrLine, OcrWord


def fields(left, mark, right, *, width=None, gap=4, dy=0):
    if width is None:
        width = 2 if mark == "|" else 12
    x = 125 + gap
    y = 12 + dy
    words = [
        OcrWord(left, [10, 12, 125, 28], 96),
        OcrWord(mark, [x, y, x + width, y + 16], 92),
        OcrWord(right, [x + width + gap, 12, 290, 28], 90),
        OcrWord("דואר", [305, 12, 350, 28], 99),
    ]
    # Return the OCR records in descending x. Geometry must decide the order.
    words.reverse()
    return OcrLine(" ".join(w.text for w in words), [10, 12, 350, 28], [w.confidence for w in words], words=words)


def web_line(*, stop=True, dot=True, raised=False):
    """A separate RTL full stop and a small internal dot between Latin runs."""
    from PIL import Image, ImageDraw

    page = Image.new("L", (240, 80), 255)
    draw = ImageDraw.Draw(page)
    if stop:
        draw.rectangle((10, 38, 12, 40), fill=0)
    draw.rectangle((24, 24, 68, 40), fill=0)
    if dot:
        top = 24 if raised else 38
        draw.rectangle((72, top, 74, top + 2), fill=0)
    draw.rectangle((79, 17, 195, 40), fill=0)
    words = [OcrWord("www", [10, 24, 69, 41], 75), OcrWord("example.org\u200f", [81, 17, 196, 41], 74)]
    return page, OcrLine(" ".join(w.text for w in words), [10, 17, 196, 41], [75, 74], words=words)


def divided_line(mail, web, *, arm=False):
    """Three fields, with the first physical separator optionally shaped like a letter."""
    from PIL import Image, ImageDraw

    page = Image.new("L", (460, 60), 255)
    draw = ImageDraw.Draw(page)
    words = []
    for text, x, right in (("משרד", 10, 62), ("|", 72, 74), (mail, 81, 245), ("|", 257, 259), (web, 268, 435)):
        box = [x, 14, right, 34]
        words.append(OcrWord(text, box, 94))
        draw.rectangle((x, 14, right - 1, 33), fill=0)
    if arm:
        draw.rectangle((73, 14, 80, 16), fill=0)
    return page, OcrLine(" ".join(w.text for w in words), [10, 14, 435, 34], [94] * 5, words=words)


def mailbox():
    """An invented return address, with the line reader lowering two capitals."""
    printed = "לתיבת Lab-8@ORCHARD.EXAMPLE בלבד"
    words = [OcrWord(token, box, 94) for token, box in zip(
        printed.split(), ([298, 10, 345, 26], [110, 10, 280, 26], [46, 10, 92, 26]), strict=True
    )]
    return OcrLine(printed, [46, 10, 345, 26], [94] * 3, words=words), printed.replace("ORCHARD", "OrCHArD")
