"""Invented music club flyer with narrow stems and wider roof strokes."""

from PIL import Image, ImageDraw

from heocr.ocr.tesseract import OcrLine, OcrWord

PRINTED = "מועדון נגינה ברחבי הכפר"
DRAFT = "מועדון נגינה בוחבי הנפר"


def flyer(*, narrow=False, foot=True, touching=False, faint=False, wrap=True, controls=True):
    page = Image.new("L", (900, 1000), 255)
    draw = ImageDraw.Draw(page)

    def row(ink, read, top, height, group):
        right = 760
        words = []
        color = 190 if faint and top == 70 else 30
        for printed, token in zip(ink.split(), read.split(), strict=True):
            edge = right
            for letter in printed:
                width = 5 if letter in "ונ" and controls else 12
                x = right - width
                bottom = top + height - 1
                draw.rectangle((right - 5, top, right - 1, bottom), fill=color)
                if letter != "ו":
                    draw.rectangle((x, top, right - 1, top + 3), fill=color)
                if letter != "ר" and (foot or letter != "כ"):
                    draw.rectangle((x, bottom - 3, right - 1, bottom), fill=color)
                right = x - (0 if touching else 4)
            words.append(OcrWord(token, [x, top, edge, top + height], 96))
            right = x - 20
        return OcrLine(read, [x, top, 760, top + height], [96] * len(words), (group, "1"), words)

    heading = row(DRAFT if narrow else PRINTED, DRAFT, 70, 21, "heading")
    body = ["הערב " + PRINTED + " בחצר"]
    if wrap:
        body = [body[0].rsplit(" ", 2)[0], "הכפר בחצר"]
    return page, [heading, *(row(text, text, 340 + 50 * i, 32, "story") for i, text in enumerate(body))]
