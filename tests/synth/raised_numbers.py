"""Small top-aligned digits and surrounding Hebrew prose, drawn without fonts."""

from PIL import Image, ImageDraw

from heocr.ocr.tesseract import OcrLine, OcrWord
from heocr.pdf.lines import Atom


def atoms(text, raised, *, height=15, lift=10):
    out = []
    x = 10
    for i, ch in enumerate(text):
        small = i in raised
        h = height if small else 25
        bottom = 40 - (lift if small else 0)
        out.append(Atom(ch, x, bottom - h, x + h / 2, bottom, h, i, run=(1 if small else 2, 1)))
        x += h / 2
    out.append(Atom("ב", x + 15, 15, x + 27, 40, 25, len(out), run=(3, 1)))
    return out


def scan(text="915%", raised=(0,), *, small_height=15, prefix=""):
    image = Image.new("L", (720, 900), 255)
    draw = ImageDraw.Draw(image)
    rows = []
    for j, sentence in enumerate(("לפי הדוח השנתי", "השיעור היה " + prefix + text, "בתקופה הנוכחית")):
        words = []
        top = 120 + 55 * j
        right = 640
        for token in sentence.split():
            left = right - 18 * len(token)
            for i, ch in enumerate(token):
                x = left + 18 * i
                h = small_height if token == text and i in raised else 25
                if ch == "-":
                    draw.rectangle((x, top + 11, x + 11, top + 14), fill=0)
                elif ch in ".,":
                    draw.rectangle((x, top + 21, x + 3, top + 24), fill=0)
                else:
                    draw.rectangle((x, top, x + 11, top + h - 1), fill=0)
            words.append(OcrWord(token, [left, top, right, top + 25], 95))
            right = left - 16
        rows.append(OcrLine(sentence, [left, top, 640, top + 25], [95] * len(words), words=words))
    return image, rows
