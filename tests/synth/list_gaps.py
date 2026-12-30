"""Invented inventory list. Scripted readers supply the text of the black shapes."""

from PIL import Image, ImageDraw

from heocr.contract import Block, Line
from heocr.ocr.tesseract import OcrLine, OcrWord


def inventory(*, markers=("(7)", "₪", "(9)"), detached=False, ink=True, drift=0):
    image = Image.new("L", (400, 200), 255)
    lines, sources = [], {}

    def add(words):
        text = " ".join(w.text for w in words)
        box = [words[-1].bbox[0], words[0].bbox[1], words[0].bbox[2], words[0].bbox[3]]
        line = Line(text, box, number_boxes=[])
        lines.append(line)
        sources[id(line)] = OcrLine(text, box, words=words)

    for i, (number, item) in enumerate(zip(markers, ("לוחות", "סלים", "חבלים"), strict=True)):
        y = 20 + i * 60
        x = 300 + (drift if i == 1 else 0)
        mark = OcrWord(number, [x, y, x + 28, y + 20], 95)
        if ink or i != 1:
            ImageDraw.Draw(image).rectangle(mark.bbox, fill=0)
        words = [OcrWord(item, [180, y, 260, y + 20], 98)]
        if number and detached:
            add([mark])
        elif number:
            words.insert(0, mark)
        add(words)
    block = Block("text", "\n".join(line.text for line in lines), lines=lines, ocr={"engine": "crnn"})
    return block, sources, image
