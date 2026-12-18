"""A fictional library stamp with a frame and a separate line of print."""

from PIL import Image, ImageDraw

from heocr.ocr.overprint import Patch
from heocr.ocr.tesseract import OcrLine, OcrWord


def library_stamp():
    page = Image.new("L", (720, 960), 255)
    pen = ImageDraw.Draw(page)
    patch = Patch((420, 60, 580, 220), "pale")
    pen.rectangle((430, 70, 569, 208), fill=180, outline=20, width=5)
    pen.ellipse((465, 102, 535, 170), outline=120, width=6)
    pen.line((500, 105, 500, 168), fill=125, width=4)
    pen.rectangle((200, 420, 440, 451), fill=20)
    cleaned = page.copy()
    clean = ImageDraw.Draw(cleaned)
    clean.rectangle(patch.bbox, fill=255)
    rows = []
    for i, text in enumerate(("ו", "ו", "ו", "1")):
        y = 90 + 25 * i
        box = [430, y, 436, y + 20]
        clean.rectangle((430, y, 434, y + 19), fill=25)
        score = 40 if i < 3 else 76
        rows.append(OcrLine(text, box, [score], ("1", "1"), [OcrWord(text, box, score)]))
    body = OcrLine("ספרייה פתוחה", [200, 420, 440, 452], [96, 96], ("2", "1"),
                   [OcrWord("ספרייה", [330, 420, 440, 452], 96), OcrWord("פתוחה", [200, 420, 310, 452], 96)])
    return page, cleaned, patch, rows, body
