"""A fictional garden club letter with two compact opening columns."""

from io import BytesIO

from PIL import Image, ImageDraw

from heocr.ocr.tesseract import OcrLine, OcrWord


def row(text, right, y, group="opening"):
    words = []
    for token in text.split():
        left = right - 9 * len(token)
        words.append(OcrWord(token, [left, y, right, y + 20], 94))
        right = left - 10
    return OcrLine(text, [left, y, words[0].bbox[2], y + 20], [94] * len(words), (group, "1"), words)


def rows():
    return [
        row("מועדון הגינון", 650, 40, "title"),
        row("ט״ו בשבט תשפ״ה", 220, 95),
        row("13 בפברואר 2025", 230, 130),
        row("לכבוד", 1090, 160),
        row("ועדת הגינה", 1090, 195),
        row("הזמנה לנטיעת עצים", 680, 330, "subject"),
    ]


def scan(lines):
    page = Image.new("L", (1200, 1500), 255)
    draw = ImageDraw.Draw(page)
    for line in lines:
        for word in line.words:
            x, y, right, bottom = word.bbox
            for col in range(x, right, 9):
                draw.rectangle((col, y, col + 5, bottom - 1), fill=25)
    buf = BytesIO()
    page.save(buf, "PNG", dpi=(200, 200))
    return buf.getvalue()
