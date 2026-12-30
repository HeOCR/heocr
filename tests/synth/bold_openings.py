"""Invented short openings and prose with the same letter height."""

from io import BytesIO

from PIL import Image, ImageDraw

from heocr.ocr.tesseract import OcrLine, OcrWord

TITLE = "מסלולי הליכה ביער"
BODY = ["בשעות הבוקר מגיעים המטיילים בשביל אל היער",
        "משם יורדים אל הגבעה הקטנה שבקצה החורשה",
        "ליד הערוץ אפשר לראות עצי ערבה רבים"]


def scan(title=TITLE, *, bold=True, underline=True, separate=False, blank=False, partial=False, indent=0):
    image = Image.new("L", (880, 950), 255)
    draw = ImageDraw.Draw(image)
    rows = []
    for i, text in enumerate([title, *BODY]):
        y = 180 + 42 * i
        edge = 790 - (indent if i else 0)
        right = edge
        words = []
        for token in text.split():
            left = right - 16 * len(token)
            words.append(OcrWord(token, [left, y, right, y + 24], 95))
            # Repeated open letter shapes. Only the stroke thickness changes.
            for x in range(left, right, 16):
                pen = 6 if not i and bold and (not partial or len(words) == 2) else 3
                draw.rectangle((x, y, x + 12, y + pen - 1), fill=0)
                draw.rectangle((x + 13 - pen, y, x + 12, y + 23), fill=0)
            right = left - 15
        if i == 0:
            if underline:
                x, _, stop, _ = words[1].bbox if partial else [left, y, edge, y + 24]
                draw.rectangle((x, y + 27, stop, y + 29), fill=0)
            if blank:
                draw.line((70, y + 24, left - 30, y + 24), fill=0, width=2)
        rows.append(OcrLine(text, [left, y, edge, y + 24], [w.confidence for w in words],
                            paragraph=("1" if not i or not separate else "2", "1"), words=words))
    buf = BytesIO()
    image.save(buf, "PNG", dpi=(300, 300))
    return buf.getvalue(), rows
