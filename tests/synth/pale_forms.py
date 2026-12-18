"""Invented ruled forms. All dimensions are in points at 72 dpi."""

from PIL import Image, ImageDraw

from heocr.contract import Block, Cell, Document, Page

XS = (60, 220, 380, 540)


def draw_grid(image, ys, *, xs=XS, open_top=False, open_bottom=False, border=231, filled=False):
    pen = ImageDraw.Draw(image)
    for i, x in enumerate(xs):
        pen.line((x, ys[0], x, ys[-1]), fill=border if i in (0, len(xs) - 1) else 245)
    for i, y in enumerate(ys):
        if (open_top and i == 0) or (open_bottom and i == len(ys) - 1):
            continue
        pen.line((xs[0], y, xs[-1], y), fill=border if i in (0, len(ys) - 1) else 245)
    if filled:
        for y in ys[:-1]:
            for x in xs[:-1]:
                pen.rectangle((x + 12, y + 10, x + 33, y + 15), fill=20)
    return image


def sheet():
    return Image.new("L", (600, 800), 255)


def part(page, ys, values, flags=()):
    rows = [[Cell(text, bbox=[XS[col], top, XS[col + 1], bottom])
             for text, col in zip(row, (2, 1, 0), strict=True)]
            for top, bottom, row in zip(ys[:-1], ys[1:], values, strict=True)]
    return Block("table", page=page, cells=rows, bbox=[XS[0], ys[0], XS[-1], ys[-1]],
                 direction="rtl", source="ocr", flags=["ruled_table", *flags])


def split_form():
    doc = Document("0" * 64, 2, "pdf", "fixture")
    doc.options["join_tables"] = True
    doc.pages = [Page(i, 600, 800, "T5", "ocr") for i in range(2)]
    doc.blocks = [
        part(0, (570, 625, 680, 730), [
            ("האם המדף יציב", "כן", "הוחלף בורג"),
            ("כמה ארגזים נותרו", "0", ""),
            ("", "המדפים נצבעו", ""),
        ], ["table_open_bottom"]),
        part(1, (90, 220, 260, 300), [
            ("אילו שינויים נעשו", "ונוספו גלגלים", "מחסן צפוני"),
            ("האם הדלת פתוחה", "לא", "מפתח במגירה"),
            ("מספר המדפים", "6", ""),
        ], ["table_open_top_matched"]),
    ]
    return doc
