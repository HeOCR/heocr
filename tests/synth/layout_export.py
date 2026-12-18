"""A two-column page, a blank verso and a small table. No OCR models required."""

from hashlib import sha256
from io import BytesIO

from PIL import Image, ImageDraw

from heocr.contract import Block, Cell, Document, Line, Page


def columns():
    pages = [Page(i, 300, 200, "T5", "ocr", {"pixels": [600, 400]}) for i in range(3)]
    blocks = [
        Block(
            "text",
            page=0,
            lines=[
                Line('שָׁלוֹם <עולם> & "שלום"', [165, 30, 295, 47]),
                Line("מספר ABC 123 כאן", [165, 60, 295, 80]),
            ],
        ),
        Block("text", page=0, lines=[Line("טור שני", [5, 10, 120, 24])]),
        Block(
            "table",
            page=2,
            cells=[
                [
                    Cell("שורה\nנוספת", bbox=[180, 10, 280, 90]),
                    Cell("A B", bbox=[5, 10, 100, 90], direction="ltr"),
                ]
            ],
        ),
    ]
    return Document("0" * 64, 0, "tiff", "synthetic", page_count=3, pages=pages, blocks=blocks)


def raster():
    image = Image.new("L", (160, 80), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((11, 9, 32, 47), fill=0)
    draw.rectangle((66, 10, 140, 45), fill=0)
    buf = BytesIO()
    image.save(buf, "PNG")
    data = buf.getvalue()
    page = Page(0, 80, 40, "T5", "ocr", {"pixels": list(image.size)})
    block = Block("text", page=0, lines=[Line("ראשון שני", [0, 2, 80, 30])])
    return Document(sha256(data).hexdigest(), len(data), "png", "synthetic", 1, [page], [block]), data
