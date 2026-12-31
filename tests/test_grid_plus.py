"""An invented scan of a whole amount with a disputed sign."""

import unittest

from PIL import Image, ImageDraw

from heocr.contract import Block, Cell, Document
from heocr.ocr.grid_plus import review


def amount(mark="+"):
    image = Image.new("L", (180, 44), 255)
    draw = ImageDraw.Draw(image)
    for x in (14, 163):
        draw.line((x, 0, x, 43), fill=100, width=2)
    draw.line((24, 22, 44, 22), fill=0, width=3)
    if mark != "-":
        draw.line((34, 12, 34, 32), fill=0, width=3)
    if mark == "±":
        draw.line((24, 36, 44, 36), fill=0, width=3)
    if mark == "4":
        draw.line((24, 12, 24, 22), fill=0, width=3)
    for x in (61, 88, 108, 128):
        draw.rectangle((x, 10, x + 12, 34), outline=0, width=3)
    draw.rectangle((79, 31, 82, 37), fill=0)
    return image


class GridPlusTest(unittest.TestCase):
    def test_only_an_isolated_cross_in_a_ruled_numeric_cell(self):
        for case in ("plain", "unicode", "-", "±", "4", "clipped", "no rule", "missing digit",
                     "extra sign", "decimal", "no separator", "ambiguous", "layer", "repairs off", "prose", "unsigned"):
            with self.subTest(case=case):
                image = amount(case)
                if case == "clipped":
                    image = image.crop((29, 0, image.width, image.height))
                if case == "no rule":
                    image.paste(255, (160, 0, image.width, image.height))
                if case == "extra sign":
                    image.paste(0, (145, 21, 157, 24))
                doc = Document("", 0, "png", "")
                doc.options["repairs"] = case != "repairs off"
                text = {"no separator": "5601 -", "unicode": "5,601−", "decimal": "5.601 -", "missing digit": "45,601 -",
                        "unsigned": "5,601"}.get(case, "5,601 -")
                flags = ["crnn_cell_read"]
                if case == "ambiguous":
                    flags.append("number_readers_differ")
                cell = Cell(text, flags=flags.copy(), bbox=[0, 0, *image.size])
                table = Block("table", source="text_layer" if case == "layer" else "ocr",
                              flags=[] if case == "prose" else ["ocr_numeric_grid"], cells=[[cell]])
                for _ in range(2):
                    review(doc, [table], image, 1)
                changed = case in ("plain", "unicode")
                self.assertEqual(cell.text, text[:-1] + "+" if changed else text)
                self.assertEqual(cell.flags, flags + ["table_cell_sign_checked"] * changed)
                self.assertEqual(table.repairs, [{"rule": "ocr_grid_plus", "from": text[-1],
                                                  "to": "+", "count": 1}] if changed else [])
