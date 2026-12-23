"""A ruled table of one row on a scan, as a table that goes on at the top of the next page leaves it.

A ruling in an image is at least ``MIN_RULE_PT`` long, so letters' strokes are not rulings. A one-row grid's upright
lines are shorter than that, so it had no closed grid and its cells came out as loose lines. An upright line now also
counts where it runs from one long horizontal ruling to the next, and only for a grid no taller than that, which no
longer grid already holds.

The page images are invented: each cell is a grey patch the fake engine reads by its level ($FAKE_CELLS)."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import heocr
from tests.synth.ink import word
from tests.synth.pdf import PdfPage, TextLine, make_pdf
from tests.test_ocr_tables import FAKE, px

XS = [40, 220, 320, 555]  # comment | answer | question, points from the left
ROW = 26
# Right to left: question, answer, comment, as grey levels the fake engine reads; None is an empty cell.
FIRST = [[40, 50, None], [60, 70, 80], [90, 50, None]]
CONTINUED = [[100, 110, 120]]
TEXTS = {40: "קיים לוח תורנויות", 50: "כן", 60: "נמצאה רשימה חתומה", 70: "לא", 80: "חסרה חתימה",
         90: "מספר החדרים", 100: "הדלתות נעולות בלילה", 110: "לא נבדק השנה", 120: "תקין", 130: "סיכום ביקור לדוגמה",
         140: "המשך הדוח", 150: "בעמוד הבא"}


def page_image(rows=(), *, top: float = 60, row: float = ROW, ruling: int = 0, lines=(), boxes=()):
    """A page with a ruled table of ``rows`` from ``top``, grey patches standing for lines of text (x0, y0, x1, level),
    and frames drawn with no text in them (x0, y0, x1, y1)."""
    from PIL import Image, ImageDraw

    image = Image.new("L", (px(595), px(842)), 255)
    draw = ImageDraw.Draw(image)
    if rows:
        bottom = top + row * len(rows)
        for j in range(len(rows) + 1):
            draw.line([px(XS[0]), px(top + j * row), px(XS[-1]), px(top + j * row)], fill=ruling, width=2)
        for x in XS:
            draw.line([px(x), px(top), px(x), px(bottom)], fill=ruling, width=2)
        for r, cells_grey in enumerate(rows):
            for c, grey in enumerate(cells_grey):  # c = 0 is the rightmost column
                if grey is not None:
                    right, y = XS[3 - c], top + r * row + row / 2
                    word(draw, [px(right - 60), px(y - 5), px(right - 12), px(y + 5)], grey, px(72) / 72)
    for x0, y0, x1, grey in lines:
        draw.rectangle([px(x0), px(y0), px(x1), px(y0 + 10)], fill=grey)
    for box in boxes:
        draw.rectangle([px(v) for v in box], outline=0, width=2)
    return image


def scans(*images) -> bytes:
    return make_pdf([PdfPage(rasters=[(0, 0, 595, 842, image)]) for image in images])


def cells(table):
    return [[c.text for c in row] for row in table.cells]


class SingleRowScanTablesTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tessdata = Path(tmp.name) / "tessdata"
        tessdata.mkdir()
        (tessdata / "heb.traineddata").write_bytes(b"fake heb model")
        table_cells = Path(tmp.name) / "cells.json"
        table_cells.write_text(json.dumps({str(k): v for k, v in TEXTS.items()}), encoding="utf-8")
        patcher = mock.patch.dict(os.environ, {"FAKE_TESSDATA": str(tessdata), "FAKE_CELLS": str(table_cells)})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("TESSDATA_PREFIX", None)

    def test_a_table_continued_by_one_row_at_the_top_of_the_next_page_is_a_table_there(self) -> None:
        first = page_image(FIRST, top=700)
        second = page_image(CONTINUED, top=60)
        doc = heocr.extract(scans(first, second), tesseract=FAKE)
        tables = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual([t.page for t in tables], [0, 1])
        (continued,) = [t for t in tables if t.page == 1]
        self.assertEqual(cells(continued), [["הדלתות נעולות בלילה", "לא נבדק השנה", "תקין"]])
        self.assertIn("table_short_grid", continued.flags)
        self.assertEqual(cells(tables[0])[1], ["נמצאה רשימה חתומה", "לא", "חסרה חתימה"])
        self.assertNotIn("table_short_grid", tables[0].flags)  # a grid as tall as a ruling is found as before
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_light_ruled_single_row_is_a_table_too(self) -> None:
        doc = heocr.extract(scans(page_image(CONTINUED, top=60, ruling=200)), tesseract=FAKE)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual(cells(table), [["הדלתות נעולות בלילה", "לא נבדק השנה", "תקין"]])

    def test_a_row_of_column_names_and_one_row_is_one_table(self) -> None:
        # Two rows of 18 pt: the whole grid is shorter than a ruling's least length.
        doc = heocr.extract(scans(page_image([[130, 140, 150], CONTINUED[0]], top=80, row=18)), tesseract=FAKE)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual(len(table.cells), 2)
        self.assertEqual(cells(table)[1], ["הדלתות נעולות בלילה", "לא נבדק השנה", "תקין"])

    def test_two_short_lines_side_by_side_at_the_top_of_a_page_stay_text(self) -> None:
        image = page_image(lines=[(400, 60, 540, 130), (120, 60, 300, 140), (400, 80, 540, 150), (120, 80, 300, 40)])
        doc = heocr.extract(scans(image), tesseract=FAKE)
        self.assertEqual([b for b in doc.blocks if b.kind == "table"], [])
        self.assertNotIn("ocr_tables", doc.pages[0].flags)

    def test_a_line_between_two_long_rules_and_a_framed_box_stay_text(self) -> None:
        from PIL import ImageDraw

        # Two long rules with no upright line between them (a running head's band), and a box of one cell.
        image = page_image(lines=[(300, 68, 540, 130)], boxes=[(60, 200, 540, 226)])
        draw = ImageDraw.Draw(image)
        for y in (60, 86):
            draw.line([px(40), px(y), px(555), px(y)], fill=0, width=2)
        doc = heocr.extract(scans(image), tesseract=FAKE)
        self.assertEqual([b for b in doc.blocks if b.kind == "table"], [])


class SingleRowTextLayerTablesTest(unittest.TestCase):
    """A PDF with a text layer draws its rulings as paths: a one-row grid there was found already, and still is."""

    def test_a_vector_ruled_single_row_at_the_top_of_page_two_is_a_table(self) -> None:
        from tests.test_table_continuations import form_part

        # Left to right: comment, answer, question.
        doc = heocr.extract(make_pdf([form_part(300, [("", "כן", "קיים לוח"), ("חסרה", "לא", "נמצאה רשימה")]),
                                      form_part(800, [("תקין", "לא נבדק", "הדלתות נעולות")])]), ocr=False)
        (continued,) = [b for b in doc.blocks if b.kind == "table" and b.page == 1]
        self.assertEqual(cells(continued), [["הדלתות נעולות", "לא נבדק", "תקין"]])

    def test_an_ocr_layer_over_a_single_row_scan_fills_its_cells(self) -> None:
        image = page_image(CONTINUED, top=60)
        lines = [TextLine(TEXTS[grey], XS[3 - c] - 12, 842 - (60 + 17), size=10)
                 for c, grey in enumerate(CONTINUED[0])]
        doc = heocr.extract(make_pdf([PdfPage(lines=lines, invisible=True, rasters=[(0, 0, 595, 842, image)])]), ocr=False)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual(cells(table), [["הדלתות נעולות בלילה", "לא נבדק השנה", "תקין"]])


if __name__ == "__main__":
    unittest.main()
