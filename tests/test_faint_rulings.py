"""Form tables ruled in light grey (an outside retest of inspection-report forms: question / answer / comment).

Their rulings are about 0.87 grey and half a point wide, lighter than ``INK_LEVEL``: before, a scan of such a form gave
text and no table. The page here follows the retest's synthetic form: three columns, a two-line question, an empty
answer and comments, and a printed 0. Cells are grey patches the fake engine reads by their level."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import heocr
from heocr.pdf.ocrtables import image_rulings, tables_in
from tests.synth.ink import word
from tests.test_ocr_tables import DPI, FAKE, px, scanned_pdf

FAINT = 222  # the form's rulings: 0.87 grey
XS = [40, 220, 320, 555]  # comment | answer | question, points from the left
TOP, ROW = 300, 51
# Right to left: question, answer, comment. None is an empty cell.
ROWS = [[40, 50, None], [60, 70, 80], [90, 100, None], [110, None, None], [120, 130, 140], [30, 50, None]]
TEXTS = {40: "קיים ציוד תקין", 50: "כן", 60: "האם בוצעה בדיקה", 70: "לא", 80: "נדרש מעקב", 90: "מספר פריטים שנבדקו",
         100: "12", 110: "פירוט הבדיקה", 120: "מספר פריטים חסרים", 130: "0", 140: "נבדק במחסן", 30: "האם נדרש ציוד נוסף"}


def form(*, ruling: int = FAINT, paper: int = 255, shade: bool = False, frame: int | None = None):
    """``frame``: a darker grey for the outer lines only, the inner ones staying at ``ruling``."""
    from PIL import Image, ImageDraw

    image = Image.new("L", (px(595), px(842)), paper)
    draw = ImageDraw.Draw(image)
    if shade:  # a photo's light: a third of the page darker than the paper
        draw.rectangle([0, 0, image.width, image.height // 3], fill=paper - 60)
    bottom = TOP + ROW * len(ROWS)
    outer = ruling if frame is None else frame
    for j in range(len(ROWS) + 1):
        grey = outer if j in (0, len(ROWS)) else ruling
        draw.line([px(XS[0]), px(TOP + j * ROW), px(XS[-1]), px(TOP + j * ROW)], fill=grey, width=1)
    for x in XS:
        draw.line([px(x), px(TOP), px(x), px(bottom)], fill=outer if x in (XS[0], XS[-1]) else ruling, width=1)
    for r, row in enumerate(ROWS):
        for c, grey in enumerate(row):  # c = 0 is the rightmost column
            if grey is not None:
                right = XS[3 - c]
                word(draw, [px(right - 42), px(TOP + r * ROW + 14), px(right - 12), px(TOP + r * ROW + 34)], grey, DPI / 72)
    return image


class FaintRulingsTest(unittest.TestCase):
    def test_light_rulings_are_not_ink_at_the_dark_level(self) -> None:
        horizontal, vertical = image_rulings(form(), DPI / 72)
        self.assertEqual((horizontal, vertical), ([], []))

    def test_a_light_ruled_form_is_found_as_a_grid(self) -> None:
        (table,) = tables_in(form(), DPI / 72)
        self.assertEqual([len(row) for row in table.rows], [3] * len(ROWS))

    def test_dark_rulings_are_found_as_before(self) -> None:
        (table,) = tables_in(form(ruling=0), DPI / 72)
        self.assertEqual(len(table.rows), len(ROWS))

    def test_a_grey_paper_scan_is_measured_from_its_own_paper(self) -> None:
        (table,) = tables_in(form(paper=235, ruling=205), DPI / 72)
        self.assertEqual(len(table.rows), len(ROWS))

    def test_a_page_mostly_darker_than_the_faint_level_is_not_searched(self) -> None:
        self.assertEqual(tables_in(form(shade=True), DPI / 72), [])

    def test_rulings_too_close_to_the_paper_are_not_rulings(self) -> None:
        self.assertEqual(tables_in(form(ruling=240), DPI / 72), [])

    def test_a_light_frame_with_near_white_cell_rulings_is_found_whole(self) -> None:
        # UC-W's inspection forms: a frame about 25 levels below the paper, cell rulings only 9-13 below it.
        (table,) = tables_in(form(ruling=245, frame=218), DPI / 72)
        self.assertEqual([len(row) for row in table.rows], [3] * len(ROWS))

    def test_near_white_lines_without_a_frame_are_not_searched(self) -> None:
        self.assertEqual(tables_in(form(ruling=245), DPI / 72), [])


class FaintFormReadTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tessdata = Path(tmp.name) / "tessdata"
        tessdata.mkdir()
        (tessdata / "heb.traineddata").write_bytes(b"fake heb model")
        cells = Path(tmp.name) / "cells.json"
        cells.write_text(json.dumps({str(k): v for k, v in TEXTS.items()}), encoding="utf-8")
        patcher = mock.patch.dict(os.environ, {"FAKE_TESSDATA": str(tessdata), "FAKE_CELLS": str(cells)})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("TESSDATA_PREFIX", None)

    def test_every_row_keeps_its_answer_its_blanks_and_its_zero(self) -> None:
        doc = heocr.extract(scanned_pdf(form()), tesseract=FAKE)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        expected = [[TEXTS[g] if g is not None else "" for g in row] for row in ROWS]
        self.assertEqual([[c.text for c in row] for row in table.cells], expected)
        self.assertEqual(table.cells[4][1].text, "0")  # a printed 0 is a value
        self.assertEqual(table.cells[3][1].text, "")  # the row with no answer is kept, its answer empty
        self.assertEqual(doc.unread, [])
        self.assertEqual(heocr.validate(doc.to_dict()), [])


if __name__ == "__main__":
    unittest.main()
