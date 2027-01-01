"""An empty cell on a scanned number sheet can still contain print."""

from io import BytesIO
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

import heocr
from heocr.contract import Block, Cell, Document
from heocr.ocr import empty_amounts
from tests.test_numeric_grid import rows


def amount():
    crop = Image.new("L", (100, 40), 255)
    pen = ImageDraw.Draw(crop)
    pen.rectangle((34, 10, 44, 29), outline=0, width=3)
    pen.line((34, 19, 44, 19), fill=0, width=2)
    pen.line((54, 10, 54, 29), fill=0, width=4)
    return crop


class EmptyAmountsTest(unittest.TestCase):
    def test_unread_is_located_without_inventing_text(self):
        image = Image.new("L", (960, 640), 255)
        result = rows()
        line = result.lines[5]
        word = line.words.pop(4)
        line.text = " ".join(w.text for w in line.words)
        line.confidences = [w.confidence for w in line.words]
        x, y = word.bbox[:2]
        image.paste(amount().resize((76, 30)), (x - 26, y - 10))
        stream = BytesIO()
        image.save(stream, "PNG", dpi=(300, 300))
        engine = Mock(lang="heb", psm=3, version="invented", route=None, failures=0)
        engine.recognize.return_value = result
        with patch("heocr.pdf.numeric_lattice.bundled", return_value=None), \
             patch("heocr.pdf.reader.engine_for", return_value=engine), \
             patch("heocr.pdf.numeric_grid.prepare", return_value=(image, image, 0)):
            doc = heocr.extract(stream.getvalue(), ocr_numeric_grid=True, ocr_scan_tables=False,
                                ocr_try_turns=False, ocr_photo_pieces=False, ocr_line_reader=False,
                                check_numbers=False)
        table, = [b for b in doc.blocks if b.kind == "table"]
        cell = table.cells[5][5]
        self.assertEqual(cell.text, "")
        self.assertIn("ocr_empty_with_ink", cell.flags)
        self.assertEqual(doc.pages[0].signals["ocr_grid_unread_ink"], 1)
        issue, = [u for u in doc.unread if u.reason == "table_cell_ink_unread"]
        self.assertEqual((issue.bbox, issue.detail), (cell.bbox, "something is printed here"))
        self.assertEqual(table.cells[5][4].text, line.words[4].text)

    def test_rule_dots_dash_dirt_and_cut_edges(self):
        for marks in ([], [(1, 0, 2, 39)], [(0, 19, 99, 21)], [(40, 17, 56, 20)],
                      [(x, 24, x + 2, 27) for x in range(2, 97, 8)],
                      [(34, 20, 35, 21), (55, 13, 55, 14)], [(0, 10, 8, 27), (91, 10, 99, 27)]):
            crop = Image.new("L", (100, 40), 255)
            for box in marks:
                ImageDraw.Draw(crop).rectangle(box, fill=0)
            self.assertFalse(empty_amounts.printed(crop), marks)
        self.assertTrue(empty_amounts.printed(amount()))

    def test_skip_filled_spanned_redacted_or_already_marked_positions_and_sparse_columns(self):
        for cell, other in [(Cell("0"), "9"), (Cell("", colspan=2), "9"), (Cell("", rowspan=2), "9"),
                            (Cell("", flags=["redaction_box"]), "9"), (Cell("", flags=["ocr_empty_with_ink"]), "9"),
                            (Cell(""), "item")]:
            cell.bbox = [0, 0, 100, 40]
            grid = [[Cell("1"), cell if i == 2 else Cell(other), Cell("3")] for i in range(5)]
            block = Block("table", source="ocr", cells=grid, page=0, flags=["ocr_numeric_grid"])
            doc = Document("", 0, "pdf", "")
            empty_amounts.check(doc, [block], amount(), 1, [], {})
            self.assertEqual(doc.unread, [])
