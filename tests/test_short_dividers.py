"""A short band below a ruled body with a genuinely merged heading."""

import unittest
from unittest.mock import Mock, patch

from PIL import ImageDraw

from heocr.contract import Document
from heocr.ocr.tesseract import OcrLine, OcrResult
from heocr.pdf.ocrtables import tables_in
from heocr.pdf.reader import _ocr_tables
from tests.synth.short_dividers import faint_tracks, sheet


def recognize(image, scale):
    grid, = tables_in(image, scale)
    doc = Document("0" * 64, 1, "pdf", "fixture")
    engine = Mock(lang="heb", route=None, version="fixture")
    engine.recognize.return_value = OcrResult([OcrLine("word", [1, 1, 15, 12])])
    with patch("heocr.pdf.reader._cells_ahead") as ahead:
        (block,), _ = _ocr_tables(doc, 0, engine, image, scale, [grid])
        batched, = ahead.call_args.args[4]
    return block, batched, doc.unread


class ShortDividersTest(unittest.TestCase):
    def test_short_body_and_merged_header(self):
        for columns, rows in ((2, 1), (5, 2), (4, 3)):
            with self.subTest(columns=columns, rows=rows):
                block, batch, _ = recognize(*sheet(columns, rows))
                self.assertEqual([len(r) for r in block.cells[4:-1]], [columns] * rows)
                self.assertEqual([len(r) for r in batch.rows[4:-1]], [columns] * rows)
                self.assertEqual([cell.colspan for cell in block.cells[0]], [columns])
                self.assertEqual([cell.colspan for cell in block.cells[-1]], [columns])

    def test_partial_horizontal_keeps_the_printed_span(self):
        block, _, _ = recognize(*sheet(span=True))
        self.assertEqual(sorted(c.rowspan for c in block.cells[4]), [1, 1, 2])
        self.assertEqual(sum("merged_above" in c.flags for c in block.cells[5]), 1)

    def test_broken_divider_is_reported_even_with_nonempty_text(self):
        image, scale = sheet(2, 1, gap=5)
        ImageDraw.Draw(image).rectangle((80, 342, 105, 353), 30)
        block, _, unread = recognize(image, scale)
        cell, = block.cells[4]
        self.assertEqual(cell.text, "word")
        self.assertIn("table_cell_dividers_uncertain", cell.flags)
        self.assertTrue(any(u.reason == "table_cell_dividers_uncertain" and u.bbox == cell.bbox for u in unread))

    def test_faint_rule_and_small_break(self):
        for opts in ({"shade": 210}, {"gap": 1}):
            block, _, _ = recognize(*sheet(**opts))
            self.assertEqual(len(block.cells[4]), 3)

    def test_ordinary_heading_text_is_not_a_divider(self):
        image, scale = sheet(2, 1, shade=255)
        ImageDraw.Draw(image).rectangle((192, 340, 195, 356), 0)
        block, _, unread = recognize(image, scale)
        self.assertEqual(len(block.cells[4]), 1)
        self.assertFalse(any(u.reason == "table_cell_dividers_uncertain" for u in unread))

    def test_one_broken_divider_keeps_the_whole_row_and_marks_it(self):
        image, scale = sheet(4, 1)
        ImageDraw.Draw(image).rectangle((192, 350, 193, 365), 255)
        block, batch, unread = recognize(image, scale)
        self.assertEqual([cell.colspan for cell in block.cells[4]], [4])
        self.assertEqual(len(batch.rows[4]), 1)
        self.assertIn("table_cell_dividers_uncertain", block.cells[4][0].flags)
        self.assertTrue(any(u.reason == "table_cell_dividers_uncertain" for u in unread))

    def test_no_partial_split_when_one_column_boundary_is_missing(self):
        image, scale = sheet(3, 1)
        ImageDraw.Draw(image).rectangle((192, 332, 193, 365), 255)
        block, _, _ = recognize(image, scale)
        self.assertEqual([cell.colspan for cell in block.cells[4]], [3])
        self.assertIn("table_cell_dividers_uncertain", block.cells[4][0].flags)

    def test_faint_body_loses_the_column_tracks_as_well(self):
        image, scale = faint_tracks(205)
        block, _, _ = recognize(image, scale)
        self.assertEqual([len(row) for row in block.cells[4:6]], [3, 3])
        self.assertEqual(sum("merged_above" in c.flags for c in block.cells[5]), 2)

    def test_unresolved_hidden_row_names_the_overlying_boxes(self):
        block, _, unread = recognize(*faint_tracks(255))
        self.assertEqual(len(block.cells[4]), 2)
        for cell in block.cells[4]:
            self.assertIn("table_cell_dividers_uncertain", cell.flags)
            self.assertTrue(any(u.reason == "table_cell_dividers_uncertain" and u.bbox == cell.bbox for u in unread))
