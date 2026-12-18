"""Synthetic ruled-cell crops with two narrow strokes on the bottom line."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from heocr.contract import Document
from heocr.ocr.cell_nun import clipped_nun
from heocr.ocr.crnn import LineReading
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
from heocr.pdf.reader import _ocr_tables


class CellNunTest(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("L", (140, 68), 255)
        self.draw = ImageDraw.Draw(self.image)
        for x, width, bottom in ((5, 4, 67), (14, 4, 61), (23, 15, 61), (44, 14, 61)):
            self.draw.rectangle((x, 36, x + width - 1, bottom), fill=0)
        words = [OcrWord("ליד", [84, 36, 130, 62], 95), OcrWord("חלוו", [5, 36, 58, 68], 82)]
        self.line = OcrLine("ליד חלוו", [5, 36, 130, 68], words=words)
        self.text = "שולחן\nליד חלוו"

    def test_cell_and_table_record_the_correction_only_with_repairs(self):
        box = [0, 0, *self.image.size]
        cell = dict(box=box, col=0, placeholder=False, colspan=1, rowspan=1)
        grid = SimpleNamespace(bbox=box, flags=[], rows=[[cell]])
        engine = Mock(lang="heb", route=None, version="fixture")
        engine.recognize.return_value = OcrResult([OcrLine("שולחן", [5, 2, 90, 25]), self.line])
        doc = Document("0" * 64, 1, "pdf", "fixture")
        doc._crnn = Mock()
        doc._rtl = True
        readings = [LineReading("שולחן", confidence=0.98), LineReading(self.line.text)]
        with (patch("heocr.pdf.reader._cells_ahead"),
              patch("heocr.pdf.reader._cell_to_read", return_value=(self.image, False, [])),
              patch("heocr.ocr.crnn.reread_lines", return_value=readings)):
            for enabled in (True, False):
                doc.options["repairs"] = enabled
                (table,), _ = _ocr_tables(doc, 0, engine, self.image, 1, [grid])
                out = table.cells[0][0]
                self.assertEqual(out.text, "שולחן\nליד חלון" if enabled else self.text)
                self.assertEqual("ocr_cell_final_nun" in out.flags, enabled)
                audit = {"rule": "ocr_cell_final_nun", "from": "ו", "to": "ן", "count": 1}
                self.assertEqual(table.repairs, [audit] if enabled else [])

    def unchanged(self):
        self.assertEqual(clipped_nun(self.image, [self.line], self.text), self.text)

    def test_equal_stems_and_detached_ink(self):
        self.draw.rectangle((5, 62, 8, 67), fill=255)
        self.unchanged()
        self.draw.rectangle((5, 65, 8, 67), fill=0)
        self.unchanged()

    def test_shifted_baseline_or_touching_letters(self):
        self.draw.rectangle((44, 62, 57, 66), fill=0)
        self.unchanged()
        self.draw.rectangle((44, 62, 57, 66), fill=255)
        self.draw.line((5, 37, 17, 37), fill=0)
        self.unchanged()

    def test_only_aligned_words_at_the_cut(self):
        self.assertEqual(clipped_nun(self.image, [self.line], self.text + "ו"), self.text + "ו")
        self.line.words[-1].bbox[3] = 67
        self.unchanged()
        self.line.words[-1].bbox[3] = 68
        self.line.words.reverse()
        self.unchanged()

    def test_literal_double_vav_with_a_shared_baseline(self):
        word = self.line.words[-1]
        word.text = "קיוו"
        self.line.text = "ליד קיוו"
        self.text = "שולחן\nליד קיוו"
        self.draw.rectangle((5, 62, 8, 67), fill=255)
        self.draw.rectangle((44, 62, 48, 67), fill=0)
        self.unchanged()

    def test_requires_a_vav_witness_and_an_unmixed_row(self):
        for row in ("ליד חליו", "ליד חלוו,", "A3 חלוו", "ליד חלוּו"):
            with self.subTest(row=row):
                self.line.text = row
                self.text = "מדף\n" + row
                self.line.words[0].text, self.line.words[1].text = row.split()
                self.unchanged()

    def test_single_line_and_inserted_words_are_untouched(self):
        row = self.line.text
        self.assertEqual(clipped_nun(self.image, [self.line], row), row)
        self.line.words[0].inserted = True
        self.unchanged()
