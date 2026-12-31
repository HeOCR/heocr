"""Invented one-line cells whose final number differs from a refused reading."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from heocr import models
from heocr.contract import Document
from heocr.ocr import crnn
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
from heocr.pdf.reader import _ocr_tables


class IsolatedRefusal(unittest.TestCase):
    def cell(self, original, alternative, *, replace=None, score=.91, specialist=True, already=False):
        image = Image.new("L", (140, 60), 255)
        box = [0, 0, *image.size]
        cell = dict(box=box, col=0, placeholder=False, colspan=1, rowspan=1)
        grid = SimpleNamespace(bbox=box, flags=[], rows=[[cell]])
        engine = Mock(lang="heb", route=None, version="fixture")
        lines = []
        for i, text in enumerate(original.splitlines()):
            rect = [10, 5 + i * 23, 106, 26 + i * 23]
            lines.append(OcrLine(text, rect, [94.0], words=[OcrWord(text, rect, 94.0)]))
        engine.recognize.return_value = OcrResult(lines)
        doc = Document("0" * 64, 1, "pdf", "fixture")
        doc._crnn = Mock(sha256=models.TABLE_LINE_READER.sha256 if specialist else "custom")

        def decline(crops, *, refused=None):
            if refused is not None:
                refused[0] = crnn.LineReading(alternative, confidence=score)
            return [None] * len(crops)

        doc._crnn.read_many.side_effect = decline
        def number_check(numbers, crop, dpi, psm, first, flags, checks):
            if already:
                flags.append("number_disagreement")
            return replace, None, None

        numbers = Mock(lang="eng") if replace else None
        with (patch("heocr.pdf.reader._cells_ahead"),
              patch("heocr.pdf.reader._cell_to_read", return_value=(image, False, [])),
              patch("heocr.pdf.reader._half_number_reading", return_value=None),
              patch("heocr.pdf.reader._second_number_reading", side_effect=number_check)):
            (table,), _ = _ocr_tables(doc, 0, engine, image, 1, [grid], numbers=numbers)
        doc._crnn.read_many.assert_called_once()
        self.assertEqual(table.cells[0][0].text, replace or original)
        return table, doc

    def test_refused_digits_describe_the_final_number(self):
        table, doc = self.cell("37", "37", replace="87")
        self.assertIn("table_cell_figures_differ", table.cells[0][0].flags)
        entry, = table.checks["number_readings"]
        self.assertEqual((entry["first"], entry["second"], entry["used"]), ("87", "37", False))
        self.assertEqual((entry["row"], entry["column"]), (0, 0))
        self.assertIsNone(entry["first_confidence"])
        note, = doc.unread
        self.assertEqual(note.bbox, table.cells[0][0].bbox)
        self.assertEqual(note.detail, "check the digits against the scan")

    def test_existing_warning_is_enough(self):
        table, doc = self.cell("47", "17", replace="87", already=True)
        flags = table.cells[0][0].flags
        self.assertIn("number_disagreement", flags)
        self.assertNotIn("table_cell_figures_differ", flags)
        self.assertFalse(any(n.reason == "table_cell_figures_differ" for n in doc.unread))

    def test_short_references_and_spaced_digits(self):
        for first, second in [("3.6.8", "3.6.3"), ("17.", "7."), ("6 8", "8"), ("4/7", "4/1"), ("7,8", "2,8")]:
            with self.subTest(first=first):
                table, _ = self.cell(first, second, score=.80)
                self.assertIn("table_cell_figures_differ", table.cells[0][0].flags)

    def test_leave_other_cells_alone(self):
        for first, second, opts in [("33", "38", {"replace": "38"}), ("76", "7.6", {}),
                                    ("46", "16", {"score": .79}), ("92", "12", {"specialist": False}),
                                    ("56\n8", "56", {}), ("name 7", "9", {}), ("6–9", "89", {})]:
            with self.subTest(first=first):
                table, _ = self.cell(first, second, **opts)
                self.assertNotIn("table_cell_figures_differ", table.cells[0][0].flags)

    def test_original_crop_order_and_gate_are_preserved(self):
        reader = object.__new__(crnn.CrnnReader)
        reader.pointing_prior = None
        read = crnn.LineReading("51", confidence=.98)
        low = crnn.LineReading("13", confidence=.88)
        with patch.object(reader, "_run_many", return_value=[([1, 0], ["a", "b"], None)]) as run, \
                patch.object(reader, "_read", side_effect=[None, read, low]):
            refused = {}
            self.assertEqual(reader.read_many([1, 2], refused=refused), [read, None])
            self.assertEqual(refused, {1: low})
            run.assert_called_once()
