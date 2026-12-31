"""Competing digits in an unruled cell. All readings here are invented."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from heocr import models
from heocr.ocr import crnn
from heocr.ocr.tesseract import OcrLine, OcrWord
from heocr.pdf.ocrrows import Piece, TableRows
from heocr.pdf.reader import _ocr_row_tables


def piece(text, y):
    box = [12, y, 145, y + 18]
    words = [OcrWord(text, box, 89.0)]
    return Piece(OcrLine(text, box, [89.0], words=words), words)


class RefusedFigures(unittest.TestCase):
    def test_keep_text_and_locate_alternative_even_if_all_refused(self):
        reader = Mock(sha256=models.TABLE_LINE_READER.sha256)
        reader.read_many.side_effect = self.refuse
        doc = SimpleNamespace(_crnn=reader, _deadline=None, _rtl=True, _photo=False, options={}, unread=[])
        table = TableRows([[[piece("−1,287.30%", 10)], [piece("32", 40)]]])
        block = _ocr_row_tables(doc, 0, Mock(lang="heb", psm=3, version="t", route=None),
                                [table], 2.0, Image.new("L", (320, 100), 255))[0][0]
        self.assertEqual([c.text for c in block.cells[0]], ["−1,287.30%", "32"])
        self.assertIn("table_cell_figures_differ", block.cells[0][0].flags)
        self.assertEqual(block.cells[0][1].flags, [])
        entry, = block.checks["number_readings"]
        self.assertEqual((entry["row"], entry["column"], entry["used"]), (0, 0, False))
        self.assertEqual((entry["first"], entry["second"]), ("−1,287.30%", "−1,237.30%"))
        self.assertEqual(entry["second_confidence"], 80.0)
        note, = doc.unread
        self.assertEqual(note.detail, "check the digits against the scan")
        self.assertEqual(note.bbox, entry["bbox"])
        reader.read_many.assert_called_once()

    @staticmethod
    def refuse(crops, *, refused=None):
        if refused is not None:
            refused[0] = crnn.LineReading("−1,237.30%", confidence=.80)
            refused[1] = crnn.LineReading("37", confidence=.799)
        return [None] * len(crops)

    def test_same_digits_and_nonfigures_do_not_trigger(self):
        for first, other in [("8.17", "817"), ("-52", "+52"), ("5–7", "59"), ("5", "6*"),
                             ("(2)3", "8"), ("§2", "12"), ("3, 8", "45"), ("3,,8", "28"),
                             ("1/9/", "18"), ("95%", "98% (3)")]:
            with self.subTest(first=first, other=other):
                self.assertIsNone(crnn.refused_figure(first, crnn.LineReading(other, confidence=.90), [], None))

    def test_multi_piece_cell_is_not_a_single_figure(self):
        reader = Mock(sha256=models.TABLE_LINE_READER.sha256)
        reader.read_many.side_effect = self.refuse
        doc = SimpleNamespace(_crnn=reader, _deadline=None)
        table = TableRows([[[piece("43", 10), piece("72", 40)]]])
        self.assertFalse(crnn.read_row_tables(doc, Image.new("L", (320, 100)), [table]))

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
