"""Invented numeric columns. Neither reader sees a suggested year."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from PIL import Image

from heocr.contract import Block, Cell
from heocr.ocr.table_years import FLAG, breaks, check
from heocr.ocr.tesseract import OcrUnavailable


def grid(values):
    return Block("table", page=1, flags=["ocr_numeric_grid"], cells=[
        [Cell(str(value), bbox=[0, i * 20, 80, i * 20 + 20]), Cell("75")] for i, value in enumerate(values)])


class TableYears(unittest.TestCase):
    def run_check(self, a, b, confidence=97, repairs=True):
        block = grid([2010, 2011, 2022, 2013])
        numbers = Mock()
        if isinstance(a, Exception):
            numbers.recognize.side_effect = a
        else:
            word = SimpleNamespace(text=a, confidence=confidence)
            numbers.recognize.return_value = SimpleNamespace(lines=[SimpleNamespace(words=[word])])
        reader = Mock()
        reader.read_many.return_value = [SimpleNamespace(text=b)]
        doc = SimpleNamespace(_crnn=reader, _deadline=None, unread=[], options={"repairs": repairs})
        flags, signals = [], {}
        check(doc, [block], numbers, Image.new("L", (100, 100), 255), 1, flags, signals)
        self.assertEqual(reader.read_many.call_args.args[0][0].size, (80, 20))
        self.assertIn("ocr_table_years", flags)
        return block, block.cells[2][0], doc.unread

    def test_independent_agreement(self):
        block, cell, unread = self.run_check("2012", "2012")
        self.assertEqual(cell.text, "2012")
        self.assertEqual(block.repairs[0]["from"], "2022")
        self.assertFalse(unread)

    def test_no_inference_from_order(self):
        for args in [("2012", "2017"), ("2022", "2022"), ("2012", "2012", 20),
                     (OcrUnavailable(), "2012"), ("2012", "2012", 98, False)]:
            block, cell, unread = self.run_check(*args)
            self.assertEqual(cell.text, "2022")
            self.assertFalse(block.repairs)
            self.assertIn(FLAG, cell.flags)
            self.assertEqual(unread[0].bbox, cell.bbox)

    def test_descending_and_missing_digit(self):
        hit, = breaks(grid([2008, 200, 2006, 2005]).cells)
        self.assertEqual(hit[-1], 2007)

    def test_abstentions(self):
        for middle in ["(4)2011", "2011*", "2011", "20.1", "", "201", "20119", "+2012"]:
            row = grid([2010, middle, 2012, 2013]).cells
            if middle == "201":
                row[1][0].colspan = 2
            self.assertFalse(list(breaks(row)))
        self.assertFalse(list(breaks(grid([2010, 2091, 2012]).cells)))
        self.assertFalse(list(breaks(grid([2010, 2091, 2012, 2014]).cells)))
