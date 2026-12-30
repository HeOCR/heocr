"""Only invented year columns."""
from types import SimpleNamespace
import unittest

from heocr.contract import Block, Cell
from heocr.ocr.table_years import FLAG, breaks, check


def grid(values):
    return Block("table", page=1, flags=["ocr_numeric_grid"], cells=[
        [Cell(str(value), bbox=[0, i * 20, 80, i * 20 + 20]), Cell("75")] for i, value in enumerate(values)])


class TableYears(unittest.TestCase):
    def test_mark_only_once_and_leave_text_alone(self):
        block = grid([2010, 2011, 2022, 2013])
        cell = block.cells[2][0]
        doc = SimpleNamespace(_deadline=None, unread=[])
        flags, signals = [], {}
        for _ in range(2):
            check(doc, [block], flags, signals)
        self.assertEqual(cell.text, "2022")
        self.assertFalse(block.repairs)
        self.assertIsNone(block.checks)
        self.assertEqual(cell.flags, [FLAG])
        self.assertEqual([entry.bbox for entry in doc.unread], [cell.bbox])
        self.assertEqual(flags, ["ocr_table_years"])
        self.assertEqual(signals, {"ocr_table_years": 1})

    def test_descending_and_missing_digit(self):
        hit, = breaks(grid([2008, 200, 2006, 2005]).cells)
        self.assertEqual(hit[-1].text, "200")

    def test_abstentions(self):
        for middle in ["(4)2011", "2011*", "2011", "20.1", "", "201", "20119", "+2012"]:
            row = grid([2010, middle, 2012, 2013]).cells
            if middle == "201":
                row[1][0].colspan = 2
            self.assertFalse(list(breaks(row)))
        self.assertFalse(list(breaks(grid([2010, 2091, 2012]).cells)))
        self.assertFalse(list(breaks(grid([2010, 2091, 2012, 2014]).cells)))
