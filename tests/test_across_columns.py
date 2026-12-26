"""A table without rules that lies across the gap between two text columns is no table (heocr.pdf.across_columns)."""

import unittest
from types import SimpleNamespace
from unittest import mock

from heocr.ocr.tesseract import OcrLine, OcrWord
from heocr.pdf import reader
from heocr.pdf.across_columns import lies_across, tables_without_columns
from heocr.pdf.ocrrows import Piece, TableRows


def line(x0, x1, y, words=6, text="מילה"):
    step = (x1 - x0) / words
    parts = [OcrWord(text, [x0 + step * k, y, x0 + step * (k + 1) - 4, y + 20], 95.0) for k in range(words)]
    parts[-1].bbox[2] = x1
    return OcrLine(" ".join(w.text for w in parts), [x0, y, x1, y + 20], words=parts)


def columns(count=10, top=600, right=(520, 960), left=(40, 480), words=None, **more):
    """Two columns of running text. The number of words changes from line to line, as in print: their spaces do not line up."""
    return [line(*side, top + 30 * k, words or 5 + k % 4, **more) for k in range(count) for side in (right, left)]


def rows_of(pairs):
    """A table with one line in each cell, and its lines, as the finders give them."""
    return TableRows([[[Piece(x, x.words)] for x in pair] for pair in pairs], lines=[x for pair in pairs for x in pair])


def table(right=(700, 960), left=(100, 300), rows=4):
    """Rows of one short piece in each column."""
    return rows_of([(line(*right, 100 + 40 * r, 2), line(*left, 100 + 40 * r, 2)) for r in range(rows)])


class LiesAcrossTests(unittest.TestCase):
    def across(self, rest, found=None):
        found = found or table()
        return lies_across(found, [*found.lines, *rest])

    def test_two_columns_go_on_below_the_table(self):
        self.assertTrue(self.across(columns()))

    def test_the_gap_need_not_be_in_the_middle_of_the_strip(self):
        self.assertTrue(self.across(columns(right=(400, 960), left=(40, 360))))
        self.assertTrue(self.across(columns(right=(660, 960), left=(40, 620))))

    def test_a_heading_over_both_columns_does_not_matter_but_text_across_the_page_does(self):
        whole = [line(40, 960, 1000 + 30 * k, 12) for k in range(6)]
        self.assertTrue(self.across(columns() + whole[:1]))
        self.assertFalse(self.across(columns() + whole))

    def test_a_table_in_one_column_of_text_is_kept(self):
        self.assertFalse(self.across([line(40, 960, 600 + 30 * k, 12) for k in range(20)]))

    def test_a_table_inside_one_of_two_columns_is_kept(self):
        self.assertFalse(self.across(columns(), table(right=(800, 960), left=(530, 640))))

    def test_a_table_alone_on_its_page_is_kept(self):
        self.assertFalse(self.across([]))
        wordy = rows_of(list(zip(*[iter(columns(12))] * 2)))
        self.assertFalse(self.across([], wordy))  # its own rows are not the text around it

    def test_few_lines_beside_each_other_are_not_enough(self):
        self.assertFalse(self.across(columns(7)))
        self.assertTrue(self.across(columns(8)))

    def test_more_rows_of_the_table_that_the_finder_missed_are_not_text(self):
        self.assertFalse(self.across(columns(words=2)))  # few words
        self.assertFalse(self.across(columns(text="1234")))  # figures
        short = [line(x1 - 150, x1, 600 + 30 * k, 5) for k in range(12) for x1 in (960, 480)]
        wide = columns(1, top=1200)
        self.assertFalse(self.across(short + wide))  # lines much shorter than their side is wide

    def test_a_table_with_one_column_has_no_strip(self):
        only = line(400, 600, 100, 2)
        self.assertFalse(self.across(columns(), rows_of([(only,)])))


class DroppedTablesTests(unittest.TestCase):
    """``tables_without_columns``: which tables of a page go, and when none does."""

    def setUp(self):
        self.false, self.real = table(), table(right=(800, 960), left=(530, 640))
        self.lines = [*self.false.lines, *columns()]

    def drop(self, tables, refused_box=None, across=True, others=False):
        def find(refused):
            if refused_box is None:
                return list(tables), None
            if refused is None:
                return [*tables, "the box as a table"], [0.9]
            refused.append(refused_box)
            return list(tables), None

        return tables_without_columns(find, self.lines, across=across, others=others)

    def test_a_table_across_the_columns_goes_when_it_is_the_only_one(self):
        self.assertEqual(self.drop([self.false]), ([], None, [self.false.bbox]))
        self.assertEqual(self.drop([self.false], across=False), ([self.false], None, []))

    def test_it_stays_beside_another_table(self):
        self.assertEqual(self.drop([self.false, self.real]), ([self.false, self.real], None, []))
        self.assertEqual(self.drop([self.false], others=True), ([self.false], None, []))

    def test_a_refused_box_comes_back_beside_another_table(self):
        self.assertEqual(self.drop([], [1, 2, 3, 4]), ([], None, [[1, 2, 3, 4]]))
        self.assertEqual(self.drop([self.real], [1, 2, 3, 4]), ([self.real, "the box as a table"], [0.9], []))
        self.assertEqual(self.drop([self.false], [1, 2, 3, 4]), ([], None, [[1, 2, 3, 4], self.false.bbox]))

    def test_a_table_with_rules_stays(self):
        ruled = table()
        ruled.horizontal_rules = True
        self.assertEqual(self.drop([ruled]), ([ruled], None, []))


class SecondReadingTests(unittest.TestCase):
    """A page with two text columns is not read again by pieces because short lists stand beside each other in them."""

    def asked(self, flags, misread=False, column=False):
        page = SimpleNamespace(route="ocr", signals={}, flags=list(flags))
        doc = SimpleNamespace(blocks=[], unread=[], pages=[page], _reading_columns=column)
        with (mock.patch.object(reader, "_reads_photos", return_value=True), mock.patch.object(reader, "time_up", return_value=False),
              mock.patch.object(reader, "columns_apart", return_value=True), mock.patch.object(reader, "_misread_tables", return_value=misread),
              mock.patch.object(reader, "_ocr_photo_pieces", side_effect=Asked)):
            try:
                reader._read_misread_tables_by_pieces(doc, 0, None, 595, 842, "T5", {}, None, [], (None, 300 / 72), None, (0, 0, 0))
            except Asked:
                return True
        return False

    def test_only_misread_cells_send_a_page_with_text_columns_there(self):
        self.assertTrue(self.asked([]))
        self.assertFalse(self.asked(["ocr_columns_no_table"]))
        self.assertTrue(self.asked(["ocr_columns_no_table"], misread=True))
        self.assertFalse(self.asked([], column="text"))  # one column that is read by itself
        self.assertTrue(self.asked([], misread=True, column="text"))


class Asked(Exception):
    pass


if __name__ == "__main__":
    unittest.main()
