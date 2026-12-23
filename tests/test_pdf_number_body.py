"""Statistics tables that draw column lines in the header only and row lines beside the labels only: the body closes as one
merged cell, and its numbers belong to the grid's cells (invented text and numbers)."""

import unittest

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf

XS = [100.0, 200.0, 300.0, 400.0, 500.0]  # the labels stand in the last column, on the right
TOP, STEP = 700.0, 24.0
HEAD = ["2023", "2022", "2021", "ענף מומצא"]
BODY = [["1,204", "1,150", "998", "אריגה"], ["87", "-", "91", "קדרות"], ["12.5", "11.0", "9.8", "נגרות"], ["3", "4", "15", "צורפות"]]


def table(body=BODY, extra=()):
    bottom = TOP - STEP * (len(body) + 1)
    rules = [(XS[0], y, XS[-1], y) for y in (TOP, TOP - STEP, bottom)] + [(x, TOP, x, bottom) for x in (XS[0], XS[-2], XS[-1])]
    rules += [(x, TOP, x, TOP - STEP) for x in XS[1:-2]]  # columns: in the header only
    rules += [(XS[-2], TOP - STEP * r, XS[-1], TOP - STEP * r) for r in range(2, len(body) + 1)]  # rows: beside the labels only
    lines = []
    for r, row in enumerate([HEAD, *body]):
        for c, text in enumerate(row):
            if text:
                hebrew = c == len(row) - 1
                lines.append(TextLine(text, XS[c + 1] - 8 if hebrew else XS[c] + 30, TOP - STEP * r - 16, size=10, rtl=hebrew))
    return make_pdf([PdfPage(lines=lines + list(extra), rules=rules)])


class NumberBody(unittest.TestCase):
    def read(self, pdf):
        doc = heocr.extract(pdf, ocr=False)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        (block,) = [b for b in doc.blocks if b.kind == "table"]
        return block

    def assert_split(self, body):
        block = self.read(table(body))
        self.assertEqual([[c.text for c in row] for row in block.cells], [list(reversed(row)) for row in [HEAD, *body]])
        self.assertTrue(all((c.colspan or 1) == (c.rowspan or 1) == 1 for row in block.cells for c in row))
        self.assertIn("table_number_body_split", block.flags)
        return block

    def assert_kept(self, pdf):
        block = self.read(pdf)
        self.assertNotIn("table_number_body_split", block.flags)
        return block

    def test_each_number_goes_to_its_row_and_column(self):
        block = self.assert_split(BODY)
        for actual, wanted in zip(block.cells[1][1].bbox, [XS[2], 842 - TOP + STEP, XS[3], 842 - TOP + 2 * STEP]):
            self.assertAlmostEqual(actual, wanted, delta=1)

    def test_a_row_without_numbers_stays_empty(self):
        self.assert_split([BODY[0], ["", "", "", "מלאכות אחרות"], *BODY[1:]])

    def test_words_in_the_merged_cell_keep_it_merged(self):
        note = TextLine("הנתונים יפורסמו בהמשך", 380, TOP - STEP * 3 - 16, size=10)
        block = self.assert_kept(table([BODY[0], ["", "", "", "קדרות"], ["", "", "", "נגרות"], BODY[3]], [note]))
        self.assertIn("הנתונים יפורסמו בהמשך", " ".join(c.text for row in block.cells for c in row))

    def test_a_number_across_a_column_line_keeps_it_merged(self):
        wide = TextLine("123,456,789", XS[1] - 20, TOP - STEP * 2 - 16, size=10, rtl=False)
        self.assert_kept(table([BODY[0], ["", "", "", "קדרות"], *BODY[2:]], [wide]))

    def test_one_row_or_one_column_of_numbers_keeps_it_merged(self):
        blank = ["", "", "", "קדרות"]
        self.assert_kept(table([BODY[0], blank, blank]))
        self.assert_kept(table([[row[0], "", "", row[3]] for row in BODY]))


if __name__ == "__main__":
    unittest.main()
