"""Two columns of text that the scan-table detector took for a table stay text."""

import unittest

from heocr.ocr.tesseract import OcrLine, OcrWord
from heocr.pdf import scantables
from heocr.pdf.tables import Rule

BOX = [20, 80, 980, 1400]


def line(x0, x1, y, words=2):
    step = (x1 - x0) / words
    parts = [OcrWord("מילה", [x0 + step * k, y, x0 + step * (k + 1) - 6, y + 20], 95.0) for k in range(words)]
    return OcrLine(" ".join(w.text for w in parts), [x0, y, x1, y + 20], words=parts)


def notices(rows=4, lines=6):
    """Short lines, headings and lists in both columns, with a white band after every few lines."""
    out = []
    for r in range(rows):
        for k in range(lines):
            y = 100 + r * 300 + 30 * k
            out += [line(960 - 80 * (2 + k % 3), 960, y), line(460 - 70 * (2 + (k + 1) % 4), 460, y + 4)]
    return out


class ScanTextColumnsTests(unittest.TestCase):
    def build(self, lines, rulings=((), ())):
        return scantables.build(lines, BOX, 1.0, True, rulings, [])

    def test_two_columns_of_short_lines_are_no_table(self):
        self.assertIsNone(self.build(notices()))

    def test_the_refused_box_is_named_and_only_it(self):
        named = []
        self.assertIsNone(scantables.build(notices(), BOX, 1.0, True, ((), ()), named))
        self.assertEqual(named, [BOX])
        rows = [x for r in range(20) for x in (line(600, 960, 100 + 60 * r), line(100, 300, 100 + 60 * r))]
        self.assertIsNotNone(scantables.build(rows, BOX, 1.0, True, ((), ()), named))
        self.assertIsNone(scantables.build([], BOX, 1.0, True, ((), ()), named))
        self.assertEqual(len(named), 1)
        self.assertIsNotNone(scantables.build(notices(), BOX, 1.0, True))  # not asked to look for columns of text

    def test_a_third_column_of_clause_numbers_does_not_make_it_a_table(self):
        numbers = [line(975 + 0, 978, 100 + r * 300, 1) for r in range(4)]
        shifted = [line(x.bbox[0] - 60, x.bbox[2] - 60, x.bbox[1]) if x.bbox[2] > 900 else x for x in notices()]
        self.assertIsNone(self.build(shifted + numbers))

    def test_names_of_many_lines_beside_one_figure_are_a_table(self):
        rows = [x for r in range(4) for x in
                [line(600, 960, 100 + r * 300 + 30 * k) for k in range(6)] + [line(100, 200, 100 + r * 300, 1)]]
        table = self.build(rows)
        self.assertIsNotNone(table)
        self.assertEqual(len(table.rows), 4)

    def test_rows_of_one_line_are_a_table(self):
        self.assertIsNotNone(self.build([x for r in range(20) for x in (line(600, 960, 100 + 60 * r), line(100, 300, 100 + 60 * r))]))

    def test_rows_divided_by_rules_keep_cells_of_many_lines(self):
        rules = [Rule(270 + 300 * k, 20, 980) for k in range(3)]
        self.assertIsNotNone(self.build(notices(), (rules, ())))

    def test_a_rule_between_the_columns_keeps_the_table(self):
        self.assertIsNotNone(self.build(notices(), ((), [Rule(500, 80, 1400)])))

    def test_pieces_at_one_height_are_one_line(self):
        rows = [line(x, x + 90, 100 + r * 300 + 30 * k, 1) for r in range(4) for k in range(2) for x in (640, 760, 120, 240)]
        self.assertIsNotNone(self.build(rows))

    def test_a_small_box_with_two_tall_cells_is_kept(self):
        self.assertIsNotNone(self.build(notices(rows=2, lines=5)))


if __name__ == "__main__":
    unittest.main()
