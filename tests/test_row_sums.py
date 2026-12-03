"""A table's own arithmetic (heocr.ocr.rowsums): invented lists."""

import unittest

from heocr.ocr.rowsums import figures, judge

LIST = ["שולחן 3 380.00 1,140.00", "כיסא 16 ₪95 1,520", "מדף 2 610.50 1,221.00", "ארון 1 350 350", 'סה"כ 4,231.00']


class RowSumsTest(unittest.TestCase):
    def test_figures_of_a_row(self):
        self.assertEqual(figures("כיסא A-211 16 ₪ 95.5 1,520. (7)"), [1600, 9550, 152000, 700])
        self.assertEqual(figures("מסירה 09/01/2026 054-1234567 12"), [None, None, 1200])

    def test_rows_that_multiply_are_borne_out_and_others_are_not(self):
        self.assertEqual(judge(LIST), {0: True, 1: True, 2: True, 3: True})
        self.assertEqual(judge([*LIST[:3], "ארון 7 350 350", "ספה 2 1 900 1,800"]), {0: True, 1: True, 2: True, 3: False, 4: False})

    def test_a_thousands_comma_read_as_a_point_is_not_borne_out(self):
        self.assertEqual(judge([*LIST[:3], "ספסל 2 524 1.048"]), {0: True, 1: True, 2: True, 3: False})

    def test_a_table_without_such_rows_is_not_judged(self):
        self.assertEqual(judge(["לוב 677 2019 520", "לטביה 191 2019 341", "מרוקו 364 2018 119"]), {})
        self.assertEqual(judge([*LIST[:2], "ילדים 12 40 77"]), {})
        self.assertEqual(judge([*LIST[:3], "א 5 7 9", "ב 5 8 9", "ג 5 7 8", "ד 6 7 9"]), {})


if __name__ == "__main__":
    unittest.main()
