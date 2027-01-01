"""Whole rows below a horizontal rule on a scan."""

import unittest

from dataclasses import replace

from heocr.pdf.ocrrows import lines_left, table_rows
from tests.synth.numbered_rates import rates
from tests.test_ocr_rows import SCALE


def read(lines, rule):
    return table_rows(lines, SCALE, rtl=True, rulings=lambda: ([rule], []))


class NumberedRatesTest(unittest.TestCase):
    def test_wrapped_description_and_values_stay_in_print_order(self):
        lines, rule = rates()
        table, = read(lines, rule)
        self.assertFalse(table.row_major)
        self.assertEqual(table.header_rows, 2)
        self.assertEqual(table.spans, {(0, 1): 2})
        self.assertEqual([p.text for p in table.rows[1][1]], ["מחיר", "שנתי"])
        body = table.rows[table.header_rows:]
        self.assertEqual([r[0][0].words[0].text for r in body], [f"({i})" for i in range(1, 6)])
        self.assertEqual([r[1][0].text for r in body], ["411", "412", "413", "414", "415"])
        self.assertEqual([r[2][0].text for r in body], ["–", "22", "23", "24", "25"])
        self.assertEqual([len(r[0]) for r in body], [2, 1, 1, 2, 1])
        self.assertEqual(lines_left(lines, table), lines[-1:])
        self.assertCountEqual([id(w) for row in table.rows for cell in row for p in cell for w in p.words],
                              [id(w) for line in lines[:-1] for w in line.words])

    def test_no_partial_claim_or_parallel_list(self):
        for options in (dict(gap=True), dict(extra=True), dict(shift=100), dict(parallel=True)):
            with self.subTest(options=options):
                self.assertEqual(read(*rates(**options)), [])

    def test_require_rule_under_complete_heading(self):
        lines, rule = rates()
        self.assertEqual(table_rows(lines, SCALE, rtl=True), [])
        self.assertEqual(read(lines[3:], rule), [])
        middle = replace(rule, pos=530 / SCALE)
        self.assertEqual(table_rows(lines, SCALE, rtl=True, rulings=lambda: ([rule, middle], [])), [])

    def test_separate_lines_that_happen_to_align_are_not_a_price_row(self):
        lines, rule = rates()
        entry = lines[4]
        parts = [replace(entry, words=words, text=" ".join(w.text for w in words))
                 for words in (entry.words[:-2], entry.words[-2:])]
        lines[4:5] = parts
        self.assertEqual(read(lines, rule), [])
