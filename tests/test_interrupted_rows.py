"""An interrupted run of numbered scan rows. All entries are invented."""

import unittest

from heocr.pdf.ocrrows import lines_left, table_rows
from heocr.pdf.tables import Rule
from tests.synth.interrupted_rows import ledger
from tests.test_ocr_rows import SCALE, line


class InterruptedRowsTest(unittest.TestCase):
    def test_wrap_belongs_to_previous_label(self):
        lines = ledger()
        table, = table_rows(lines, SCALE, rtl=True)
        self.assertEqual(len(table.rows), 8)
        self.assertEqual([p.text for p in table.rows[3][1]], ["Local Door Service", "Delivery"])
        self.assertEqual([row[2][0].text for row in table.rows], [str(500 + 3 * i) for i in range(9) if i != 4])
        self.assertEqual(lines_left(lines, table), [])

    def test_long_entry_with_index_on_other_edge(self):
        lines = ledger(wrap=False, side=1)
        table, = table_rows(lines, SCALE, rtl=True, cell_lines=True)
        self.assertEqual([row[-1][0].text for row in table.rows], [f"{i}." for i in range(1, 10)])
        self.assertEqual(table.rows[4][0][0].text, "504")
        self.assertEqual(table.rows[4][1][0].text, lines[13].text)
        self.assertEqual(lines_left(lines, table), [])

    def test_refuse_uncertain_boundaries(self):
        for options in (dict(skip=1), dict(shift=100), dict(extra="12"), dict(wrap=False, skip=-1)):
            with self.subTest(options=options):
                self.assertEqual(len(table_rows(ledger(**options), SCALE, rtl=True)), 2)
        lines = ledger()
        rule = Rule((lines[12].bbox[1] - 5) / SCALE, 130, 500)
        self.assertEqual(len(table_rows(lines, SCALE, rtl=True, rulings=lambda: ([rule], []))), 2)
        lines.append(line([("Note", 200, 270)], lines[12].bbox[1] + 44, "aside"))
        self.assertEqual(len(table_rows(lines, SCALE, rtl=True)), 2)

    def test_aligned_but_equidistant_word_stays_outside(self):
        lines = ledger()
        lines[12] = line([("Note", 1100, 1170)], 100 + 4 * 82, "note")
        tables = table_rows(lines, SCALE, rtl=True)
        self.assertEqual(len(tables), 2)
        for table in tables:
            lines = lines_left(lines, table)
        self.assertEqual([piece.text for piece in lines], ["Note"])
