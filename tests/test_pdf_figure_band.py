"""Keep figures under their headings when a rule beside the labels encloses only white space."""

import unittest

import heocr
from tests.synth.figure_band import HEAD, ROWS, figure_band
from tests.synth.pdf import TextLine


class FigureBandTest(unittest.TestCase):
    def read(self, data):
        doc = heocr.extract(data, ocr=False)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        table, = [b for b in doc.blocks if b.kind == "table"]
        return table

    def test_numbers_follow_their_own_row_label_and_column_heading(self):
        for left in (False, True):
            for rows in (ROWS[:2], ROWS):
                with self.subTest(left=left, count=len(rows)):
                    table = self.read(figure_band(rows, label_on_left=left))
                    wanted = [tuple(reversed(row)) if left else row for row in (HEAD, *rows)]
                    self.assertEqual([tuple(c.text for c in row) for row in table.cells], wanted)
                    self.assertIn("table_number_body_split", table.flags)
                    self.assertTrue(all(c.colspan == c.rowspan == 1 for row in table.cells for c in row))

    def test_do_not_split_a_shared_label_or_a_note(self):
        for rows in ((ROWS[0], ("", *ROWS[1][1:])), (ROWS[0], ("סל", "פרטים", "31", "57")),
                     (ROWS[0], ("סל", "", "31", "57")), (ROWS[0], ("סל", "10:15", "31", "57"))):
            with self.subTest(rows=rows):
                table = self.read(figure_band(rows))
                self.assertNotIn("table_number_body_split", table.flags)
                self.assertTrue(any(c.colspan > 1 for row in table.cells for c in row))

    def test_missing_heading_is_not_a_column_of_figures(self):
        table = self.read(figure_band(ROWS[:2], header=(HEAD[0], "", *HEAD[2:])))
        self.assertNotIn("table_number_body_split", table.flags)

    def test_occupied_strip_is_a_real_row(self):
        table = self.read(figure_band(ROWS[:2], extra=[TextLine("הערה", 530, 627, size=8)]))
        self.assertNotIn("table_number_body_split", table.flags)
        self.assertIn("הערה", table.cells[-1][0].text)
