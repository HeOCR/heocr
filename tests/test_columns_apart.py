"""A table without lines that was read column by column is told by where its lines stand (``heocr.ocr.apart``)."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

from heocr.contract import Block, Cell
from heocr.ocr.apart import columns_apart, rows_apart


def block(*lines, kind="text"):
    return SimpleNamespace(kind=kind, lines=[SimpleNamespace(text=text, bbox=[x0, y, x1, y + 8], _words=()) for text, x0, x1, y in lines])


def column(x0, x1, rows, text="כוס", pitch=14):
    return block(*[(text, x0, x1, 100 + pitch * k) for k in range(rows)])


class ApartTest(unittest.TestCase):
    def test_three_columns_of_cells_read_one_after_another(self):
        page = [column(430, 460, 6), column(300, 330, 6, "12"), column(150, 175, 6, "340")]
        self.assertEqual(rows_apart(page), 6)
        self.assertTrue(columns_apart(page))

    def test_lines_a_line_model_emptied_still_stand_there(self):
        page = [column(430, 460, 6), column(300, 330, 6, "12"), column(150, 175, 6, "340")]
        for line in page[2].lines:
            line.text, line._words = "", (("340", 41.0),)
        self.assertEqual(rows_apart(page), 6)

    def test_what_was_read_in_rows_or_as_a_table_is_none(self):
        self.assertFalse(columns_apart([column(150, 460, 6, "כוס 12 340")]))
        self.assertFalse(columns_apart([column(430, 460, 6), column(300, 330, 6), Block(kind="table")]))

    def test_columns_left_out_of_the_table_that_stands_around_them(self):
        def table(box, flags=("unruled_table",)):
            return Block(kind="table", bbox=box, flags=list(flags), cells=[[Cell("כוס"), Cell("340")] for _ in range(5)])

        around = table([150, 98, 460, 166])
        middle = column(290, 320, 5, "12")
        self.assertEqual(rows_apart([around, middle]), 5)
        self.assertTrue(columns_apart([around, middle]))
        self.assertFalse(columns_apart([around, column(290, 320, 1, "12")]))  # one stray piece
        for line in middle.lines:  # a line model emptied them
            line.text, line._words = "", (("12", 41.0),)
        self.assertEqual(rows_apart([around, middle]), 5)
        self.assertFalse(columns_apart([around, column(60, 90, 5, "12")]))  # beside it
        self.assertFalse(columns_apart([around, block(*[("12", 290, 320, 180 + 14 * k) for k in range(5)])]))  # below it
        self.assertFalse(columns_apart([table([150, 98, 460, 166], flags=()), middle]))  # ruling lines say what is in it

    def test_only_a_spread_of_loose_cells_can_bridge_table_fragments(self):
        def table(box, columns=3):
            return Block(kind="table", bbox=box, flags=["unruled_table"],
                         cells=[[Cell("12") for _ in range(columns)] for _ in range(3)])

        upper = table([100, 40, 450, 90])
        lower = table([106, 123, 440, 173])
        loose = block(("טפסים", 395, 423, 101), ("17", 260, 272, 101), ("42", 125, 138, 101))
        self.assertTrue(columns_apart([upper, loose, lower]))
        self.assertFalse(columns_apart([upper, lower]))
        self.assertFalse(columns_apart([upper, block(("כותרת ביניים", 275, 398, 101)), lower]))
        self.assertFalse(columns_apart([upper, loose, table([106, 123, 440, 173], columns=4)]))
        self.assertFalse(columns_apart([upper, loose, table([250, 123, 565, 173])]))
        self.assertFalse(columns_apart([upper, loose, table([106, 168, 440, 218])]))
        margin = block(("א", 398, 410, 101), ("ב", 374, 383, 101), ("ג", 343, 358, 101))
        self.assertFalse(columns_apart([upper, margin, lower]))

    def test_a_form_in_two_columns_and_text_in_three(self):
        self.assertFalse(columns_apart([column(350, 460, 7, "שם: דנה"), column(100, 220, 7, "עיר: נחל")]))
        prose = "מילים רבות בשורה אחת של טור"
        self.assertFalse(columns_apart([column(400, 530, 12, prose), column(230, 360, 12, prose), column(60, 190, 12, prose)]))

    def test_one_row_of_short_pieces_is_no_table(self):
        page = [column(430, 460, 1), column(300, 330, 1), column(150, 175, 1), block(*[("סוף", 500, 530, 300 + 60 * k) for k in range(8)])]
        self.assertFalse(columns_apart(page))

    def test_rows_far_from_each_other_do_not_follow(self):
        page = [column(x, x + 30, 4, pitch=120) for x in (430, 300, 150)]
        self.assertEqual(rows_apart(page), 1)


if __name__ == "__main__":
    unittest.main()
