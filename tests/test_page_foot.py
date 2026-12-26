"""The row at the foot of a page is read last: invented text and geometry."""

import unittest
from types import SimpleNamespace

from heocr.pdf import page_foot
from tests.test_ocr_order import paragraph


def page(shift=0):
    """Two columns, the foot's title under the right one and its number under the left one, in the order of a column at a time."""
    right = paragraph(310, 510, *range(100, 400, 15))
    title = paragraph(330, 510, 440, text="עלון הגינה 42, 3.5.2031")
    left = paragraph(40, 250, *range(100, 385, 15), text="שביל מוצל")
    number = paragraph(40, 60, 440 + shift, text="17")
    return right, title, left, number


class PageFootTest(unittest.TestCase):
    def test_the_foot_follows_both_columns(self):
        prior = paragraph(40, 410, 90, text="דף קודם")
        right, title, left, number = page()
        blocks = [prior, right, title, left, number]
        self.assertTrue(page_foot.order_blocks(blocks, 1))
        self.assertEqual(blocks, [prior, right, left, title, number])
        self.assertIs(blocks[3], title)
        self.assertFalse(page_foot.order_blocks(blocks, 1))

    def test_the_number_may_stand_at_the_right_and_a_sign_below(self):
        right, _, left, _ = page()
        number = paragraph(490, 510, 440, text="- 18 -")
        title = paragraph(40, 230, 443, text="עלון הגינה 42")
        sign = paragraph(250, 290, 500, text="ד-7")
        blocks = [right, number, sign, left, title]
        self.assertTrue(page_foot.order_blocks(blocks, 0))
        self.assertEqual(blocks, [right, sign, left, number, title])

    def test_other_rows_keep_their_place(self):
        right, title, left, number = page()
        near = paragraph(40, 250, *range(100, 435, 15))  # the column goes on down to the row
        beside = paragraph(290, 310, 440, text="17")  # a figure in the title's own line
        words = paragraph(40, 250, 440, text="סוף הטור")  # the last lines of two columns
        after = paragraph(40, 510, 480, 495, text="הטקסט נמשך גם מתחת לשורה הזאת")
        figures = paragraph(330, 380, 440, text="1,250")
        clauses = paragraph(100, 480, *range(100, 400, 15))
        heading = paragraph(100, 510, 80, text="תקנון הגינה")
        clause, its_number = paragraph(100, 480, 440, text="הכלים יוחזרו למחסן"), paragraph(500, 510, 440, text="8")
        for name, blocks in {"a clause with its number in the margin": [its_number, heading, clauses, clause], "no white above": [right, title, near, number], "no space beside": [right, title, left, beside],
                             "no number": [right, title, left, words], "text below": [right, title, left, number, after],
                             "a row of figures": [right, figures, left, number], "a short page": [paragraph(310, 510, 100), title,
                                                                                                paragraph(40, 250, 100), number]}.items():
            with self.subTest(name):
                before = list(blocks)
                self.assertFalse(page_foot.order_blocks(blocks, 0))
                self.assertEqual(blocks, before)

    def test_rows_of_a_photo_with_a_table(self):
        def rows(block, number):
            return [([line], number) for line in block.lines]

        right, title, left, number = page()
        table = SimpleNamespace(bbox=[40, 100, 250, 380])
        parts = [rows(right, 1) + rows(title, 2), table, rows(number, 3)]
        ordered = page_foot.order_parts(parts)
        self.assertEqual(ordered, [rows(right, 1), table, rows(title, 2) + rows(number, 3)])
        self.assertIsNone(page_foot.order_parts(ordered))
        ordered = page_foot.order_parts([rows(right, 1) + rows(title, 2) + rows(left, 3) + rows(number, 4)])
        self.assertEqual(ordered, [rows(right, 1) + rows(left, 3), rows(title, 2) + rows(number, 4)])


if __name__ == "__main__":
    unittest.main()
