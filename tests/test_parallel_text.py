"""Invented levelled pieces, before the page reader joins each row."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from heocr.ocr import pieces
from heocr.ocr.tesseract import OcrLine


def line(x, y, width, height, text):
    bounds = [x, y - height / 2, x + width, y + height / 2]
    return [*bounds, OcrLine(text, bounds)]


class ParallelTests(unittest.TestCase):
    def setUp(self):
        self.head = line(0, 20, 380, 18, "בשדות אחרי הגשם")
        self.right = [line(240, 60 + 18 * i, 140, 14, text) for i, text in enumerate(
            ["אחרי הגשם הראשון", "יצאנו לחצר הגדולה", "לבדוק אם צמחו", "הזרעים הקטנים", "שזרענו בשדה"])]
        self.left = [line(0, 60 + 36 * i, 230, 24, text) for i, text in enumerate(
            ["הערב ירד על העמק", "עננים עלו ממערב", "והרוח שככה לאטה"])]
        self.after = line(0, 165, 380, 18, "כאן מתחיל הפרק הבא")

    def page(self):
        return [self.head, *self.right, *self.left, self.after]

    def test_two_sizes_with_separate_spacing_between_spanning_lines(self):
        page = self.page()
        blocks = pieces.in_order(page, prose=True)
        self.assertEqual([row for block in blocks for row in block], [[b[4]] for b in page])
        with patch.object(pieces, "PARALLEL_TEXT", False):
            old = pieces.in_order(page, prose=True)
        self.assertEqual(pieces.in_order(page), old)  # table detection
        self.assertEqual(sum(len(row) > 1 for block in old for row in block), 3)

    def unchanged(self, page):
        self.assertEqual(pieces.in_order(page, prose=True), pieces.in_order(page))

    def test_table_with_rows_at_the_same_height(self):
        self.unchanged([*self.left, *self.right[::2]])

    def test_list_and_amounts(self):
        for label in ("• ", "23. ", "100 "):
            for b in self.right:
                b[4].text = label + "פריט נוסף ברשימה"
            self.unchanged(self.page())

    def test_one_paragraph_and_a_line_crossing_the_gap(self):
        self.unchanged(self.left)
        self.unchanged(self.page() + [line(0, 78, 380, 12, "הערה לרוחב הדף")])

    def test_short_cells_and_uncertain_gutter(self):
        for b in self.right:
            b[4].text = "כן"
        self.unchanged(self.page())
        self.unchanged(self.page()[:-3] + [self.after])

    def test_follow_through_an_already_separated_lower_half(self):
        upper = pieces._rows(self.page()[:-1])
        right = [[line(240, 150 + 18 * i, 140, 14, "המשכנו אל הגן")] for i in range(4)]
        left = [[line(0, 168 + 36 * i, 230, 24, "כבר הגיע הערב")] for i in range(3)]
        following = [left, right]
        head, first, second = pieces._parallel(upper, 14, following)
        self.assertEqual(head, [[self.head]])
        self.assertEqual(first, [[b] for b in self.right] + right)
        self.assertEqual(second, [[b] for b in self.left] + left)
        self.assertFalse(following)

    def test_a_different_lower_layout_stays_separate(self):
        upper = pieces._rows(self.page()[:-1])
        following = [[[line(x, 150 + 20 * i, 180, 16, "סעיף נוסף בנפרד")] for i in range(4)] for x in (0, 200)]
        _, first, second = pieces._parallel(upper, 14, following)
        self.assertEqual(len(following), 2)
        self.assertEqual(first, [[b] for b in self.right])
        self.assertEqual(second, [[b] for b in self.left])

    def test_reader_keeps_both_passages_out_of_each_others_lines(self):
        from tests.test_photo_pieces import Reader, ReaderTest

        page = self.page()
        found = [pieces.Piece((100 + (x + r) * 1.25, 200 + (y + b) * 1.25), (r - x) * 2.5, (b - y) * 2.5, 0)
                 for x, y, r, b, _ in page]
        texts = [b[4].text for b in page]
        doc = ReaderTest().extract(found, Reader(texts))
        self.assertEqual([line.text for block in doc.blocks for line in block.lines], texts)
