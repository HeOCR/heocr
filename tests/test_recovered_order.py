"""Place a paragraph read in the stamp pass without splitting any block."""

import copy
import unittest

from PIL import Image, ImageDraw

from heocr.contract import Block, Line
from heocr.ocr.recovered_order import place


def block(text, left, top, right, *flags):
    lines = [Line(s, [left, top + i * 15, right, top + i * 15 + 10]) for i, s in enumerate(text.splitlines())]
    return Block("text", text, source="ocr", lines=lines, bbox=[left, top, right, lines[-1].bbox[3]], flags=list(flags))


def example():
    return [
        block("על סדר היום", 275, 180, 420),
        block("נדון", 360, 202, 420, "covered_by_stamp"),
        block("הסעיף הבא מובא להצבעה", 75, 236, 420),
        block("בכבוד רב", 75, 570, 160),
        block("התכנית תפורסם לעיון הציבור ביום השלישי\nלאחר מכן נפתח את הדיון מחדש", 65, 202, 420, "ocr_stamp_text"),
    ]


class RecoveredOrderTest(unittest.TestCase):
    def setUp(self):
        self.page = Image.new("L", (1000, 1400), 255)

    def test_only_block_order_changes(self):
        items = example()
        before = copy.deepcopy(items)
        place(items, 0, self.page, 2)
        self.assertEqual(items, [before[i] for i in (0, 1, 4, 2, 3)])
        place(items, 0, self.page, 2)
        self.assertEqual(items, [before[i] for i in (0, 1, 4, 2, 3)])

    def test_same_margin_introduction_and_paragraph_move_together(self):
        items = example()
        items.insert(-1, block("הצעת החלטה", 310, 190, 420, "ocr_stamp_text"))
        before = items[:]
        place(items, 0, self.page, 2)
        self.assertEqual(items, [before[i] for i in (0, 1, 4, 5, 2, 3)])

    def test_nothing_moves_past_a_rule_or_table(self):
        for rule in ((150, 463, 820, 463), (460, 375, 460, 475)):
            page = self.page.copy()
            ImageDraw.Draw(page).line(rule, fill=0, width=2)
            items = example()
            before = copy.deepcopy(items)
            place(items, 0, page, 2)
            self.assertEqual(items, before)
        items = example()
        items.insert(2, Block("table", bbox=[70, 229, 430, 234]))
        self.check_unchanged(items)

    def check_unchanged(self, items, first=0):
        before = copy.deepcopy(items)
        place(items, first, self.page, 2)
        self.assertEqual(items, before)

    def test_stamp_signature_column_and_existing_paragraph(self):
        for extra in (block("נתקבל בלשכה\nדואר נכנס", 155, 202, 295, "ocr_stamp_text"),
                      block("מנהל המדור", 80, 229, 175, "ocr_stamp_text")):
            self.check_unchanged(example() + [extra])
        for other in (block("מן השוליים", 5, 205, 50),
                      block("הטקסט המלא כבר נמצא כאן", 70, 205, 415)):
            items = example()
            items.insert(2, other)
            self.check_unchanged(items)
        items = example()
        items[1].flags.clear()
        self.check_unchanged(items)
        self.check_unchanged(example(), first=1)
