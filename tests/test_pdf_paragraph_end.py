"""A line with no letters ("1995.") that ends a left-to-right paragraph of a Hebrew document."""

import unittest

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf

HEBREW = ["רשימת המקורות של המאמר, לפי סדר הופעתם", "הספרים באנגלית מובאים בלשון המקור"]


def read(*lines):
    doc = heocr.extract(make_pdf([PdfPage(lines=[TextLine(t, 545, 800 - 18 * n) for n, t in enumerate(HEBREW)] + list(lines))]), ocr=False)
    return [t for t in doc.text.split("\n") if t][2:]


class ParagraphEndTest(unittest.TestCase):
    ENGLISH = "Miller, Dana, The Old Garden. London: River Press,"

    def test_under_english_at_its_left_edge(self):
        for end in ("1995.", "12 (1995), 14-20.", "(1995)."):
            with self.subTest(end=end):
                self.assertEqual(read(TextLine(self.ENGLISH, 60, 740, rtl=False), TextLine(end, 60, 722, rtl=False)), [self.ENGLISH, end])

    def test_elsewhere_the_page_decides(self):
        # At the right edge, or under a Hebrew line, or far below: a right-to-left line of its own.
        amount = "12.5, 1,200"
        english = TextLine(self.ENGLISH, 60, 740, rtl=False)
        for lines in ((english, TextLine(amount, 545, 722)), (english, TextLine(amount, 160, 640)), (TextLine(HEBREW[0], 300, 740), TextLine(amount, 160, 722))):
            with self.subTest(x=lines[1].x, y=lines[1].y):
                self.assertEqual(read(*lines)[1], amount)


if __name__ == "__main__":
    unittest.main()
