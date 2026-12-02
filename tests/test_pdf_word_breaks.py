"""Word breaks that a leaning letter narrows, in PDF text layers (``lines._seen_word_break``)."""

import unittest

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf


class SeenWordBreakTest(unittest.TestCase):
    def test_a_letter_that_leans_into_the_space_keeps_it(self) -> None:
        # "bags of soil": the f reaches into the space, and 1.5 points are left of it.
        glyphs, x = [], 60.0
        for word, gap in (("bags", 2.6), ("of", 1.75), ("soil", 0.0)):
            for ch in word:
                glyphs.append((ch, x, 700.0))
                x += 6.0
            x += gap
        doc = heocr.extract(make_pdf([PdfPage(glyphs=glyphs, lines=[TextLine("first second", 60, 660, rtl=False)])]), ocr=False)
        self.assertEqual([line.text for block in doc.blocks for line in block.lines], ["bags of soil", "first second"])

    def test_a_drawn_space_that_the_next_letter_covers(self) -> None:
        # "to join": the j reaches back over more than half of the space glyph.
        glyphs = [("t", 60, 700), ("o", 66, 700), (" ", 72, 700), ("j", 73.2, 700), ("o", 79.2, 700), ("i", 85.2, 700), ("n", 91.2, 700)]
        doc = heocr.extract(make_pdf([PdfPage(glyphs=glyphs)]), ocr=False)
        self.assertEqual(doc.text.strip(), "to join")


if __name__ == "__main__":
    unittest.main()
