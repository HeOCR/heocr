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


class TallFontTest(unittest.TestCase):
    """Fonts whose boxes are much taller than their letters (Heebo, Alef): a space is measured by the type size."""

    def words(self, gap: float, **page) -> str:
        glyphs, x = [], 60.0
        for word in ("הלודג", "ןבא"):  # shown left to right
            for ch in word:
                glyphs.append((ch, x, 700.0))
                x += 6.0
            x += gap
        return heocr.extract(make_pdf([PdfPage(glyphs=glyphs, **page)]), ocr=False).text.strip()

    def test_a_tight_space(self) -> None:
        for box in ((0, 1000), (-260, 1050)):  # of 12-point type, 12 and 15.7 points
            for unit in (False, True):
                with self.subTest(box=box, unit=unit):
                    self.assertEqual(self.words(2.0, font_box=box, unit_font_size=unit), "אבן גדולה")
                    self.assertEqual(self.words(1.5, font_box=box, unit_font_size=unit), "אבןגדולה")

    def test_room_beside_a_maqaf_is_no_space(self) -> None:
        glyphs, x = [], 60.0
        for part, gap in (("2031", 2.0), ("־", 2.0), ("א\"צשת", 0.0)):
            for ch in part:
                glyphs.append((ch, x, 700.0))
                x += 6.0
            x += gap
        doc = heocr.extract(make_pdf([PdfPage(glyphs=glyphs, font_box=(-260, 1050))]), ocr=False)
        self.assertEqual(doc.text.strip(), 'תשצ"א־2031')

    def test_a_box_that_is_no_guide_to_the_type_size(self) -> None:
        # Some fonts drawn by the page itself have a type size that says nothing: the box is kept.
        from heocr.pdf.reader import page_text
        import pypdfium2 as pdfium

        for box, size in (((-260, 1050), 12.0), ((-200, 900), 0.0), ((-2000, 2000), 0.0)):
            with self.subTest(box=box):
                page = pdfium.PdfDocument(make_pdf([PdfPage(lines=[TextLine("אבן", 500, 700)], font_box=box)]))[0]
                self.assertEqual({round(a.type_size, 2) for a in page_text(page).atoms}, {size})


if __name__ == "__main__":
    unittest.main()
