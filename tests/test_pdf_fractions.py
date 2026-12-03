"""½, № and other signs that PDFium spells out in right-to-left lines come out as the page has them."""

import unittest

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf

FILL = "ועוד שורה רגילה של המתכון, כדי שהדף יהיה בעברית"


def lines_of(*lines, **kwargs):
    doc = heocr.extract(make_pdf([PdfPage(lines=[TextLine(FILL, 545, 790), *lines], **kwargs)]), ocr=False)
    assert heocr.validate(doc.to_dict()) == []
    page = doc.pages[0]
    assert page.coverage["chars_read"] == page.coverage["chars_total"], page.coverage
    assert "coverage_mismatch" not in page.flags
    return [t for t in doc.text.split("\n") if t][1:]


class SpelledOutSignsTest(unittest.TestCase):
    def test_a_fraction_stays_after_its_number(self):
        texts = ["2½ כוסות קמח תופח", "½ כוס סוכר", "בין 1½ ל-2½ כוסות", "בערך 12¾, אולי 3⅓ כפות", "מחיר: 2½₪", "1½–2 כפות", "גובה 10⅛ אמות"]
        self.assertEqual(lines_of(*[TextLine(t, 545, 760 - 24 * n) for n, t in enumerate(texts)]), texts)

    def test_a_fraction_drawn_to_the_right_of_its_number_is_the_same_number(self):
        # Some programs keep "2½" in one left-to-right piece.
        doc = lines_of(TextLine("כוסות קמח", 500, 760), TextLine("2½", 506, 760, rtl=False))
        self.assertEqual(doc, ["2½ כוסות קמח"])

    def test_one_glyph_mapped_to_three_characters_is_the_fraction_it_shows(self):
        self.assertEqual(lines_of(TextLine("2½ כוסות קמח", 545, 760), remap={"½": "1/2"}), ["2½ כוסות קמח"])

    def test_a_fraction_written_with_three_characters_stays_three_characters(self):
        texts = ["2 1/2 כוסות קמח", "סעיף 1/2 לתקנון", "בתאריך 1/2/2027"]
        self.assertEqual(lines_of(*[TextLine(t, 545, 760 - 24 * n) for n, t in enumerate(texts)]), texts)

    def test_powers_and_other_signs_keep_their_place_beside_a_number(self):
        texts = ["דירה של 85 מ², קומה 3", "נפח של 20 מ³", "גבוה פי 10² בערך", "№ 12 ברשימה", "חום של 180℃ בערך", "גלים™ 3 בחנות"]
        self.assertEqual(lines_of(*[TextLine(t, 545, 760 - 24 * n) for n, t in enumerate(texts)]), texts)

    def test_fractions_in_english(self):
        self.assertEqual(lines_of(TextLine("Add 2½ cups and ¾ spoon", 50, 760, rtl=False)), ["Add 2½ cups and ¾ spoon"])
        self.assertEqual(lines_of(TextLine("הוסיפו Add 2½ cups לקערה", 545, 760)), ["הוסיפו Add 2½ cups לקערה"])


if __name__ == "__main__":
    unittest.main()
