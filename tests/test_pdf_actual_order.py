"""Invented native PDF marked content, including overlapping replacements."""

import unittest

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf, visual_order


def _marked(text, x, glyphs=None, *, invisible=False):
    return TextLine(glyphs or visual_order(text), x, 705, rtl=False, single_object=True, actual_text=text, invisible=invisible)


def _pdf(*lines):
    return make_pdf([PdfPage(lines=[
        TextLine("כותרת בדיקה באותיות רגילות", 510, 760),
        TextLine("העמוד מתאר את סדר המילים בשורה", 510, 740),
        *lines,
    ])])


class ActualOrder(unittest.TestCase):
    def test_digits_inside_reversed_replacement(self):
        data = _pdf(TextLine("מדור פרחים", 510, 705), _marked("גן ילדים 1672,", 350))
        original = heocr.extract(data, ocr=False, repairs=False)
        self.assertIn("גן ילדים 2761,", original.text)
        doc = heocr.extract(data, ocr=False)
        self.assertEqual(doc.text, original.text.replace("2761", "1672"))
        self.assertEqual([], heocr.validate(doc.to_dict()))
        self.assertIn("גן ילדים 1672,", doc.markdown)
        self.assertTrue(any(r["rule"] == "pdf_actual_text_order" for b in doc.blocks for r in b.repairs))

    def test_overlapping_replacement_and_independent_letters(self):
        title = "גינה ירוקה 1280"
        data = _pdf(TextLine(title, 510, 705), _marked(title, 438, ".....", invisible=True))
        original = heocr.extract(data, ocr=False, repairs=False)
        self.assertNotIn(title, original.text)
        doc = heocr.extract(data, ocr=False)
        self.assertEqual(title, doc.text.splitlines()[-1])
        self.assertEqual([], heocr.validate(doc.to_dict()))

    def test_no_deduplication_without_independent_agreement(self):
        for label, invisible in (("גינה ירוקה 1280", False), ("ערוגה אחרת 1280", True)):
            with self.subTest(label=label, invisible=invisible):
                data = _pdf(TextLine("גינה ירוקה 1280", 510, 705), _marked(label, 438, ".....", invisible=invisible))
                self.assertEqual(heocr.extract(data, ocr=False, repairs=False).text, heocr.extract(data, ocr=False).text)

    def test_correct_or_uncertain_stays(self):
        for t in ("גינה ירוקה", "1672,", "07.02.2032", "050-000-0000", "Box 1729,", "ערוגה A 1234,",
                  "טווח 1250, 2460,", "קוד 4455", "פרק 1234/56,"):
            with self.subTest(t=t):
                data = _pdf(TextLine("מדור פרחים", 510, 705), _marked(t, 350))
                original = heocr.extract(data, ocr=False, repairs=False)
                doc = heocr.extract(data, ocr=False)
                self.assertEqual(original.text, doc.text)
                self.assertEqual(original.markdown, doc.markdown)
