import unittest
from contextlib import closing
from unittest.mock import patch

import pypdfium2 as pdf
from PIL import Image

import heocr
from heocr.pdf.reader import page_text
from heocr.pdf.symbols import _shape
from tests.synth.truetype_digits import symbol_pdf


class PrintedSymbols(unittest.TestCase):
    def test_only_a_confirmed_shape_replaces_an_unknown(self):
        for diamond, expected in ((False, "▪"), (True, "◆")):
            with self.subTest(diamond=diamond):
                data = symbol_pdf(diamond=diamond)
                doc = heocr.extract(data, ocr=False)
                self.assertEqual(doc.text.strip(), expected + " 12345")
                self.assertNotIn("text_layer_unmapped_glyphs", doc.pages[0].signals)
                self.assertIn({"rule": "pdf_symbol_shape", "from": "U+FFFD", "to": expected, "count": 1},
                              doc.blocks[0].repairs)
                original = heocr.extract(data, ocr=False, repairs=False)
                self.assertIn("\ufffd", original.text)
                self.assertEqual(original.pages[0].signals["text_layer_unmapped_glyphs"], 1)

    def test_not_square_and_valid_mapping(self):
        doc = heocr.extract(symbol_pdf(narrow=True), ocr=False)
        self.assertIn("\ufffd", doc.text)
        self.assertEqual(doc.pages[0].signals["text_layer_unmapped_glyphs"], 1)
        with pdf.PdfDocument(symbol_pdf(mapped=True)) as doc, closing(doc[0]) as page:
            with patch.object(page, "render", side_effect=AssertionError):
                self.assertEqual(page_text(page).atoms[0].text, "X")

    def test_an_open_centre_or_cut_edge_does_not_match(self):
        for point in ((8, 8), (0, 0)):
            mask = Image.new("L", (16, 16), 255)
            mask.putpixel(point, 0)
            self.assertIsNone(_shape(mask))

    def test_ocr_route_does_not_use_the_layer_repair(self):
        with patch("heocr.pdf.symbols.printed_symbol", side_effect=AssertionError), \
                patch("heocr.pdf.reader.classify", return_value=("T4", [])):
            doc = heocr.extract(symbol_pdf(), ocr=False)
        self.assertNotIn("▪", doc.text)
        self.assertEqual(doc.pages[0].signals["text_layer_unmapped_glyphs"], 1)

    def test_unavailable_crop_keeps_the_warning(self):
        with patch.object(pdf.PdfPage, "render", side_effect=pdf.PdfiumError("no crop")):
            doc = heocr.extract(symbol_pdf(), ocr=False)
        self.assertIn("\ufffd", doc.text)
        self.assertEqual(doc.pages[0].signals["text_layer_unmapped_glyphs"], 1)
