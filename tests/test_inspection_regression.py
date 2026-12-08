import unittest
from unittest import mock

import heocr
from heocr.ocr.tesseract import OcrLine, OcrResult, Tesseract
from heocr.pdf.regiontext import text_bands
from tests.synth.inspection import EXPECTED, continuation, mixed_body
from tests import test_ocr


class InspectionRegressionTest(unittest.TestCase):
    setUp = test_ocr.OcrRouteTest.setUp
    def test_rtl_continuation_keeps_blank_answers_and_source_row_order(self):
        expected = EXPECTED["rtl-blank-continuation.pdf"]
        doc = heocr.extract(continuation(), ocr=False)
        tables = [block for block in doc.blocks if block.cells]
        self.assertEqual([block.page for block in tables], [0, 1])
        self.assertEqual(len(tables[0].cells), expected["continued_after_row"])
        self.assertEqual(
            [[cell.text for cell in row] for block in tables for row in block.cells],
            expected["rows"],
        )
        self.assertIn(expected["subtopic"], doc.text)

    def test_mixed_page_rereads_visible_line_ends(self):
        self._mixed_ocr(recover=True)

    def test_mixed_page_reports_the_box_of_each_unconfirmed_ending(self):
        self._mixed_ocr(recover=False)

    def test_blank_first_region_read_retries_visible_lines(self):
        attempts = []

        def recognize(image, *, dpi, psm=None):
            if psm != 7:
                return OcrResult([])
            bounds = image.point(lambda tone: 255 if tone < 190 else 0).getbbox()
            attempts.append(bounds)
            if len(attempts) > 1:
                return OcrResult([])  # a second visible band stays unread
            return OcrResult([OcrLine("שורת גוף שלמה", list(bounds), [96])])

        with (mock.patch.object(Tesseract, "recognize", side_effect=recognize),
              mock.patch("heocr.pdf.regiontext._edge_sliver", return_value=False)):
            doc = heocr.extract(mixed_body(), tesseract=test_ocr.FAKE, ocr_model="heb", check_numbers=False)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(doc.text.splitlines(), ["דוח דוגמה סינתטי", "שורת גוף שלמה", "עמוד 1 מתוך 1"])
        unread, = doc.unread
        self.assertEqual((unread.scope, unread.reason), ("line", "image_region_line_incomplete"))
        self.assertIsNotNone(unread.bbox)
        self.assertFalse(doc.pages[0].coverage["selection_safe"])
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def _mixed_ocr(self, *, recover):
        expected = EXPECTED["mixed-image-body.pdf"]["body"]
        attempts = []

        def recognize(image, *, dpi, psm=None):
            bands = list(text_bands(image))
            if psm == 7:
                text = expected[len(attempts)]
                attempts.append(text)
                if not recover:
                    return OcrResult([])
                return OcrResult([OcrLine(text, list(image.point(
                    lambda tone: 255 if tone < 190 else 0
                ).getbbox()), [96])])
            return OcrResult([
                OcrLine(line[:-1], [x0 + 32, y0, x1, y1], [95], (str(i), "1"))
                for i, (line, (x0, y0, x1, y1)) in enumerate(zip(expected, bands))
            ])

        with mock.patch.object(Tesseract, "recognize", side_effect=recognize):
            doc = heocr.extract(mixed_body(), tesseract=test_ocr.FAKE, ocr_model="heb", check_numbers=False)
        page = doc.pages[0]
        self.assertEqual(attempts, expected)
        self.assertEqual(page.route, "text_layer+ocr_regions")
        self.assertFalse(page.coverage["selection_safe"])
        self.assertEqual(page.coverage["image_regions_ocr"], 1)
        if recover:
            self.assertEqual([line for line in doc.text.splitlines() if line in expected], expected)
            self.assertEqual(doc.unread, [])
        else:
            self.assertEqual(page.coverage["status"], "partial")
            self.assertEqual(len(doc.unread), len(expected))
            for entry in doc.unread:
                self.assertEqual((entry.scope, entry.page, entry.reason), ("line", 0, "image_region_line_incomplete"))
                x0, y0, x1, y1 = entry.bbox
                self.assertTrue(40 <= x0 < x1 <= 555 and 130 <= y0 < y1 <= 330)

    def test_searchable_header_does_not_hide_sparse_body_ink(self):
        from PIL import Image, ImageDraw

        from heocr.ocr.regions import has_ink
        from tests.synth.pdf import PdfPage, TextLine, make_pdf

        image = Image.new("L", (1545, 1020), 255)
        draw = ImageDraw.Draw(image)
        for x in (1200, 1211, 1222, 1233):
            draw.rectangle((x, 460, x + 4, 471), fill=0)
        self.assertFalse(has_ink(image))
        pdf = make_pdf([PdfPage(
            lines=[TextLine("דוח דוגמה סינתטי", 550, 798), TextLine("עמוד 1 מתוך 1", 550, 42)],
            rasters=[(40, 502, 515, 340, image)],
        )])

        def recognize(im, *, dpi, psm=None):
            self.assertFalse(has_ink(im))
            band, = text_bands(im)
            return OcrResult([OcrLine("בדקו", band, [94])])

        with mock.patch.object(Tesseract, "recognize", side_effect=recognize):
            doc = heocr.extract(pdf, tesseract=test_ocr.FAKE, ocr_model="heb", check_numbers=False)
        self.assertIn("בדקו", doc.text)
        self.assertEqual(doc.pages[0].coverage["image_regions_ocr"], 1)
        self.assertEqual(doc.pages[0].coverage.get("image_regions_text_in_layer", 0), 0)

    def test_near_empty_mixed_page_adds_no_text(self):
        doc = heocr.extract(mixed_body(blank=True), tesseract=test_ocr.FAKE, ocr_model="heb")
        self.assertEqual(doc.text.splitlines(), ["דוח דוגמה סינתטי", "עמוד 1 מתוך 1"])
        self.assertEqual(doc.unread, [])
        self.assertEqual(doc.pages[0].coverage["image_regions_ocr"], 0)
