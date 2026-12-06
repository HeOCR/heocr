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

    def test_near_empty_mixed_page_adds_no_text(self):
        doc = heocr.extract(mixed_body(blank=True), tesseract=test_ocr.FAKE, ocr_model="heb")
        self.assertEqual(doc.text.splitlines(), ["דוח דוגמה סינתטי", "עמוד 1 מתוך 1"])
        self.assertEqual(doc.unread, [])
        self.assertEqual(doc.pages[0].coverage["image_regions_ocr"], 0)
