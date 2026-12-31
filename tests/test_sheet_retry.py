"""A sideways printed page can reach the same sheet probe twice."""
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image

from heocr.contract import Document
from heocr.ocr.tesseract import OcrResult, OcrUnavailable, Tesseract
from heocr.pdf import reader


class SheetRetry(TestCase):
    def setUp(self):
        self.doc = Document("x", 1, "pdf", "invented")
        self.doc._sheet_turn = 90
        self.image = Image.new("L", (320, 243), 255)
        self.engine = Tesseract(["invented"], Path("."), "heb", 3, "v", "x", {})
        self.engine.recognize = Mock(return_value=OcrResult([]))

    def probe(self, page=0, dpi=300, **kw):
        with patch("heocr.pdf.numeric_grid.prepare", return_value=(self.image, self.image.copy(), 0)):
            self.assertFalse(reader._numeric_sheet(self.doc, page, self.engine, self.image, dpi / 72,
                                                    320, 243, "T5", {}, None, [], 90, True, **kw))

    def test_reuse_only_identical_input_and_settings(self):
        self.probe()
        self.probe()
        self.assertEqual(self.engine.recognize.call_count, 1)
        self.image.putpixel((319, 242), 0)
        self.probe()
        self.engine.hebrew_page = True
        self.probe()
        self.probe(dpi=200)
        self.probe(page=1, dpi=200)
        self.probe(page=1, dpi=200, stacked="rtl")
        self.assertEqual(self.engine.recognize.call_count, 6)

    def test_failure_and_deadline_are_never_reused(self):
        self.engine.recognize.side_effect = [OcrUnavailable("invented"), OcrResult([]), OcrResult([])]
        self.probe()
        self.probe()
        self.doc._deadline = float("inf")
        self.probe()
        self.assertEqual(self.engine.recognize.call_count, 3)

    def test_rejection_dies_with_page(self):
        with patch.object(reader, "_ocr_page_routed", side_effect=lambda *a: self.probe()):
            reader._ocr_page(self.doc, 0, None, 320, 243, "T5", {}, None, [])
        self.assertIsNone(self.doc._rejected_sheet)
