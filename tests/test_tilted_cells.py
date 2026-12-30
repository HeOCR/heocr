"""A grid hidden by skew can localize a page warning without rewriting the text layer."""
import unittest
from unittest.mock import patch

import heocr
from tests.synth.tilted_cells import form


class TiltedCells(unittest.TestCase):
    def read(self, pdf):
        # Keep the numeric layer without needing an installed OCR engine.
        with patch("heocr.pdf.reader._layer_digits", return_value=(1.0, 32, 99.0)):
            return heocr.extract(pdf, ocr=False)

    def test_only_adds_cell_notices(self):
        for angle in (2.5, -2.5):
            with self.subTest(angle=angle):
                pdf = form(angle=angle)
                with patch("heocr.pdf.ocrlayertables.deskewed_ink", return_value=()):
                    before = self.read(pdf)
                doc = self.read(pdf)
                self.assertIn("ocr_short_for_ink", doc.pages[0].flags)
                self.assertFalse(any(block.kind == "table" for block in doc.blocks))
                self.assertIn("7", doc.text)
                self.assertIn("+", doc.text)
                cells = [u for u in doc.unread if u.reason.startswith("table_cell_")]
                self.assertCountEqual([u.reason for u in cells], ["table_cell_ink_unread", "table_cell_unconfirmed"])
                for notice in cells:
                    self.assertEqual((notice.scope, notice.page), ("block", 0))
                    x = 70 if notice.reason == "table_cell_ink_unread" else 150
                    left, top, right, bottom = notice.bbox
                    self.assertTrue(left < x < right and top < 185 < bottom)
                    self.assertLess(right - left, 90)
                    doc.unread.remove(notice)
                self.assertEqual(doc.to_json(), before.to_json())

    def test_existing_table_and_visible_text_bypass_retry(self):
        with patch("heocr.pdf.ocrlayertables.deskewed_ink") as retry:
            table = self.read(form(angle=0))
            self.assertIn("ruled_tables", table.pages[0].flags)
            self.assertIn("ocr_short_for_ink", table.pages[0].flags)
            visible = self.read(form(visible=True))
            self.assertNotIn("text_layer_is_ocr", visible.pages[0].flags)
            retry.assert_not_called()

    def test_loose_lines_are_not_a_grid(self):
        doc = self.read(form(grid=False))
        self.assertIn("ocr_short_for_ink", doc.pages[0].flags)
        self.assertFalse(any(u.reason.startswith("table_cell_") for u in doc.unread))

    def test_no_page_warning_no_retry(self):
        with (patch("heocr.pdf.reader._ocr_regions", return_value={
            "image_regions_ocr": 0, "image_regions_unread": 0,
        }), patch("heocr.pdf.ocrlayertables.deskewed_ink") as retry):
            doc = self.read(form())
            self.assertIn("text_layer_is_ocr", doc.pages[0].flags)
            self.assertNotIn("ocr_short_for_ink", doc.pages[0].flags)
            retry.assert_not_called()
