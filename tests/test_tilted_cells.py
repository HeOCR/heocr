"""A grid hidden by skew can localize a page warning without rewriting the text layer."""
import unittest
from unittest.mock import patch

from PIL import ImageFont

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
                self.assertCountEqual([u.reason for u in cells], ["table_cell_unconfirmed"] * 2)
                for notice, x in zip(sorted(cells, key=lambda u: u.bbox[0]), (70, 150)):
                    self.assertEqual((notice.scope, notice.page), ("block", 0))
                    left, top, right, bottom = notice.bbox
                    self.assertTrue(left < x < right and top < 185 < bottom)
                    self.assertLess(right - left, 90)
                    doc.unread.remove(notice)
                self.assertEqual(doc.to_json(), before.to_json())

    def test_printed_blanks_do_not_multiply_the_page_warning(self):
        def dotted(draw, x, y):
            for dx in range(-72, 74, 15):
                draw.ellipse((x + dx, y, x + dx + 4, y + 4), fill=0)

        def specks(draw, x, y):
            for dx, dy in ((-22, -8), (-7, 12), (7, -16), (16, 4), (28, 18)):
                draw.ellipse((x + dx, y + dy, x + dx + 3, y + dy + 3), fill=0)

        for name, contents in (
            ("dash", lambda d, x, y: d.line((x - 23, y, x + 23, y), fill=0, width=5)),
            ("dots", dotted), ("specks", specks),
            ("square", lambda d, x, y: d.rectangle((x - 19, y - 19, x + 19, y + 19), outline=0, width=3)),
            ("circle", lambda d, x, y: d.ellipse((x - 18, y - 18, x + 18, y + 18), outline=0, width=3)),
            ("sloping rule", lambda d, x, y: d.line((x - 59, y - 1, x + 59, y + 2), fill=0, width=4)),
        ):
            with self.subTest(name=name):
                doc = self.read(form(contents=contents))
                self.assertIn("ocr_short_for_ink", doc.pages[0].flags)
                self.assertFalse(any(u.reason.startswith("table_cell_") for u in doc.unread))

    def test_missing_word_after_many_marks_takes_priority(self):
        def entries(draw, x, y):
            if x == 690 and y == 880:
                draw.text((x - 52, y - 20), "RIVER", fill=0, font=ImageFont.load_default(size=35))
            else:
                draw.line((x - 30, y - 10, x, y + 25, x + 30, y - 35), fill=0, width=7)

        doc = self.read(form(contents=entries))
        cells = [u for u in doc.unread if u.reason.startswith("table_cell_")]
        self.assertEqual(len(cells), 3)
        word, = [u for u in cells if u.reason == "table_cell_ink_unread"]
        x, y, right, bottom = word.bbox
        self.assertTrue(x < 230 < right and y < 293 < bottom)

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
