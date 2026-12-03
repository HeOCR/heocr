"""Checks for the optional, openly licensed magazine development fixture."""
import os
import unittest
from pathlib import Path

from tests.synth.magazine import page


class MagazineFixtureTests(unittest.TestCase):
    def test_invalid_page_and_dpi_rejected_without_font(self):
        for index, dpi in ((-1, 100), (60, 100), (0, 72)):
            with self.subTest(index=index, dpi=dpi), self.assertRaises(ValueError):
                page(index, "unused", dpi)

    @unittest.skipUnless(os.environ.get("HEOCR_MAGAZINE_FONT"), "open Hebrew font not supplied")
    def test_open_page_boxes_order_markers_and_variants(self):
        font = os.environ["HEOCR_MAGAZINE_FONT"]
        bold = os.environ.get("HEOCR_MAGAZINE_BOLD_FONT")
        self.assertTrue(Path(font).is_file())
        for index in (0, 1, 14, 29):
            for dpi in (100, 150, 300):
                for scan in (False, True):
                    with self.subTest(index=index, dpi=dpi, scan=scan):
                        image, gold = page(index, font, dpi, scan, bold)
                        self.assertEqual(gold["size"], list(image.size))
                        self.assertEqual(gold["reading_order"], [b["id"] for b in gold["blocks"]])
                        self.assertEqual([b["text"][0] for b in gold["blocks"] if b["kind"] == "bullet"], ["■", "●", "•"])
                        self.assertTrue(any(b["kind"] == "box" for b in gold["blocks"]))
                        self.assertEqual(any(b["kind"] == "caption" for b in gold["blocks"]), index % 3 != 0)
                        for item in gold["blocks"] + gold["objects"]:
                            x0, y0, x1, y1 = item["bbox"]
                            self.assertTrue(0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height, item)
