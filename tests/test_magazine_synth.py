"""Checks for the seeded magazine development fixture."""
import os
import unittest

from tests.synth.magazine import BULLETS, FAMILIES, SPLITS, page, variants


class MagazineFixtureTests(unittest.TestCase):
    def test_disjoint_splits_and_render_variants(self):
        self.assertFalse(set(SPLITS["open"]) & set(SPLITS["closed"]))
        self.assertEqual(len(SPLITS["open"]), len(SPLITS["closed"]))
        self.assertEqual(len(SPLITS["ordinary"]), 300)
        self.assertEqual(len({variants(i)[0] for i in SPLITS["open"]}), 6)
        self.assertEqual(len(variants(0, all_variants=True)), 6)

    def test_invalid_page_and_dpi_rejected_without_font(self):
        for index, dpi in ((-1, 100), (60, 100), (0, 72)):
            with self.subTest(index=index, dpi=dpi), self.assertRaises(ValueError):
                page(index, [("unused", "unused")], dpi)

    @unittest.skipUnless(os.environ.get("HEOCR_MAGAZINE_FONT"), "open Hebrew font not supplied")
    def test_open_page_boxes_order_and_markers(self):
        font = os.environ["HEOCR_MAGAZINE_FONT"]
        bold = os.environ.get("HEOCR_MAGAZINE_BOLD_FONT", font)
        for index, family in enumerate(FAMILIES):
            for dpi, scan in variants(index):
                with self.subTest(index=index, dpi=dpi, scan=scan):
                    image, gold = page(index, [(font, bold)], dpi, scan)
                    self.assertEqual(gold["family"], family)
                    self.assertEqual(gold["size"], list(image.size))
                    self.assertEqual(gold["reading_order"], [b["id"] for b in gold["blocks"]])
                    self.assertEqual(tuple(b["text"][0] for b in gold["blocks"] if b["kind"] == "bullet"), BULLETS)
                    self.assertTrue(any(b["kind"] == "box" for b in gold["blocks"]))
                    self.assertTrue(any(b["bold"] for b in gold["blocks"]))
                    for item in gold["blocks"] + gold["objects"]:
                        x0, y0, x1, y1 = item["bbox"]
                        self.assertTrue(0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height, item)
