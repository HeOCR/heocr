"""``ocr_deskew_wide``: a scanned page's turn is looked for up to 8 degrees either way instead of 3 (drawn pages, scripted engine,
no Tesseract)."""

import unittest
from io import BytesIO
from unittest import mock

from PIL import Image

import heocr
from heocr.ocr.regions import SKEW_MAX_DEG, SKEW_WIDE_DEG, skew_angle
from heocr.ocr.tesseract import OcrResult
from heocr.pdf import reader
from tests.test_ocr_empty_page import sheet


def turned(degrees):
    return sheet(255, 0).rotate(degrees, resample=Image.Resampling.BICUBIC, fillcolor=255)


class SkewSearchTests(unittest.TestCase):
    def test_a_small_turn_is_found_either_way(self):
        for limit in (SKEW_MAX_DEG, SKEW_WIDE_DEG):
            self.assertAlmostEqual(skew_angle(turned(2.0), limit), -2.0, delta=0.25)

    def test_a_turn_past_three_degrees_is_found_only_with_the_wide_search(self):
        for degrees in (5.0, -6.5):
            with self.subTest(degrees=degrees):
                self.assertEqual(skew_angle(turned(degrees)), 0.0)
                self.assertAlmostEqual(skew_angle(turned(degrees), SKEW_WIDE_DEG), -degrees, delta=0.25)

    def test_the_default_search_is_unchanged(self):
        self.assertEqual(SKEW_MAX_DEG, 3.0)


class OptionTests(unittest.TestCase):
    def read(self, **options):
        body = BytesIO()
        turned(5.0).save(body, "PNG", dpi=(100, 100))
        engine = mock.Mock(lang="heb", psm=3, version="tesseract invented", route=None)
        engine.recognize.return_value = OcrResult([])
        limits, ordinary = [], []

        def spy(image, max_deg=SKEW_MAX_DEG):
            limits.append(max_deg)
            return 0.0

        original = reader._ordinary_reading

        def watch(doc):
            ordinary.append(original(doc))
            return ordinary[-1]

        with mock.patch.object(reader, "engine_for", return_value=engine), \
             mock.patch.object(reader, "number_engine_for", return_value=None), \
             mock.patch.object(reader, "skew_angle", side_effect=spy), \
             mock.patch.object(reader, "_ordinary_reading", side_effect=watch):
            doc = heocr.extract(body.getvalue(), check_numbers=False, ocr_photo_pieces=False, **options)
        return doc, limits, ordinary

    def test_the_page_is_searched_wider_only_with_the_option(self):
        doc, limits, _ = self.read()
        self.assertEqual(set(limits), {SKEW_MAX_DEG})
        self.assertNotIn("deskew_wide", doc.options["ocr"])
        doc, limits, ordinary = self.read(ocr_deskew_wide=True)
        self.assertEqual(set(limits), {SKEW_WIDE_DEG})
        self.assertIs(doc.options["ocr"]["deskew_wide"], True)
        self.assertTrue(ordinary and all(ordinary))  # the ordinary reading and its line reader stay

    def test_the_option_needs_ocr(self):
        with self.assertRaisesRegex(ValueError, "needs OCR"):
            heocr.extract(b"%PDF-1.4", ocr=False, ocr_deskew_wide=True)


if __name__ == "__main__":
    unittest.main()
