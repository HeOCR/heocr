"""A painted band on a page (a table's dark title row) is no text that OCR missed. All marks are drawn here."""

import unittest

from PIL import Image, ImageDraw

from heocr.ocr.regions import short_for_ink, unread_ink_beside_bands
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord

DPI = 150


def result(boxes):
    return OcrResult([OcrLine("מילה", list(box), words=[OcrWord("מילה", list(box), 90.0)]) for box in boxes])


class InkBesideBandsTest(unittest.TestCase):
    def setUp(self):
        self.page = Image.new("L", (1240, 1750), 255)
        self.draw = ImageDraw.Draw(self.page)
        self.body = [self.word(150 + 250 * c, 280 + 55 * r) for r in range(12) for c in range(4)]

    def word(self, x, y, letters=5, ink=0):
        """Open squares in the size and the stroke of letters."""
        for k in range(letters):
            self.draw.rectangle((x + 22 * k, y, x + 22 * k + 15, y + 18), outline=ink, width=3)
        return x, y, x + 22 * letters, y + 18

    def band(self):
        self.draw.rectangle((100, 100, 1140, 210), fill=20)
        return self.word(600, 145, letters=20, ink=255)

    def test_a_dark_title_row_is_not_unread_text(self):
        title = self.band()
        for read in ([*self.body, title], self.body):
            self.assertTrue(short_for_ink(self.page, result(read))[0])
            self.assertFalse(unread_ink_beside_bands(self.page, result(read), DPI)[0])

    def test_light_letters_in_the_band_count_as_ink(self):
        title = self.band()
        self.assertLess(unread_ink_beside_bands(self.page, result([*self.body, title]), DPI)[1], .01)
        self.assertGreater(unread_ink_beside_bands(self.page, result(self.body), DPI)[1], .03)

    def test_text_left_unread_beside_a_band_is_still_found(self):
        title = self.band()
        self.assertTrue(unread_ink_beside_bands(self.page, result([*self.body[:16], title]), DPI)[0])
        self.assertTrue(unread_ink_beside_bands(self.page, result([]), DPI)[0])

    def test_a_page_with_no_band_is_judged_as_before(self):
        for read in (self.body, self.body[:16], []):
            self.assertEqual(unread_ink_beside_bands(self.page, result(read), DPI), short_for_ink(self.page, result(read)))


if __name__ == "__main__":
    unittest.main()
