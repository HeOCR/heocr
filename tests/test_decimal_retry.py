"""Invented digit-sized strokes and competing number readings."""

import unittest

from PIL import Image, ImageDraw

from heocr.ocr.decimal_retry import dropped, empty_retry, visible


class DecimalRetryTest(unittest.TestCase):
    def test_only_a_point_differs(self):
        self.assertEqual(dropped("4.56%", "456%"), (1, 2))
        self.assertEqual(dropped("-1,234.5", "-1,2345"), (4, 1))
        for first, retry in [("4.56%", "456"), ("4.56", "457"), ("1.234", "1234"),
                             ("2.3.25", "2325"), ("1,234", "1234"), ("-2.3", "23"), ("1.2 3", "12 3")]:
            self.assertIsNone(dropped(first, retry))

    def test_position_and_shape_of_the_point(self):
        image = Image.new("L", (84, 32), 250)
        draw = ImageDraw.Draw(image)
        for x in (6, 26, 41, 56):
            draw.rectangle((x, 6, x + 10, 25), fill=25)
        self.assertFalse(visible(image, 1, 2))
        draw.rectangle((19, 23, 21, 25), fill=130)
        self.assertTrue(visible(image, 1, 2))
        self.assertTrue(empty_retry(image, "456%"))
        self.assertFalse(empty_retry(image, "4,560"))
        self.assertFalse(empty_retry(image, "456 items"))
        self.assertFalse(visible(image, 2, 1))
        draw.rectangle((19, 26, 20, 29), fill=130)
        self.assertFalse(visible(image, 1, 2))  # descender of a comma
        draw.rectangle((19, 23, 21, 29), fill=250)
        draw.rectangle((19, 13, 21, 15), fill=25)
        self.assertFalse(visible(image, 1, 2))  # centred speck
