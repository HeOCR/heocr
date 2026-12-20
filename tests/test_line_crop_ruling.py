import unittest

from PIL import Image, ImageDraw

from heocr.ocr.line_crop import without_ruling


def _line(rules=()):
    image = Image.new("L", (600, 60), 245)
    draw = ImageDraw.Draw(image)
    for y in rules:
        draw.line([(0, y), (599, y)], fill=150, width=2)
    for x in range(20, 580, 25):  # strokes of "text", the middle one crossing the lower rule
        draw.line([(x, 12), (x + 6, 40)], fill=30, width=3)
    return image


class WithoutRulingTest(unittest.TestCase):
    def test_a_plain_line_is_left_alone(self):
        self.assertIsNone(without_ruling(_line()))

    def test_rules_above_and_below_the_text_are_painted_out(self):
        image = _line(rules=(5, 52))
        clean = without_ruling(image)
        self.assertIsNotNone(clean)
        self.assertEqual(clean.size, image.size)
        pixels = clean.convert("L")
        self.assertGreater(min(pixels.getpixel((x, 52)) for x in (3, 100, 590)), 230)  # the rule is gone
        self.assertLess(pixels.getpixel((21, 20)), 100)  # the strokes stay

    def test_ink_crossing_a_rule_stays(self):
        image = _line(rules=(30,))
        clean = without_ruling(image).convert("L")
        self.assertLess(image.getpixel((20 + 6 * 18 // 28 + 1, 30)), 100)
        self.assertLess(clean.getpixel((20 + 6 * 18 // 28 + 1, 30)), 100)

    def test_a_dark_block_is_not_a_ruling(self):
        image = Image.new("L", (600, 60), 245)
        ImageDraw.Draw(image).rectangle([0, 10, 599, 50], fill=40)
        self.assertIsNone(without_ruling(image))

    def test_a_thin_rule_in_a_tall_crop_is_left_alone(self):
        image = Image.new("L", (1800, 240), 245)  # the rule is under a twentieth of the height: the crop reads fine as it is
        ImageDraw.Draw(image).line([(0, 120), (1799, 120)], fill=150, width=2)
        self.assertIsNone(without_ruling(image))

    def test_many_painted_rows_are_no_ruling(self):
        image = Image.new("L", (1800, 120), 245)
        draw = ImageDraw.Draw(image)
        for y in (30, 60, 90):
            draw.line([(0, y), (1799, y)], fill=150, width=6)
        self.assertIsNone(without_ruling(image))

    def test_a_page_shaped_image_is_not_touched(self):
        image = Image.new("L", (300, 400), 245)
        ImageDraw.Draw(image).line([(0, 100), (299, 100)], fill=150, width=2)
        self.assertIsNone(without_ruling(image))


if __name__ == "__main__":
    unittest.main()


class BandReasonTest(unittest.TestCase):
    def test_names_the_refusing_test_and_gives_numbers(self):
        from heocr.ocr.band_reason import text_band_reason

        plain = text_band_reason(_line())
        self.assertEqual(plain["reason"], "")
        self.assertIsNotNone(plain["band"])
        small = text_band_reason(Image.new("L", (30, 30), 245))
        self.assertEqual(small["reason"], "aspect")
        self.assertEqual(small["aspect"], 1.0)


class LineCountTest(unittest.TestCase):
    def test_lines_standing_on_one_another_count_once_in_a_line_shaped_image(self):
        from types import SimpleNamespace as N

        from heocr.ocr.handwriting_lines import _line_count

        def block(*boxes):
            return N(lines=[N(bbox=list(box)) for box in boxes])

        wide = Image.new("L", (600, 60))
        self.assertEqual(_line_count([block((0, 10, 300, 40), (300, 14, 590, 44))], 1.0, wide), 1)
        self.assertEqual(_line_count([block((0, 0, 300, 25), (0, 35, 300, 60))], 1.0, wide), 2)
        tall = Image.new("L", (300, 400))  # a page is never merged
        self.assertEqual(_line_count([block((0, 10, 300, 40), (0, 14, 300, 44))], 1.0, tall), 2)
