"""Light text on dark boxes is turned for OCR; blacked-out boxes, letters, ticks and pictures are left alone."""
import importlib.util
import unittest
from types import SimpleNamespace

HAVE = importlib.util.find_spec("PIL") is not None and importlib.util.find_spec("numpy") is not None
SCALE = 300 / 72


@unittest.skipUnless(HAVE, "Pillow and NumPy are optional")
class DarkBoxes(unittest.TestCase):
    def setUp(self):
        from PIL import Image, ImageDraw

        self.image = Image.new("L", (900, 700), 250)
        self.draw = ImageDraw.Draw(self.image)

    def seven(self, x, y, level=250, size=30):
        """A drawn 7: strokes, no font needed."""
        self.draw.line((x, y, x + size * 0.6, y, x + size * 0.2, y + size), fill=level, width=5)

    def turn(self):
        from heocr.ocr import darkboxes

        return darkboxes.turn(self.image, SCALE, 250)

    def test_a_number_in_a_dark_square_is_turned(self):
        for fill in (0, 60, 130):
            with self.subTest(fill=fill):
                self.draw.rectangle((400, 300, 470, 370), fill=fill)
                self.seven(426, 320)
                turned, boxes = self.turn()
                self.assertEqual(len(boxes), 1)
                self.assertTrue(all(abs(a - b) <= 2 for a, b in zip(boxes[0], (400, 300, 471, 371))), boxes)
                self.assertGreater(turned.getpixel((408, 308)), 240)  # the fill is paper now
                self.assertLess(turned.getpixel((434, 320)), 60)  # the digit is ink
                self.assertEqual(turned.getpixel((100, 100)), 250)
                self.assertEqual(self.image.getpixel((408, 308)), fill)  # the page itself stays

    def test_a_page_without_such_a_box_is_the_same_image(self):
        self.draw.line((50, 50, 850, 50), fill=0, width=6)
        self.seven(100, 100, level=0)
        turned, boxes = self.turn()
        self.assertIs(turned, self.image)
        self.assertEqual(boxes, [])

    def test_a_blacked_out_box_is_left_alone(self):
        self.draw.rectangle((300, 300, 600, 360), fill=0)
        self.assertEqual(self.turn()[1], [])

    def test_the_hole_of_a_large_letter_is_not_text(self):
        self.draw.rectangle((400, 300, 520, 420), fill=0)
        self.draw.rectangle((430, 330, 490, 390), fill=250)
        self.assertEqual(self.turn()[1], [])

    def test_dark_print_of_its_own_on_the_fill_is_not_lost(self):
        self.draw.rectangle((300, 300, 700, 400), fill=130)
        self.seven(330, 330)
        for x in range(400, 660, 40):
            self.seven(x, 330, level=0)
        self.assertEqual(self.turn()[1], [])

    def test_a_light_button_on_a_dark_bar_stays(self):
        self.draw.rectangle((100, 300, 800, 420), fill=30)
        for x in range(140, 440, 40):
            self.seven(x, 340)
        self.draw.rectangle((560, 325, 760, 395), fill=250)
        self.seven(640, 345, level=0)
        turned, boxes = self.turn()
        self.assertEqual(len(boxes), 1)
        self.assertGreater(turned.getpixel((600, 360)), 240)
        self.assertLess(turned.getpixel((648, 345)), 60)
        self.assertLess(turned.getpixel((148, 340)), 60)

    def test_a_shaded_picture_is_no_box(self):
        for x in range(300, 600):
            self.draw.line((x, 300, x, 500), fill=(x - 300) // 2)
        for x in range(330, 560, 50):
            self.seven(x, 380)
        self.assertEqual(self.turn()[1], [])

    def test_different_numbers_are_no_ticks_and_equal_marks_are(self):
        from heocr.ocr import darkboxes

        boxes = [[100, 100 + 100 * i, 170, 170 + 100 * i] for i in range(3)]
        ticks = [SimpleNamespace(bbox=tuple(box)) for box in boxes] + [SimpleNamespace(bbox=(500, 100, 550, 150))]

        class Engine:
            def __init__(self, *texts):
                self.texts = list(texts)

            def recognize(self, image, dpi, psm):
                return SimpleNamespace(lines=[SimpleNamespace(text=self.texts.pop(0))])

        self.assertEqual(darkboxes.without_numbers(Engine("1", "2", "3."), self.image, ticks, boxes, 300), ticks[3:])
        self.assertEqual(darkboxes.without_numbers(Engine("7", "7", "7"), self.image, ticks, boxes, 300), ticks)
        self.assertEqual(darkboxes.without_numbers(Engine("v", "", "4"), self.image, ticks, boxes, 300), ticks)


if __name__ == "__main__":
    unittest.main()
