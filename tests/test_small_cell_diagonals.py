"""Small, invented marks in cells with room around them."""
import unittest

from PIL import Image, ImageDraw

from heocr.pdf.reader import _mark_like


class SmallCellDiagonals(unittest.TestCase):
    def test_small_marks_and_printed_bars(self):
        for scale in (2, 4, 6):
            with self.subTest(scale=scale):
                def draw(*strokes):
                    image = Image.new("L", (36 * scale, 24 * scale), 245)
                    pen = ImageDraw.Draw(image)
                    for stroke in strokes:
                        pen.line([(scale * x, scale * y) for x, y in stroke], fill=20, width=scale)
                    return image

                tick = draw([(9, 10), (12, 13), (17, 6)])
                cross = draw([(9, 6), (17, 13)], [(9, 13), (17, 6)])
                plus = draw([(9, 10), (17, 10)], [(13, 6), (13, 13)])
                strokes = draw([(9, 6), (11, 13), (13, 6), (15, 13), (17, 6)])
                self.assertTrue(_mark_like("/", tick, scale, 80))
                self.assertTrue(_mark_like("x", cross, scale, 80))
                self.assertFalse(_mark_like("+", plus, scale, 10))
                self.assertFalse(_mark_like("W", strokes, scale, 10))
                for text in ("", "2", "—", "שלו"):
                    self.assertFalse(_mark_like(text, cross, scale, 10))
