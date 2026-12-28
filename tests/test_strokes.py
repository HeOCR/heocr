"""How high a stroke stands between the letters of a line, on drawn lines."""
from __future__ import annotations

import unittest

import numpy as np

from heocr.ocr import crnn
from heocr.ocr.crnn import CrnnReader, LineReading
from heocr.ocr.strokes import high_hyphens, stroke_height


def line(*strokes, dark=1.0, slope=0.0, letters=(10, 34, 82, 106, 154, 178), marks=False):
    """A line 48 pixels high: letters from row 12 to 36, and strokes ``(x, row)`` 12 wide and 4 high."""
    ink = np.zeros((48, 210), dtype=np.float32)
    boxes = [(12, 36, x, x + 16) for x in letters] + [(row, row + 4, x - 6, x + 6) for x, row in strokes]
    if marks:
        boxes += [(39, 43, x + 5, x + 11) for x in letters]
    for top, bottom, left, right in boxes:
        for x in range(left, right):
            down = round(slope * x)
            ink[top + down:bottom + down, x] = dark
    return ink


class StrokeTest(unittest.TestCase):
    def test_a_maqaf_stands_high_and_a_hyphen_in_the_middle(self):
        for marks in (False, True):
            with self.subTest(vowel_marks=marks):
                self.assertGreater(stroke_height(line((66, 14), marks=marks), 66), 0.8)
                self.assertLess(stroke_height(line((66, 24), marks=marks), 66), 0.5)

    def test_a_slanted_line_is_measured_by_the_letters_beside_the_stroke(self):
        for slope in (-0.04, 0.04):
            with self.subTest(slope):
                self.assertGreater(stroke_height(line((66, 14), slope=slope), 66), 0.7)
                self.assertLess(stroke_height(line((66, 24), slope=slope), 66), 0.6)

    def test_the_picture_does_not_settle_it(self):
        for name, ink in (("no stroke", line()), ("a faint line", line((66, 14), dark=0.1)), ("no letters", line((66, 14), letters=())),
                          ("an upright mark", line() + np.pad(np.ones((10, 4), dtype=np.float32), ((12, 26), (64, 142))))):
            with self.subTest(name):
                self.assertIsNone(stroke_height(ink, 66))

    def test_each_hyphen_is_known_by_its_letters(self):
        text, places = "אב-גד-הו", [186, 162, 138, 114, 90, 66, 42, 18]
        self.assertEqual(high_hyphens(line((138, 14), (66, 24)), text, places), {"ב-ג"})
        self.assertEqual(high_hyphens(line((138, 14), (66, 14)), text, places), {"ב-ג", "ד-ה"})
        self.assertEqual(high_hyphens(line((138, 14), (66, 24)), "אב-גב-גו", places), frozenset())  # the same letters, high and low

    def test_the_line_reader_finds_its_hyphens_in_the_picture(self):
        from PIL import Image

        reader = CrnnReader.__new__(CrnnReader)
        reader._np, reader.height, reader.resample, reader.alphabet, reader.canonical_marks = np, 48, "bilinear", tuple("-אבגדהו"), False
        for row, high in ((14, {"ב-ג"}), (24, set())):
            ink = line((66, row), letters=(10, 34, 82, 106))
            frames = np.zeros((210 // crnn.STRIDE + 1, 8))
            frames[:, 0] = 1
            for x, letter in ((18, "ד"), (42, "ג"), (66, "-"), (90, "ב"), (114, "א")):  # left to right, as the picture runs
                frames[x // crnn.STRIDE, reader.alphabet.index(letter) + 1] = 2
            with self.subTest(row=row):
                got = reader._with_high(LineReading("אב-גד"), Image.fromarray(np.uint8(255 * (1 - ink))), frames)
                self.assertEqual(got.high, high)
        self.assertIsNone(reader._with_high(None, None, None))
        self.assertEqual(reader._with_high(LineReading("אבג"), None, None), LineReading("אבג"))  # no hyphen: nothing is measured


if __name__ == "__main__":
    unittest.main()
