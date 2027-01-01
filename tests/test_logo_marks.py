"""Invented letterheads and digits."""

import unittest
from dataclasses import replace

from PIL import Image, ImageDraw

from heocr.ocr.header_graphic import above_heading
from heocr.ocr.tesseract import OcrLine, OcrWord


def heading():
    def line(text, box, confidence):
        parts = text.split()
        x, y, r, b = box
        step = (r - x) // len(parts)
        words = [OcrWord(t, [x + i*step, y, x + (i+1)*step, b], confidence) for i, t in enumerate(parts)]
        return OcrLine(text, box, [confidence] * len(parts), words=words)

    return [line("7", [100, 10, 300, 110], 18),
            line("בית האור", [30, 135, 370, 168], 94),
            line("LIGHT HOUSE", [20, 180, 380, 210], 93)]


def graphic():
    image = Image.new("L", (400, 240), 255)
    draw = ImageDraw.Draw(image)
    draw.polygon([(100, 75), (200, 10), (300, 75)], fill=0)
    draw.rectangle((100, 63, 299, 77), fill=0)
    for x in (100, 185, 270):
        draw.rectangle((x, 77, x + 29, 109), fill=0)
    return image


class LogoTest(unittest.TestCase):
    def test_branching_mark(self):
        self.assertTrue(above_heading(graphic(), heading()))

    def test_real_digit_and_bar(self):
        image = Image.new("L", (400, 240), 255)
        draw = ImageDraw.Draw(image)
        draw.line([(100, 22), (279, 22), (176, 102)], fill=0, width=24)
        self.assertFalse(above_heading(image, heading()))
        draw.rectangle((100, 10, 299, 109), fill=0)
        self.assertFalse(above_heading(image, heading()))

    def test_keep_uncertain_context_and_confirmed_numbers(self):
        mark, upper, lower = heading()
        for lines in ([mark, upper], [mark, upper, upper],
                      [replace(mark, number_readings=[{}]), upper, lower],
                      [replace(mark, words=[replace(mark.words[0], confidence=91)]), upper, lower],
                      [mark, replace(upper, paragraph=("1", "2")), lower],
                      [mark, upper, replace(lower, bbox=[0, 180, 160, 210])]):
            with self.subTest(lines=lines):
                self.assertFalse(above_heading(graphic(), lines))
