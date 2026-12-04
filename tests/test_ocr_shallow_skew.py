"""Baseline geometry from invented text and OCR word boxes."""
import unittest

from PIL import Image, ImageDraw, ImageFont

from heocr.ocr.shallow_skew import estimate
from heocr.ocr.tesseract import OcrLine, OcrWord


class ShallowSkewTest(unittest.TestCase):
    def test_thin_preview_abstains(self):
        self.assertEqual(estimate(Image.new("L", (160, 40_000))), 0.0)

    def test_baseline_votes_detect_both_directions_and_abstain_near_zero(self):
        image = Image.new("L", (1000, 1200), 248)
        pen = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=26)
        lines = []
        for y in range(130, 700, 51):
            for x, text in ((95, "12349"), (780, "HALL NAME")):
                pen.text((x, y), text, font=font, anchor="ls", fill=22)
                box = list(pen.textbbox((x, y), text, font=font, anchor="ls"))
                box[1] -= 15  # cover the ink after either rotation
                box[3] += 15
                lines.append(OcrLine(text, box, [90], words=[OcrWord(text, box, 90)]))
        for angle in (-.75, -.4, -.3, -.1, 0, .1, .3, .4, .75):
            with self.subTest(angle=angle):
                turned = image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=248)
                expected = -angle if abs(angle) >= .5 else 0.0
                actual = estimate(turned, lines)
                if expected:
                    self.assertAlmostEqual(actual, expected, delta=.15)
                else:
                    self.assertEqual(actual, 0.0)
