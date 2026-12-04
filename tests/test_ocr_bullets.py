"""Printed bullet shapes and genuine currency / at signs."""
import unittest

from PIL import Image, ImageDraw

from heocr.ocr import bullets
from heocr.ocr.tesseract import OcrLine, OcrWord


class OcrBulletTest(unittest.TestCase):
    def line(self, marker, word="רשימה"):
        words = [OcrWord(marker, [131, 9, 151, 29], 78), OcrWord(word, [18, 8, 121, 31], 96)]
        return OcrLine(f"{marker} {word}", [18, 8, 151, 31], [78, 96], words=words)

    def test_square_and_disc_misread_as_real_signs(self):
        for mark, draw in (("₪", "rectangle"), ("@", "ellipse")):
            with self.subTest(mark=mark):
                gray = Image.new("L", (160, 40), 255)
                getattr(ImageDraw.Draw(gray), draw)((131, 9, 150, 28), fill=0)
                line = self.line(mark)
                bullets.restore(gray, [line])
                self.assertEqual(line.text, "• רשימה")
                self.assertEqual(line.marks_turned[mark, "•"], 1)

    def test_open_ink_and_currency_stay_as_read(self):
        gray = Image.new("L", (160, 40), 255)
        ImageDraw.Draw(gray).ellipse((131, 9, 150, 28), outline=0, width=3)
        at = self.line("@")
        currency = self.line("₪", "10")
        bullets.restore(gray, [at, currency])
        self.assertEqual(at.text, "@ רשימה")
        self.assertEqual(currency.text, "₪ 10")

    def test_already_recognized_list_shapes_use_one_bullet(self):
        gray = Image.new("L", (160, 40), 255)
        for mark in ("■", "●", "•"):
            with self.subTest(mark=mark):
                line = self.line(mark)
                bullets.restore(gray, [line])
                self.assertEqual(line.text, "• רשימה")

    def test_original_page_bears_out_a_clipped_or_split_sign(self):
        gray = Image.new("L", (160, 40), 255)
        ImageDraw.Draw(gray).rectangle((131, 9, 150, 28), fill=0)
        line = self.line("&@")
        line.words[0].bbox[2] = 138
        bullets.restore(gray, [line])
        self.assertEqual(line.text, "&@ רשימה")
        bullets.restore(gray, [line], original_page=True)
        self.assertEqual(line.text, "• רשימה")

    def test_marker_read_alone_uses_adjacent_text_as_evidence(self):
        gray = Image.new("L", (240, 40), 255)
        ImageDraw.Draw(gray).rectangle((131, 9, 150, 28), fill=0)
        marker = OcrLine("₪", [132, 9, 147, 29], [78], words=[OcrWord("₪", [132, 9, 147, 29], 78)])
        body = OcrLine("רשימה", [18, 8, 121, 31], [96], words=[OcrWord("רשימה", [18, 8, 121, 31], 96)])
        amount = OcrLine("100", [158, 8, 190, 31], [96], words=[OcrWord("100", [158, 8, 190, 31], 96)])
        bullets.restore(gray, [marker, body, amount], original_page=True)
        self.assertEqual(marker.text, "₪")
        bullets.restore(gray, [marker, body], original_page=True)
        self.assertEqual(marker.text, "•")
