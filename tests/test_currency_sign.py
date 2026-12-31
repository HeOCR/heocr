"""Check a suspected currency sign without rewriting a scanned amount."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from PIL import Image, ImageDraw

from heocr.ocr import currency_sign
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrUnavailable, OcrWord


def printed(dollar=True):
    # Five separate digit positions and a low comma. A final S with a
    # protruding stroke, or a five with a flat top.
    image = Image.new("L", (144, 60), 255)
    pen = ImageDraw.Draw(image)
    for i, c in enumerate("23,740"):
        x = 8 + i * 18
        if c == ",":
            pen.line((x + 6, 35, x + 3, 42), fill=0, width=3)
        else:
            pen.text((x, 14), c, fill=0, font_size=22)
    pen.line([(129, 19), (119, 19), (117, 22), (117, 26), (129, 31),
              (129, 36), (126, 38), (117, 38)], fill=0, width=3)
    if dollar:
        pen.line((123, 14, 123, 43), fill=0, width=3)
    else:
        pen.line((117, 18, 117, 28), fill=0, width=3)
    return image


class CurrencySignTest(unittest.TestCase):
    def check(self, text="23,7405", raw="23,7405", *, dollar=True, answers=("23,740", "$")):
        word = OcrWord(raw, [8, 13, 132, 45], 88)
        line = OcrLine("סכום " + text, word.bbox, words=[word])
        doc = SimpleNamespace(_deadline=None, unread=[])
        block = SimpleNamespace(kind="text", page=2, text=line.text, lines=[line], flags=[])
        engine = Mock()
        engine.recognize.side_effect = [
            OcrResult([OcrLine(a, word.bbox)]) if isinstance(a, str) else a for a in answers
        ]
        currency_sign.check(doc, [block], {id(line): line}, printed(dollar), 2, engine)
        self.assertEqual((block.text, line.text, word.text), ("סכום " + text, "סכום " + text, raw))
        self.assertEqual(block.flags, [currency_sign.FLAG] if doc.unread else [])
        return doc.unread, engine

    def test_points_to_the_original_amount_and_keeps_its_digits(self):
        for raw in ("23,7405", "23,7408,"):
            with self.subTest(raw=raw):
                warnings, engine = self.check(raw=raw)
                self.assertEqual(len(warnings), 1)
                self.assertEqual(warnings[0].reason, "ocr_currency_sign_unsure")
                self.assertEqual((warnings[0].scope, warnings[0].page), ("part_line", 2))
                self.assertEqual(warnings[0].bbox, [4, 6.5, 66, 22.5])
                prefix, glyph = (call.args[0] for call in engine.recognize.call_args_list)
                self.assertGreater(prefix.width, glyph.width)

    def test_a_five_or_an_ordinary_number_needs_no_extra_read(self):
        for kwargs in (dict(dollar=False), dict(text="23,745"), dict(text="23,740.5"),
                       dict(text="23,7405 23,7408"), dict(text="23,7405%"), dict(text="23,7405-7"), dict(raw="23,7105")):
            with self.subTest(kwargs=kwargs):
                warnings, engine = self.check(**kwargs)
                self.assertFalse(warnings)
                engine.recognize.assert_not_called()

    def test_both_crops_must_agree(self):
        for answers in (("23,740", "5"), ("23,740", "S"), ("2,374", "$"), (OcrUnavailable("offline"),)):
            with self.subTest(answers=answers):
                self.assertFalse(self.check(answers=answers)[0])
