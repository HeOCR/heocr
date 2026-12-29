"""Invented broken digits beside Hebrew words."""

import unittest
from types import SimpleNamespace

from heocr.ocr.note_strokes import confirmed, rejoined
from heocr.ocr.tesseract import OcrLine, OcrWord


class NoteStrokesTest(unittest.TestCase):
    def setUp(self):
        from PIL import Image, ImageDraw

        self.page = Image.new("L", (96, 48), 255)
        pen = ImageDraw.Draw(self.page)
        pen.line((22, 8, 22, 14), fill=0, width=3)
        pen.line((22, 17, 22, 22), fill=0, width=3)
        pen.arc((9, 7, 19, 35), 90, 270, fill=0, width=2)
        self.mark = SimpleNamespace(box=(21, 8, 24, 23), bracket=(9, 7, 15, 36), digits=1)

    def retry(self, detect, known=(), text="*)", previous="המחבר"):
        words = [OcrWord(previous, [32, 10, 86, 36], 90), OcrWord(text, [4, 7, 26, 37], 20)]
        line = OcrLine(previous + " " + text, [4, 7, 86, 37], words=words)
        return rejoined(line, self.page, detect, known)

    def test_only_detection_sees_the_join(self):
        def detect(window):
            self.assertEqual(window.getpixel((22, 15)), 0)
            return [self.mark]

        original = self.page.tobytes()
        self.assertEqual(self.retry(detect, text="״)."), [self.mark])
        self.assertEqual(self.page.tobytes(), original)
        self.assertEqual(self.page.getpixel((22, 15)), 255)

    def test_skip_letters_figures_and_ordinary_brackets(self):
        for text in ["י)", "1)", "5", ")", "**", "(*)"]:
            with self.subTest(text=text):
                self.assertEqual(self.retry(self.fail, text=text), [])
        self.assertEqual(self.retry(self.fail, previous="2003"), [])

    def test_keep_existing_detection(self):
        self.assertEqual(self.retry(lambda _: [self.mark], known=[(19, 10, 22, 14)]), [])

    def test_reject_unbracketed_multiple_or_other_words_ink(self):
        for change in [dict(bracket=None), dict(digits=2), dict(box=(34, 8, 40, 22)),
                       dict(bracket=(1, 9, 4, 30)), dict(box=(21, 38, 24, 47))]:
            with self.subTest(change=change):
                other = SimpleNamespace(**(vars(self.mark) | change))
                self.assertEqual(self.retry(lambda _: [other]), [])

    def test_require_agreement_and_confidence_at_all_sizes(self):
        votes = [("5", 92), ("5", 80)]
        self.assertTrue(confirmed("5", votes + [(" 5 ", 91)], 80))
        for third in [("5", 79), ("", 90), ("S", 99), ("4", 96), ("5.", 98)]:
            with self.subTest(third=third):
                self.assertFalse(confirmed("5", votes + [third], 80))
        self.assertFalse(confirmed("", [], 80))
        self.assertFalse(confirmed("5", votes, 80))
