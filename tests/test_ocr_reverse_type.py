"""Local reverse-type reread with physical line and word positions."""
import unittest
from unittest.mock import Mock

from PIL import Image, ImageDraw

from heocr.ocr.reverse_type import recover
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord


class ReverseTypeTest(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("L", (320, 160), 60)
        for x in (45, 58, 71, 101, 114, 127, 171, 184, 197, 235, 248, 261):
            ImageDraw.Draw(self.image).rectangle((x, 57, x + 6, 71), fill=245)
        self.box = (18, 18, 301, 126)
        self.old = self.make_line("מילים לבנות במסגרת", (43, 55, 209, 75))
        self.full = self.make_line("קראנו מילים לבנות במסגרת", (35, 47, 262, 67))
        self.engine = Mock()
        self.engine.recognize.return_value = OcrResult([self.full])

    @staticmethod
    def make_line(text, box):
        return OcrLine(text, list(box), [94] * len(text.split()), words=[OcrWord(text, list(box), 94)])

    def test_restores_an_unread_first_word_and_places_its_box(self):
        # The detector's line spans all the source ink, but OCR read only the suffix.
        self.old.bbox = [43, 55, 270, 75]
        lines = [self.old]
        self.assertEqual(recover(self.image, self.box, lines, self.engine, 150), 1)
        self.assertEqual([line.text for line in lines], ["קראנו מילים לבנות במסגרת"])
        self.assertEqual(lines[0].bbox, [43, 55, 270, 75])
        self.engine.recognize.assert_called_once()
        self.assertEqual(self.engine.recognize.call_args.kwargs["psm"], 6)

    def test_covered_ink_needs_no_reread(self):
        cover = self.make_line(self.full.text, [43, 55, 270, 75])
        self.assertEqual(recover(self.image, self.box, [cover], self.engine, 150), 0)
        self.engine.recognize.assert_not_called()

    def test_text_in_a_line_straddling_the_panel_is_already_covered(self):
        spanning = self.make_line(self.full.text, [43, 55, 310, 75])
        self.assertEqual(recover(self.image, self.box, [], self.engine, 150, surrounding=[spanning]), 0)
        self.engine.recognize.assert_not_called()

    def test_disagreeing_read_does_not_overwrite_the_original(self):
        unmatched = self.make_line("נכתב סיפור אחר", self.full.bbox)
        self.engine.recognize.return_value = OcrResult([unmatched])
        lines = [self.old]
        self.assertEqual(recover(self.image, self.box, lines, self.engine, 150), 0)
        self.assertEqual(lines, [self.old])
