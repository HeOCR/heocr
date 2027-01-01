"""The same printed date under the two possible line orders."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image, ImageDraw

from heocr.contract import Block, Line
from heocr.ocr.bidi import logical_left_to_right, logical_with_order
from heocr.ocr.crnn import LineReading, ordered_as, read_page_lines, read_pieces, reread_lines
from heocr.ocr.pieces import Piece
from heocr.ocr.tesseract import OcrLine, OcrWord


def picture(dot=(8, 24, 11, 27)):
    image = Image.new("L", (160, 36), 255)
    pen = ImageDraw.Draw(image)
    for x in range(16, 150, 14):
        pen.rectangle((x, 8, x + 8, 27), fill=0)
    if dot:
        pen.rectangle(dot, fill=0)
    return image


def directions(visible):
    return LineReading(logical_with_order(visible)[0], left=logical_left_to_right(visible), confidence=0.99)


class DateStopTest(unittest.TestCase):
    def setUp(self):
        self.first = ".14/05/2032"
        self.box = [0, 0, 160, 36]
        reader = Mock(sha256="0" * 64, version="test", alphabet=tuple("0123456789./"), convention_aware=False)
        reader.read_many.return_value = [directions(self.first)]
        self.doc = SimpleNamespace(_crnn=reader, _deadline=None, _keep_points=False, unread=[], options={})

    def line(self):
        return OcrLine(self.first, self.box, [95], words=[OcrWord(self.first, self.box, 95)])

    def test_stop_on_a_scan_does_not_disturb_the_number_check(self):
        line = Line(self.first, self.box, _words=((self.first, 95),))
        block = Block("text", self.first, page=0, bbox=self.box, lines=[line], source="ocr")
        read_page_lines(self.doc, [block], picture(), 1.0)
        self.assertEqual(line.text, "14/05/2032.")
        self.assertEqual(block.text, line.text)
        self.assertNotIn("number_readers_differ", block.flags)
        self.assertIsNone(block.checks)

    def test_stop_on_a_photo_piece(self):
        read = read_pieces(self.doc, picture(), [Piece((80, 18), 145, 26, 0.)], [(self.line(), 0)], 1.0)
        self.assertEqual(read[0][0].text, "14/05/2032.")

    def test_table_cell_keeps_its_order(self):
        found = reread_lines(self.doc, picture(), [self.line()], cells=[0])
        self.assertEqual(found[0].text, self.first)

    def test_only_the_outside_stop_moves(self):
        visual = ".23.6.2031"
        seen = directions(visual)
        before = ordered_as(seen, visual)
        self.assertEqual(before.text, visual)
        self.assertEqual(ordered_as(seen, visual, crop=picture), before._replace(text="23.6.2031."))

    def test_ink_must_confirm_the_stop(self):
        for dot in (None, (8, 8, 11, 11), (151, 23, 154, 27), (6, 24, 15, 25), (10, 24, 16, 27)):
            with self.subTest(dot=dot):
                self.assertEqual(ordered_as(directions(self.first), self.first, crop=lambda: picture(dot)).text, self.first)

    def test_ambiguous_marks_never_request_a_picture(self):
        for visible in (".5", "5.", ".5 item", "12.50", ".75", ".75%", ".25%-2%", ".75%-80%", "...17", "Item.", "-42.75", ".-32",
                        "1.2.2030", "14/5/2032.", ".97/33/2000", ".1/2.2030", "..3/4/2028"):
            with self.subTest(visible=visible):
                seen = directions(visible)
                self.assertEqual(ordered_as(seen, visible, crop=lambda: self.fail(visible)), ordered_as(seen, visible))

    def test_readers_must_agree_on_the_figures(self):
        seen = directions(self.first)
        other = ".14/05/2033"
        self.assertEqual(ordered_as(seen, other, crop=picture), ordered_as(seen, other))
