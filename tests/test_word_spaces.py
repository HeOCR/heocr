"""Choosing the printed spaces where the page and line readers agree on the letters."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from heocr.contract import Block, Line
from heocr.models import LINE_READER
from heocr.ocr.crnn import LineReading, read_page_lines, read_pieces
from heocr.ocr.pieces import Piece
from heocr.ocr.tesseract import OcrLine, OcrWord
from heocr.ocr.word_spaces import keep_spaces
from tests.synth.word_spaces import strokes


FIRST = "מפתחות על השולחן"
JOINED = "מפתחותעל השולחן"


def document():
    reader = Mock(sha256=LINE_READER.sha256, version="test", alphabet=tuple("אבגדהוזחטיךכלםמןנסעףפץצקרשת "))
    reader.read_many.return_value = [LineReading(JOINED)]
    return SimpleNamespace(_crnn=reader, _deadline=None, unread=[], options={})


class WordSpacesTest(unittest.TestCase):
    def test_all_breaks_have_to_match_the_ink(self):
        self.assertTrue(keep_spaces(FIRST, JOINED, strokes(FIRST)))
        self.assertTrue(keep_spaces(FIRST, FIRST.replace(" ", ""), strokes(FIRST)))
        for image in (strokes(JOINED), strokes("מפתחו תעל השולחן"), strokes(FIRST, word_gap=3),
                      strokes(FIRST, letter_gap=5), strokes(FIRST, ink=235), strokes(FIRST, letter_gap=0)):
            self.assertFalse(keep_spaces(FIRST, JOINED, image))

    def test_keep_every_character_and_existing_space(self):
        for second in ("מפתחותעל השולחת", "מפתחותעל השולחן.", "מפתחותעל השו לחן", "מפתחותעל  השולחן"):
            with self.subTest(second=second):
                self.assertFalse(keep_spaces(FIRST, second, strokes(FIRST)))

    def test_a_space_cannot_move_even_when_more_are_added(self):
        first = "הילדים ליד הגדר בחצר"
        self.assertFalse(keep_spaces(first, "הילדיםליד הג דרבחצר", strokes(first)))

    def test_protected_text_stays_whole_even_with_a_gap(self):
        for tail in (" 12", " 1.2.34", ' בע"מ', " ת״ד", " ב־בית", " נחל-גן", " ab@cd.org", " אתר.ישראל", " כהן׳"):
            with self.subTest(tail=tail):
                self.assertFalse(keep_spaces(FIRST + tail, JOINED + tail, strokes(FIRST + tail)))

    def test_page_uses_its_own_box_and_the_modern_reader_only(self):
        for digest, expected in ((LINE_READER.sha256, FIRST), ("0" * 64, JOINED)):
            doc = document()
            doc._crnn.sha256 = digest
            line = Line(FIRST, [10, 5, 310, 35], _words=tuple((w, 97) for w in FIRST.split()))
            block = Block("text", FIRST, lines=[line], source="ocr")
            read_page_lines(doc, [block], strokes(FIRST), 1)
            self.assertEqual((line.text, block.text), (expected, expected))
            doc._crnn.read_many.assert_called_once()

    def test_photo_keeps_the_word_boxes(self):
        doc = document()
        piece = Piece((160, 20), 300, 30, 0)
        words = [OcrWord(t, [x, 9, x + width, 31], 95)
                 for t, x, width in zip(FIRST.split(), (247, 220, 153), (58, 18, 58), strict=True)]
        line = OcrLine(FIRST, piece.bbox(), [95] * len(words), ("0", "0"), words)
        [(result, _)] = read_pieces(doc, strokes(FIRST), [piece], [(line, 0)], 1)
        self.assertEqual(result.text, FIRST)
        self.assertEqual(result.words, words)
        doc._crnn.read_many.assert_called_once()
