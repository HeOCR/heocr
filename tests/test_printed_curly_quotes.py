"""Invented strokes in the modern line reader's coordinate system."""

import unittest
from unittest.mock import Mock

import numpy as np

from heocr.models import LINE_READER
from heocr.ocr.crnn import CrnnReader, LineReading
from heocr.ocr.strokes import quote_shape


def strokes(ink, x, *, top=8, bulbs=(True, True)):
    ink[12:34, x - 28:x - 20] = 1  # neighbouring print gives the line its contrast
    for center, above in zip((x - 4, x + 4), bulbs):
        ink[top:top + 10, center - 1:center + 1] = 1
        if above is not None:
            y = top if above else top + 6
            ink[y:y + 4, center - 2:center + 2] = 1


class PrintedQuotes(unittest.TestCase):
    def test_both_heads_must_agree(self):
        for bulbs, shape in [
                ((True, True), "”"), ((False, False), "“"), ((None, None), None),
                ((True, False), None), ((None, False), None)]:
            with self.subTest(bulbs=bulbs):
                ink = np.zeros((48, 72))
                strokes(ink, 36, bulbs=bulbs)
                self.assertEqual(quote_shape(ink, 36), shape)

    def test_no_evidence(self):
        ink = np.zeros((48, 72))
        self.assertIsNone(quote_shape(ink, 36))
        strokes(ink, 36, top=29)
        self.assertIsNone(quote_shape(ink, 36))
        ink.fill(0)
        strokes(ink, 36)
        self.assertIsNone(quote_shape(ink * 0.1, 36))
        ink[:, 36:] = 0
        self.assertIsNone(quote_shape(ink, 36))
        self.assertIsNone(quote_shape(ink, 140))

    def test_visual_frames_and_logical_text(self):
        reader = CrnnReader.__new__(CrnnReader)
        reader.sha256 = LINE_READER.sha256
        reader.alphabet = tuple("“א”")
        reader.canonical_marks = False
        ink = np.zeros((48, 144))
        strokes(ink, 34)
        strokes(ink, 106, bulbs=(False, False))
        reader._tensor = Mock(return_value=(None, ink))
        frames = np.zeros((36, 4))
        frames[8:10, 1] = frames[17, 2] = frames[26, 3] = 1
        before = LineReading("”א“", scored="”א“", confidence=0.97)
        self.assertEqual(reader._with_high(before, None, frames), before._replace(text="“א”"))
        altered = before._replace(text="” א“")
        self.assertEqual(reader._with_high(altered, None, frames), altered)
        reader._tensor.reset_mock()
        for text in ('"א"', 'א״ב', "א׳", "‘א’"):
            plain = LineReading(text)
            self.assertEqual(reader._with_high(plain, None, None), plain)
        reader.sha256 = "another model"
        self.assertEqual(reader._with_high(before, None, None), before)
        reader._tensor.assert_not_called()
