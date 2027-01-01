"""Handwriting width selection with invented CTC frames and no model files."""

import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from heocr.ocr import handwriting_reader as hw


class Neutral:
    def bonus(self, word):
        return 0.0

    def logprob(self, context, char):
        return 0.0


class Reader(hw.HandwritingLineReader):
    """Also exercise a backend that reuses the output buffer on the next call."""

    def __init__(self, frames):
        self.frames = iter(frames)
        self.buffer = np.empty_like(frames[0])
        self.chars = ["", "א", "ב"]
        self.char_lm = Neutral()
        self.word_prior = Neutral()
        self.logical = lambda text: text[::-1]
        self.widths = []

    def logprobs(self, pixels):
        self.widths.append(pixels.shape[-1])
        self.buffer[:] = next(self.frames)
        return self.buffer


def frame(a, b):
    return np.log(np.array([[1 - a - b, a, b], [0.98, 0.01, 0.01], [0.05, 0.9, 0.05]], dtype=np.float32))


class WinningScaleTest(unittest.TestCase):
    def test_one_decode_matches_all_scales_including_ties(self):
        image = Image.new("L", (248, 64), 255)
        a, b, low = frame(.95, .02), frame(.02, .95), frame(.68, .18)
        for winner, frames in [(0, [a, b, low]), (1, [low, b, a]), (2, [low, low, b])]:
            with self.subTest(winner=winner):
                all_scales = Reader(frames)
                readings = all_scales.read_scales(image)
                self.assertEqual(len(readings), len(frames))
                text, score = readings[winner]
                reader = Reader(frames)
                observed = []
                with patch.object(hw, "beam_decode", wraps=hw.beam_decode) as decode:
                    actual = reader.read(image, observe_ctc=lambda matrix: observed.append(matrix.copy()))
                self.assertEqual(actual, (reader.logical(text), score))
                self.assertEqual(reader.widths, all_scales.widths)
                self.assertEqual(len(observed), 1)
                np.testing.assert_array_equal(observed[0], frames[0])
                self.assertEqual(decode.call_count, 1)
                np.testing.assert_array_equal(decode.call_args.args[0], frames[winner])

    def test_blank_line_and_single_scale(self):
        blank = np.log(np.array([[.98, .01, .01]], dtype=np.float32))
        reader = Reader([blank])
        reader.scales = (1.0,)
        self.assertEqual(reader.read(Image.new("L", (120, 64))), ("", 0.0))
        self.assertEqual(len(reader.widths), 1)
