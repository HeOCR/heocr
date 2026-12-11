"""The optional prior may resolve a weak mark without changing the printed base."""

import math
import unittest
from unittest.mock import Mock

import numpy as np

import heocr
from heocr.ocr.crnn import LineReading
from heocr.ocr.nakdan import PointingPrior, _WordInk, _ctc


class NakdanTests(unittest.TestCase):
    def test_ctc_sums_repeat_paths(self):
        frames = np.log(np.array([[.5, .5], [.5, .5], [.5, .5]]))
        self.assertAlmostEqual(math.exp(_ctc(frames, (1, 1))), .125)
        self.assertAlmostEqual(math.exp(_ctc(frames, (1,))), .75)

    def test_prior_changes_a_weak_vowel_and_keeps_the_base(self):
        frames = np.log(np.array([[.05, .44, .43, .08], [.01, .01, .01, .97]], dtype=np.float32))
        word = _WordInk("בַ", (1, 0), ((0, 1), (1, 2)), frames.argmax(axis=1), frames,
                        {"ַ": 1, "ָ": 2, "ב": 3})
        self.assertEqual(word.read(({"ַ": -5., "ָ": -.01},), .25), "בָ")

    def test_prior_keeps_a_clear_vowel(self):
        frames = np.log(np.array([[.01, .97, .01, .01], [.01, .01, .01, .97]], dtype=np.float32))
        word = _WordInk("בַ", (1, 0), ((0, 1), (1, 2)), frames.argmax(axis=1), frames,
                        {"ַ": 1, "ָ": 2, "ב": 3})
        self.assertEqual(word.read(({"ַ": -30., "ָ": 0.},), .5), "בַ")

    def test_unpointed_lines_and_rejected_crops_skip_inference(self):
        prior = PointingPrior.__new__(PointingPrior)
        prior._predict = Mock(side_effect=AssertionError("unexpected prediction"))
        readings = [LineReading("בלי ניקוד"), None]
        self.assertIs(prior.reread(None, (), readings, (0, 0)), readings)

    def test_extract_requires_paired_pin_and_convention_reader(self):
        with self.assertRaisesRegex(ValueError, "both nakdan_model and nakdan_sha256"):
            heocr.extract(b"x", nakdan_model="prior.onnx")
        with self.assertRaisesRegex(ValueError, "requires a local convention-aware crnn_model"):
            heocr.extract(b"x", nakdan_model="prior.onnx", nakdan_sha256="0" * 64)
