"""Invented words and CTC frames. No weights needed."""

import unittest
from unittest.mock import Mock

from PIL import Image

from heocr.contract import Line, _is_word_confidence
from heocr.ocr.crnn import CrnnReader, _check_point_changes, _REVIEW_READER

try:
    import numpy as np
except ImportError:
    np = None


class PointChanges(unittest.TestCase):
    def test_only_changed_points_on_the_same_letters(self):
        words = [{"text": t} for t in "גַּן לֵב נר שָׁם".split()]
        _check_point_changes(words, "גַּן לֶב נֵר שָׁר")
        self.assertEqual([w.get("check_points") for w in words], [None, True, None, None])
        _check_point_changes(words, "גֶּן לֵב נר")
        self.assertNotIn("check_points", words[0])


@unittest.skipIf(np is None, "CRNN extra")
class ReviewPoints(unittest.TestCase):
    def setUp(self):
        self.reader = object.__new__(CrnnReader)
        self.reader.sha256 = _REVIEW_READER
        self.reader._np = np
        self.reader.height = 48
        self.reader.alphabet = tuple("ןַגֶ")
        self.reader.min_confidence = None
        self.crop = Image.new("L", (100, 40))

    def frames(self, mark=2, competitor=0):
        a = np.full((3, 5), -16.0)
        a[0, 1] = a[1, mark] = a[2, 3] = 0
        if competitor:
            a[1, competitor] = -0.2
        return [([0], [a], None)]

    def test_close_mark_keeps_all_scores_and_text(self):
        frames = self.frames(competitor=4)[0][1][0]
        out = self.reader._read(frames, word_confidence=True)
        word, = out.words
        self.assertTrue(word["check_points"])
        self.assertTrue(_is_word_confidence(out.words, out.text))
        self.assertFalse(_is_word_confidence([{**word, "check_points": 1}], out.text))
        line = Line(text="גן", bbox=[0, 0, 10, 5], words=out.words, _word_source=out.text)
        line._align_words()
        self.assertIsNone(line.words)
        self.reader.sha256 = "0" * 64
        other = self.reader._read(frames, word_confidence=True)
        del word["check_points"]
        self.assertEqual(out, other)

    def test_wider_crop_changes_only_review_status(self):
        self.reader._run_many = Mock(side_effect=[self.frames(), self.frames(mark=4)])
        progress = []
        out, = self.reader.read_many([self.crop], word_confidence=True, convention_evidence=["גן"], progress=progress.append)
        self.assertEqual(progress, [1])
        self.assertEqual(out.text, "גַן")
        self.assertTrue(out.words[0]["check_points"])
        second, evidence = self.reader._run_many.call_args.args
        self.assertEqual(second[0].size, (104, 40))
        self.assertEqual(evidence, ["גן"])

    def test_no_extra_read_on_bare_text_other_models_or_without_scores(self):
        for mark, reader, scored in [(0, _REVIEW_READER, True), (2, "other", True), (2, _REVIEW_READER, False)]:
            self.reader.sha256 = reader
            self.reader._run_many = Mock(return_value=self.frames(mark))
            out, = self.reader.read_many([self.crop], word_confidence=scored)
            self.reader._run_many.assert_called_once()
            self.assertFalse(any("check_points" in w for w in out.words or []))

    def test_second_inference_failure_keeps_first_reading(self):
        self.reader._run_many = Mock(side_effect=[self.frames(), ValueError("second pass failed")])
        out, = self.reader.read_many([self.crop], word_confidence=True)
        self.assertEqual(out.text, "גַן")
        self.assertNotIn("check_points", out.words[0])
