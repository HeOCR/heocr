"""Invented words and CTC frames. No weights needed."""

import unittest
from unittest.mock import Mock

from PIL import Image

from heocr.contract import Line, _is_word_confidence
from heocr.ocr.crnn import CrnnReader, LineReading, _check_point_changes, _REVIEW_READER, _vote_points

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

    def test_disagreement_without_majority_changes_only_review_status(self):
        self.reader._run_many = Mock(side_effect=[self.frames(), self.frames(mark=4), self.frames()])
        progress = []
        out, = self.reader.read_many([self.crop], word_confidence=True, convention_evidence=["גן"], progress=progress.append)
        self.assertEqual(progress, [1])
        self.assertEqual(out.text, "גַן")
        self.assertTrue(out.words[0]["check_points"])
        second, evidence = self.reader._run_many.call_args_list[1].args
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

    def test_two_matching_views_keep_the_original_as_an_alternative(self):
        for first in (self.frames(), self.frames(competitor=4)):
            self.crop.putpixel((0, 0), 0)
            self.reader._run_many = Mock(side_effect=[first, self.frames(mark=4), self.frames(mark=4)])
            out, = self.reader.read_many([self.crop], word_confidence=True, convention_evidence=["גן"])
            self.assertEqual(out.text, "גֶן")
            self.assertEqual(out.scored, out.text)
            self.assertTrue(_is_word_confidence(out.words, out.text))
            self.assertTrue(out.words[0]["check_points"])
            self.assertEqual(out.words[0]["alternative"], "גַן")
            moved, hints = self.reader._run_many.call_args.args
            self.assertEqual(hints, ["גן"])
            self.assertEqual(moved[0].size, self.crop.size)
            self.assertEqual([moved[0].getpixel((i, 0)) for i in range(2)], [255, 0])

    def test_shift_failure_keeps_word_and_warning(self):
        self.reader._run_many = Mock(side_effect=[self.frames(), self.frames(mark=4), ValueError("shift failed")])
        out, = self.reader.read_many([self.crop], word_confidence=True)
        self.assertEqual(out.text, "גַן")
        self.assertTrue(out.words[0]["check_points"])

    def test_no_shift_for_unflagged_line(self):
        self.reader._run_many = Mock(side_effect=[self.frames(), self.frames()])
        out, = self.reader.read_many([self.crop], word_confidence=True)
        self.assertEqual(self.reader._run_many.call_count, 2)
        self.assertNotIn("check_points", out.words[0])


class VoteRecord(unittest.TestCase):
    @staticmethod
    def line(text, score=80):
        words = []
        pos = 0
        for value in text.split():
            start = text.index(value, pos)
            pos = start + len(value)
            words.append(dict(start=start, end=pos, text=value, confidence=score, letter_confidences=[score] * len(value),
                              letter_margins=[50] * len(value), letter_blank_confidences=[10] * len(value)))
        return LineReading(text, left=text, scored=text, words=words)

    def test_length_changes_realign_all_words_and_keep_unflagged_scores(self):
        first = self.line("  סֵפֶר,  זֶרַע מַיִם!")
        first.words[0].update(check_points=True, alternative="סֵפָר,")
        first.words[2]["check_points"] = True
        wider = self.line("סֵפֶּר, זֵרַע מַים!", 94)
        moved = self.line("סֵפֶּר, זֵרַע מַים!", 97)
        result = _vote_points(first, wider, moved)
        self.assertEqual(result.text, "  סֵפֶּר,  זֶרַע מַים!")
        self.assertEqual(result.text, result.left)
        self.assertEqual(result.text, result.scored)
        self.assertTrue(_is_word_confidence(result.words, result.text))
        self.assertEqual([w["confidence"] for w in result.words], [94, 80, 94])
        record = Line(text=result.text, bbox=[0, 0, 100, 20], words=result.words, _word_source=result.scored)
        record._align_words()
        words = record.to_dict()["words"]
        for i in (0, 2):
            self.assertTrue(words[i]["check_points"])
            self.assertEqual(words[i]["alternative"], first.words[i]["text"])
        self.assertNotIn("check_points", words[1])

    def test_keep_letters_punctuation_splits_canonical_order_and_repairs(self):
        first = self.line("שֶׁל, גַן")
        first.words[0]["check_points"] = True
        for other in ("שָׁר, גַן", "שָׁל. גַן", "שָׁל,גַן", "שֶׁל, גַן"):
            view = self.line(other)
            self.assertIs(_vote_points(first, view, view), first)
        edited = first._replace(text="שֶׁל גַן")
        view = self.line("שָׁל, גַן")
        self.assertIs(_vote_points(edited, view, view), edited)
