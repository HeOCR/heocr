"""Synthetic CTC streams. No weights, downloads or reading of real documents."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image

from heocr.ocr.crnn import CrnnReader, marks_onto
from heocr.ocr.isolated_marks import V2, recover


class IsolatedMarks(unittest.TestCase):
    def setUp(self):
        self.crop = Image.new("L", (160, 48), 255)
        self.alphabet = tuple("גליםבתרו א,.ִֵַָֹּ")
        self.reader = object.__new__(CrnnReader)
        self.reader.alphabet = self.alphabet
        self.reader.sha256 = V2
        self.reader.convention = "modern"
        self.reader._cantillation_router = None
        self.reader.read_many = Mock(return_value=[SimpleNamespace(text="גַלִים", confidence=.99)])

    def frames(self, visual="תיב םילג", weak="ַ", probability=.1):
        # Visual letters from left to right. A blank beats the vowel just before gimel.
        a = np.full((len(visual) * 3, len(self.alphabet) + 1), -80.)
        a[:, 0] = 0.
        for i, ch in enumerate(visual):
            a[3 * i + 2, 0] = -80.
            a[3 * i + 2, 1 + self.alphabet.index(ch)] = 0.
            if ch == "ג":
                a[3 * i + 1, 0] = np.log(1. - probability)
                a[3 * i + 1, 1 + self.alphabet.index(weak)] = np.log(probability)
        return a

    def reread(self, text="גלים בית", **kwargs):
        return recover(self.reader, self.crop, self.frames(**kwargs), text, lambda n: {})

    def test_add_only_the_supported_mark(self):
        self.assertEqual(self.reread("גלים  בית."), "גַלים  בית.")
        image, = self.reader.read_many.call_args.args[0]
        self.assertEqual(image.height, self.crop.height)
        self.assertLess(image.width, self.crop.width)

    def test_line_without_support_never_retries(self):
        self.assertEqual(self.reread(probability=.01), "גלים בית")
        self.reader.read_many.assert_not_called()

    def test_existing_mark_survives_disagreement(self):
        self.assertEqual(self.reread("גָלים בית"), "גָלים בית")

    def test_require_word_evidence(self):
        for text, confidence in (("גַלִים", .8), ("גַלים", .99), ("גַלִיל", .99), ("גַלִ ים", .99)):
            with self.subTest(text=text, confidence=confidence):
                self.reader.read_many.return_value = [SimpleNamespace(text=text, confidence=confidence)]
                self.assertEqual(self.reread(), "גלים בית")

    def test_skip_ambiguous_boundaries_and_figures(self):
        for text in ("גלים בית 5", "גלים ב ית", "גלים בת", "גַלים בֵית", "גלים"):
            with self.subTest(text=text):
                self.assertEqual(self.reread(text), text)
        self.reader.read_many.assert_not_called()

    def test_no_holam_or_excessive_retries(self):
        self.assertEqual(self.reread(weak="ֹ"), "גלים בית")
        self.assertEqual(self.reread("גלים גלים גלים", visual="םילג םילג םילג"), "גלים גלים גלים")
        self.reader.read_many.assert_not_called()

    def test_automatic_biblical_tag_skips(self):
        self.reader.convention = None
        self.reader._cantillation_router = Mock()
        self.reader._cantillation_router.classify.return_value = "biblical"
        self.assertEqual(self.reread(), "גלים בית")
        self.reader.read_many.assert_not_called()

    def test_reader_pin_and_counts(self):
        self.reader.frames_many = Mock(return_value=[self.frames()])
        for sha, expected, n in ((V2, "גַלים בית", 1), ("0" * 64, "גלים בית", 0)):
            self.reader.sha256 = sha
            out, counts = marks_onto(self.reader, [self.crop], ["גלים בית"])
            self.assertEqual(out, [expected])
            self.assertEqual(counts["marks_added"], n)

    def test_two_words_keep_their_original_positions(self):
        self.assertEqual(self.reread("גלים גלים.", visual="םילג םילג"), "גַלים גַלים.")
        self.assertEqual(self.reader.read_many.call_count, 2)

    def test_pointing_prior_never_supplies_confirmation(self):
        self.reader.frames_many = Mock(return_value=[self.frames()])
        self.reader.pointing_prior = object()
        out, _ = marks_onto(self.reader, [self.crop], ["גלים בית"])
        self.assertEqual(out, ["גלים בית"])
        self.reader.read_many.assert_not_called()

    def test_one_vowel_already_present(self):
        self.assertEqual(self.reread("גלִים בית"), "גַלִים בית")


if __name__ == "__main__":
    unittest.main()
