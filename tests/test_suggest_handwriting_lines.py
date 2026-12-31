"""Only invented input strings. Suggestions do not require local model files."""

import unittest

from heocr.handwriting_adaptation import suggest_lines


class SuggestLinesTests(unittest.TestCase):
    def test_first_offer_and_continuation_use_original_indices(self):
        readings = ["אב", "אב", "גדה", "ו", "זח", "ט", "ג"]
        first = suggest_lines(iter(readings), limit=2)
        self.assertEqual(first, (2, 0))
        self.assertEqual(suggest_lines(readings), (2, 0, 4, 3, 5))
        self.assertEqual(suggest_lines(readings, offered=first, limit=3), (4, 3, 5))
        self.assertEqual(readings, ["אב", "אב", "גדה", "ו", "זח", "ט", "ג"])

    def test_finals_digits_and_marks_are_distinct(self):
        readings = ["כ מ נ פ צ", "ךםןףץ", "5.6!?", "מ מ מ מ מ", "כמנפצ"]
        self.assertEqual(suggest_lines(readings, offered=[0], limit=2), (1, 2))

    def test_prefers_rarer_characters_after_coverage(self):
        readings = ["א", "ב", "א", "א", "ב"]
        self.assertEqual(suggest_lines(readings, offered=[2, 3, 4, 4]), (1, 0))

    def test_whitespace_and_no_information_preserve_ties(self):
        self.assertEqual(suggest_lines(["", "  ", "\t"]), (0, 1, 2))
        self.assertEqual(suggest_lines(["א א א", "אב", "א\tב"]), (1, 2, 0))
        self.assertEqual(suggest_lines([]), ())
        self.assertEqual(suggest_lines(["אב"], limit=0), ())
        self.assertEqual(suggest_lines(["אב"], offered=[0]), ())

    def test_invalid_inputs(self):
        for bad in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                suggest_lines(["א"], limit=bad)
        for bad in (-1, 1, False):
            with self.assertRaises(ValueError):
                suggest_lines(["א"], offered=[bad])
        for bad in ("אב", ["א", None]):
            with self.assertRaises(TypeError):
                suggest_lines(bad)
