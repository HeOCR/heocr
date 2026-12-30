"""Synthetic marked content with boundary whitespace omitted by the text layer."""
import unittest

from heocr.pdf.actual_text import restore
from heocr.pdf.lines import Atom, BuiltLine


def marked(declaration, shown, visual=None):
    visual = declaration.rstrip(" ")[::-1] if visual is None else visual
    atoms = [Atom(c, x, 0, x + 1, 1, 1, x, run=(1, 2), actual_text=declaration)
             for x, c in enumerate(visual)]
    return BuiltLine(shown, [0, 0, len(atoms), 1], "rtl", atoms)


class MarkedSpace(unittest.TestCase):
    def test_omitted_edge_space_and_adjacent_punctuation(self):
        line = marked("מדריך הגינה 4916, ", "עץ מדריך הגינה 6194,אביב")
        self.assertEqual(restore(line), "עץ מדריך הגינה 4916,אביב")

    def test_an_integer_alone_or_a_partial_match_is_not_proof(self):
        for declaration, text in [
            ("מדריך הגינה 4916, ", "מדריך הגינה 4916,אביב"),
            ("מדריך הגינה 4916, ", "מדריך החורף 6194,אביב"),
            ("מדריך הגינה 4916, ", "מדריך הגינה 6194,5"),
            ("מדריך הגינה 4916, ", "מדריך הגינה 6194, אביב 12.5.2020"),
            ("מדריך הגינה 4916, ", "מדריך הגינה 6194, Spring"),
            ("מדריך הגינה 4916, ", "מדריך הגינה 6194, 6194,"),
            ("מדריך הגינה 03-4916, ", "מדריך הגינה 03-6194,"),
            ("מדריך הגינה 8.4.2019, ", "מדריך הגינה 8.4.9102,"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(restore(marked(declaration, text)), text)
        text = "מדריך הגינה 6194,אביב"
        self.assertEqual(restore(marked("מדריך הגינה 4916, ", text, "6194, הגינה מדריך")), text)
