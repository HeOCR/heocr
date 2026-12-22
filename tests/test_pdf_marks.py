"""Niqqud and cantillation in a text layer: marks on their letter, and marks in slots of their own.

Some OCR layers (Internet Archive's, for one) give every character of a word, its marks included, an equal
share of the word's box, so a mark sits beside its letter instead of on it. The text is invented.
"""

import unicodedata
import unittest
from unittest import mock

import heocr
from heocr.pdf.lines import Atom, logical_text
from heocr.pdf.reader import _attach_marks
from tests.synth.pdf import PdfPage, lines_block, make_pdf

POINTED = ["שָׁלוֹם לָכֶם חֲבֵרִים", "בְּרֵאשִׁית הָיָה דָּבָר"]


def read(**page) -> list[str]:
    """The page's lines, in canonical order: marks of different classes on one letter may come in either order."""
    text = heocr.extract(make_pdf([PdfPage(lines=lines_block(POINTED), **page)]), ocr=False).text
    return [unicodedata.normalize("NFD", line) for line in text.splitlines()]


EXPECTED = [unicodedata.normalize("NFD", line) for line in POINTED]


class MarksTest(unittest.TestCase):
    def test_marks_on_their_letter(self) -> None:
        self.assertEqual(read(), EXPECTED)

    def test_marks_in_slots_of_their_own_join_the_letter_before_them(self) -> None:
        # Each mark beside its letter: it joins the letter before it in the stream, and the slot it
        # took is not a gap between words.
        self.assertEqual(read(mark_slots=True), EXPECTED)

    def test_a_mark_joins_the_letter_whose_glyph_it_is_part_of(self) -> None:
        # One glyph for a letter and its marks is cut into equal slots, and the stream has another letter between
        # them: "עוֹלָם" as Chrome prints it (vav, ayin, holam), "רֵאשִׁ" with two marks, and "קָמ" with the mark first.
        cases = {
            "עוֹלָם": [("ו", 20.6, 21.2), ("ע", 22.1, 28.4), ("\u05b9", 20.0, 20.6), ("ל", 16.2, 18.5), ("\u05b8", 13.9, 16.2), ("ם", 6.4, 13.5)],
            "אשִׁית": [("ש", 30.2, 32.6), ("א", 33.1, 39.9), ("\u05c1", 25.4, 27.8), ("\u05b4", 27.8, 30.2), ("י", 21.7, 24.7), ("ת", 14.0, 21.7)],
            "טמָ": [("ט", 19.5, 26.6), ("\u05b8", 12.4, 15.4), ("מ", 9.4, 12.4)],
        }
        for word, stream in cases.items():
            with self.subTest(word=word):
                atoms = [Atom(ch, x0, 10.0, x1, 24.0, 12.0, i) for i, (ch, x0, x1) in enumerate(stream)]
                letters = [a for a in atoms if not unicodedata.combining(a.text)]
                _attach_marks(letters, [a for a in atoms if unicodedata.combining(a.text)])
                text = "".join(a.text for a in sorted(letters, key=lambda a: -a.x0))
                self.assertEqual(unicodedata.normalize("NFD", text), unicodedata.normalize("NFD", word))

    def test_low_boxes_of_pointed_letters_do_not_split_a_word(self) -> None:
        # "מְנֻ" of 12 points in boxes of 6.4, one point apart, and a real gap before the next word.
        atoms = [Atom("טוֹ", 20.0, 10.0, 25.0, 16.4, 12.0, 0, column_em=12.0),
                 Atom("נֻ", 28.5, 10.0, 32.5, 16.4, 12.0, 2, column_em=12.0), Atom("מְ", 33.5, 10.0, 39.5, 16.4, 12.0, 1, column_em=12.0)]
        self.assertEqual(logical_text(atoms)[0], "מְנֻ טוֹ")
        # A verse number of 8 points keeps its narrower space, 1.5 points, before a pointed word of 12.
        verse = [Atom("נֻ", 28.5, 10.0, 32.5, 16.4, 12.0, 2, column_em=12.0), Atom("ב", 34.0, 10.0, 38.0, 18.0, 8.0, 0)]
        self.assertEqual(logical_text(verse)[0], "ב נֻ")

    def test_without_stream_order_the_slots_split_the_words(self) -> None:
        with mock.patch("heocr.pdf.reader.MARK_SPLIT_STREAM_ORDER", False):
            lines = read(mark_slots=True)
        self.assertNotEqual(lines, EXPECTED)
        self.assertGreater(sum(len(line.split()) for line in lines), sum(len(line.split()) for line in POINTED))


if __name__ == "__main__":
    unittest.main()
