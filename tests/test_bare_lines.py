"""Faint type that Tesseract's layout breaks apart: a cut with no line found is read as one bare line (heocr.ocr.pieces.read), and a
page reading whose rows stand on end gives way to the reading by pieces (heocr.pdf.reader._on_end). A scripted reader; no Tesseract."""

import unittest

from PIL import Image

from heocr.contract import Block, Line
from heocr.ocr import pieces
from heocr.ocr.pieces import Piece
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
from heocr.pdf import reader


def result(*texts):
    words = [OcrWord(text, [10 * i, 0, 10 * i + 8, 10], 50.0) for i, text in enumerate(texts)]
    return OcrResult([OcrLine(" ".join(texts), [0, 0, 100, 10], [50.0] * len(texts), ("1", "1"), words)] if words else [])


class Scripted:
    """Reads the n-th piece of a page as ``laid_out[n]`` with a line looked for, as ``bare[n]`` told it is one line."""

    def __init__(self, laid_out, bare):
        self.laid_out, self.bare, self.calls = laid_out, bare, []

    def recognize_batch(self, images, dpi, *, psm):
        numbers = [image.getpixel((0, 0)) for image in images]  # each cut is filled with its piece's number
        self.calls.append((psm, dpi, numbers))
        script = self.laid_out if psm == 7 else self.bare
        return [result(*script[n]) for n in numbers]


class BareLineTest(unittest.TestCase):
    def read(self, laid_out, bare, **options):
        found = [Piece((50, 20 + 40 * n), 80, 20, 0.0) for n in range(len(laid_out))]
        page = Image.new("L", (100, 40 * len(laid_out)), 0)
        for n in range(len(laid_out)):
            page.paste(n, (0, 40 * n, 100, 40 * n + 40))
        engine = Scripted(laid_out, bare)
        return engine, pieces.read(engine, page, found, 300, **options)

    def test_a_cut_with_no_line_found_is_read_as_one_line_at_twice_the_resolution(self):
        engine, lines = self.read([(), ("שלום", "לכם"), ()], [(), (), ("עלה", "עלה", "שמואל")])
        self.assertEqual([(line.text, n) for line, n in lines], [("שלום לכם", 1), ("עלה עלה שמואל", 2)])
        self.assertEqual(engine.calls, [(7, 300, [0, 1, 2]), (13, 600, [0, 2])])

    def test_a_line_with_no_word_is_counted_when_it_was_read_again(self):
        """Else the count is at its end while faint lines are still read."""
        heard = []
        self.read([(), ("שלום",), (), ("לכם",)], [()] * 4, progress=heard.append)
        self.assertEqual(heard, [2, 4])

    def test_specks_that_give_a_word_or_two_are_left_out(self):
        _, lines = self.read([(), ()], [("שם",), ("סו", "שם")])
        self.assertEqual(lines, [])

    def test_a_page_whose_cuts_all_read_is_read_once(self):
        engine, lines = self.read([("אחת",), ("שתיים",)], [])
        self.assertEqual(len(lines), 2)
        self.assertEqual([psm for psm, _, _ in engine.calls], [7])


class OnEndTest(unittest.TestCase):
    def test_the_share_of_letters_in_rows_standing_on_end(self):
        lying = Line("שורה ארוכה שוכבת", [10, 10, 300, 30])
        standing = Line("אבגד", [10, 10, 30, 400])
        self.assertEqual(reader._on_end([Block("text", lines=[lying])]), 0.0)
        self.assertAlmostEqual(reader._on_end([Block("text", lines=[lying]), Block("text", lines=[standing])]), 4 / 18)
        self.assertEqual(reader._on_end([Block("text", lines=[standing, standing])]), 1.0)
        self.assertEqual(reader._on_end([Block("table"), Block("text", lines=[])]), 0.0)


if __name__ == "__main__":
    unittest.main()
