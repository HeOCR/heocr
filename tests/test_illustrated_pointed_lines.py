"""A picture beside the text leaves a line-sized piece with no words in the first pass."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from heocr.ocr import crnn
from heocr.ocr.pieces import Piece
from heocr.ocr.tesseract import OcrLine


class IllustratedPointedLines(unittest.TestCase):
    def setUp(self):
        self.doc = SimpleNamespace(options={"ocr": {"pointed_reader": "fullypointed"},
                                            "crnn": {"pointed_letters": "arbitrate"}},
                                   _pointed_pass=True, _deadline=None)
        self.gray = Image.new("L", (240, 200), 255)
        self.pieces = [Piece((120, y), 160, 32, 0) for y in (50, 90, 130)]
        self.read = [(OcrLine("עָנָן לָבָן", self.pieces[i].bbox()), i) for i in (0, 2)]
        self.reader = Mock(pointing_prior=None)
        self.answer = crnn.LineReading("בַּיִת קָטָן", confidence=0.97)
        self.reader.read_many.return_value = [self.answer]

    def run_page(self, signal=True):
        before = [line.text for line, _ in self.read]
        with patch.object(crnn, "pointed_page", return_value=(before, {"lines": len(before)} if signal else None)), \
                patch.object(crnn, "_fullypointed_reader", return_value=self.reader):
            return crnn.pointed_pieces(self.doc, self.gray, self.pieces, self.read)

    def test_adds_only_the_empty_piece_in_order(self):
        out, signal = self.run_page()
        self.assertEqual([i for _, i in out], [0, 1, 2])
        self.assertEqual(out[::2], self.read)
        self.assertEqual(signal["lines_recovered"], 1)
        mid = out[1][0]
        self.assertEqual(mid.text, self.answer.text)
        self.assertEqual(mid.bbox, self.pieces[1].bbox())
        self.assertEqual(mid.confidences, [97, 97])
        right, left = mid.words
        self.assertLess(left.bbox[2], right.bbox[0])
        self.assertAlmostEqual(left.bbox[0], mid.bbox[0])
        self.assertEqual(right.bbox[2], mid.bbox[2])
        self.assertEqual(len(self.reader.read_many.call_args.args[0]), 1)

    def test_skip_weak_unmarked_and_mixed_readings(self):
        for result in (None, self.answer._replace(confidence=None), self.answer._replace(confidence=0.94),
                       *(self.answer._replace(text=t) for t in ("בַּיִת", "בית קטן", "בַּיִת קָטָן 5", "בַּיִת קָטָן abc"))):
            with self.subTest(result=result):
                self.reader.read_many.return_value = [result]
                self.assertEqual(self.run_page(), (self.read, {"lines": 2}))

    def test_keep_existing_line_even_when_bare_and_overlapping(self):
        self.pieces.append(Piece((115, 91), 105, 30, 0))
        self.read.append((OcrLine("יש כאן טקסט", self.pieces[-1].bbox()), 3))
        self.assertEqual(self.run_page()[0], self.read)
        self.reader.read_many.assert_not_called()

    def test_skip_second_column_on_same_row(self):
        self.pieces.append(Piece((18, 90), 30, 30, 0))
        self.read.append((OcrLine("שִׁיר", self.pieces[-1].bbox()), 3))
        self.assertEqual(self.run_page()[0], self.read)
        self.reader.read_many.assert_not_called()

    def test_skip_margin_art_and_gaps_without_two_marked_neighbours(self):
        good = self.pieces[1]
        for bad in (Piece((35, 90), 60, 32, 0), Piece((120, 90), 150, 12, 0),
                    Piece((120, 90), 160, 32, 0.5), Piece((120, 172), 160, 32, 0)):
            self.pieces[1] = bad
            self.assertEqual(self.run_page()[0], self.read)
        self.pieces[1] = good
        self.read[0][0].text = "בלי ניקוד"
        self.assertEqual(self.run_page()[0], self.read)
        self.reader.read_many.assert_not_called()

    def test_respect_page_probe_reader_and_keep_mode(self):
        self.assertEqual(self.run_page(False), (self.read, None))
        self.reader.pointing_prior = object()
        self.assertEqual(self.run_page()[0], self.read)
        self.reader.pointing_prior = None
        self.doc.options["crnn"]["pointed_letters"] = "keep"
        self.assertEqual(self.run_page()[0], self.read)
        self.doc.options["crnn"]["pointed_letters"] = "arbitrate"
        self.doc.options["ocr"] = {}
        self.assertEqual(self.run_page()[0], self.read)
        self.reader.read_many.assert_not_called()
