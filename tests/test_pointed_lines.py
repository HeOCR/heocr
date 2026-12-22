"""Partly pointed prose: on a modern-reader page where the probe found no marks, the lines in which the modern reader saw niqqud
get their marks from the pointed reader (letters never change; the decoding itself in test_constrained_marks)."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from heocr.models import LINE_READER
from heocr.ocr import crnn
from heocr.ocr.crnn import LineReading, pointed_lines

POINTED = object()


def _doc():
    return SimpleNamespace(options={}, flags=[], components={}, _ocr_engines={}, _deadline=None)


def _lines(first, sha=LINE_READER.sha256, here=True, doc=None):
    with patch.object(crnn, "_local_pointed_reader", lambda d: POINTED if here else None):
        return pointed_lines(doc or _doc(), SimpleNamespace(sha256=sha), [t if t is None else LineReading(t) for t in first])


class PointedLinesTest(unittest.TestCase):
    def test_only_lines_with_marks(self):
        self.assertEqual(_lines(["בַית ספר", "שלום לכם"]), (POINTED, [0]))

    def test_a_partly_pointed_page_reads_every_line(self):
        self.assertEqual(_lines(["בַית", "סֵפר", "גַן", "שלום", None]), (POINTED, [0, 1, 2, 3]))

    def test_nothing_without_marks_the_model_or_the_modern_reader(self):
        self.assertIsNone(_lines(["שלום לכם"]))
        self.assertIsNone(_lines(["בַית"], here=False))
        self.assertIsNone(_lines(["בַית"], sha="0" * 64))

    def test_option_turns_it_off(self):
        doc = _doc()
        doc.options["crnn"] = {"pointed_lines": False}
        self.assertIsNone(_lines(["בַית"], doc=doc))


if __name__ == "__main__":
    unittest.main()
