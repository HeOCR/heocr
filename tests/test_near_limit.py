"""A modern reader just under its own limit, on a line Tesseract is unsure of too, gives the text (``heocr.ocr.crnn.NEAR_LIMIT``)."""

from __future__ import annotations

import math
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from PIL import Image

from heocr import models
from heocr.contract import Block
from heocr.ocr import crnn
from heocr.ocr.tesseract import OcrLine, OcrWord
from tests.test_crnn_cells import RUNTIME, FakeSession, reader_with


def logit(confidence: float) -> float:
    """The logit of one class of three that puts ``confidence`` on it."""
    return math.log(2 * confidence / (1 - confidence))


@unittest.skipUnless(RUNTIME, "needs the optional heocr[crnn] runtime (numpy, onnxruntime)")
class NearLimitTest(unittest.TestCase):
    IMAGE = Image.new("L", (200, 60), 255)

    def reader(self, confidence, limit="0.93", ours=True):
        with tempfile.TemporaryDirectory() as directory:
            reader = reader_with(FakeSession(32, metadata={"heocr.crnn.min_confidence": limit}, logit=logit(confidence)), directory)
        if ours:
            patched = mock.patch.object(models, "LINE_READER", SimpleNamespace(sha256=reader.sha256))
            patched.start()
            self.addCleanup(patched.stop)
        return reader

    def cell(self, reader, sure, text="בב"):
        words = [OcrWord(text, [10, 10, 60, 30], sure)] if sure is not None else []
        doc = SimpleNamespace(_crnn=reader, options={}, _deadline=None)
        found = crnn.reread_lines(doc, self.IMAGE, [OcrLine(text, [10, 10, 60, 30], [word.confidence for word in words], words=words)])
        return found and found[0].text

    def test_the_reader_has_the_line_only_where_tesseract_is_unsure_too(self) -> None:
        reader = self.reader(0.90)
        self.assertEqual(self.cell(reader, 40.0), "א")
        self.assertIsNone(self.cell(reader, 70.0))
        self.assertIsNone(self.cell(reader, 95.0))
        self.assertIsNone(self.cell(reader, None))  # nothing says how sure Tesseract was

    def test_a_reader_far_under_its_limit_is_not_heard(self) -> None:
        self.assertIsNone(self.cell(self.reader(0.80), 40.0))

    def test_a_reader_over_its_limit_is_heard_however_sure_tesseract_is(self) -> None:
        self.assertEqual(self.cell(self.reader(0.95), 95.0), "א")

    def test_the_table_reader_has_the_same_rule(self) -> None:
        reader = self.reader(0.90, ours=False)
        with mock.patch.object(models, "TABLE_LINE_READER", SimpleNamespace(sha256=reader.sha256)):
            self.assertEqual(self.cell(reader, 40.0), "א")

    def test_other_readers_keep_their_limit(self) -> None:
        self.assertIsNone(self.cell(self.reader(0.90, ours=False), 40.0))

    def test_a_reader_with_a_lower_limit_keeps_it(self) -> None:
        self.assertEqual(crnn._near_limit(self.reader(0.90, limit="0.8")), {})

    def test_alone_the_reader_still_refuses_a_line_under_its_limit(self) -> None:
        self.assertIsNone(self.reader(0.90).recognize(self.IMAGE))

    def page_line(self, confidence, sure):
        line = SimpleNamespace(text="בב", bbox=[10, 10, 60, 30], _words=[("בב", sure)], _inserted=False, _scan_digits=(), words=None)
        block = Block("text", "בב", lines=[line], flags=[], source="ocr", bbox=[10, 10, 60, 30])
        doc = SimpleNamespace(_crnn=self.reader(confidence), options={}, _deadline=None, _pointed_probe=None)
        with mock.patch.object(crnn, "_pointed_plan", return_value=None):
            crnn.read_page_lines(doc, [block], self.IMAGE, 1.0)
        return block

    def test_a_page_line_follows_the_rule_and_the_block_says_it_was_doubtful(self) -> None:
        taken, kept, sure = self.page_line(0.90, 40.0), self.page_line(0.90, 90.0), self.page_line(0.95, 40.0)
        self.assertEqual((taken.text, kept.text, sure.text), ("א", "בב", "א"))
        self.assertIn("crnn_low_confidence_lines", taken.flags)
        self.assertIn("crnn_low_confidence", kept.flags)
        self.assertNotIn("crnn_low_confidence_lines", sure.flags)


if __name__ == "__main__":
    unittest.main()
