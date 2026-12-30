"""Invented readings on an image-only page. No OCR, downloads or local models."""

import unittest
from unittest.mock import Mock, patch

from PIL import Image

from heocr import handwriting_page as hw
from heocr.contract import Block, Cell, Document, Page, Unread


class ManuscriptRetry(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("L", (400, 600), 255)
        self.auto = {"routed": False, "print_confidence": 49.9}
        self.page = Page(2, 400, 600, "T5", "ocr", {"hw_page_auto": self.auto})
        self.blocks = [Block("text", text="printed words", page=2, ocr={"mean_confidence": 49.9})]
        self.doc = Document("0" * 64, 1, "png", "image", pages=[self.page], blocks=self.blocks)
        segmenter = Mock(name="segmenter", sha256=None)
        segmenter.name, segmenter.version = "kraken-own", None
        self.line = hw.TextLine(((10, 20), (100, 20)), ((10, 10), (100, 10), (100, 20), (10, 20)))
        segmenter.segment.return_value = [self.line] * 12
        segmenter.crop.return_value = self.image
        model = Mock(spec=["read"])
        model.read.return_value = ("שלום עולם", .85)
        self.reader = hw.HandwritingPageReader(hw.HandwritingPageConfig(
            "kraken-own", mode="guarded", segmenter_model="local.onnx", segmenter_sha256="0" * 64),
            segmenter=segmenter, reader=model)
        self.doc._hw_manuscript = self.reader

    def attempt(self, geometry=1.5):
        gate = {"gate": geometry}
        hw.retry_manuscript(self.doc, self.image, self.image, 1, (0, 0, 0), ({}, []), 0, gate, gate)

    def test_exact_thresholds(self):
        self.assertTrue(hw._retry_enough(12, 70, 100))
        self.assertFalse(hw._retry_enough(12, 69, 100))
        self.assertFalse(hw._retry_enough(11, 100, 100))
        self.assertFalse(hw._retry_enough(12, 0, 0))
        reading = hw.PageReading(lines_detected=5, lines=[
            hw.LineReading(self.line, "abc", 1), hw.LineReading(self.line, "abcd", .85),
            hw.LineReading(self.line, "e" * 80, .849)])
        self.assertEqual(hw._confidence_votes(reading), (1, 4, 80))

    def test_keep_protected_readings(self):
        for key, value in (("print_confidence", 50), ("print_confidence", None), ("veto", "code"),
                           ("veto", "print"), ("veto", "code_check_unavailable")):
            with self.subTest(key=key, value=value), patch.dict(self.auto, {key: value}):
                self.assertIsNone(hw._retry_reason(self.page, self.blocks, 1.9))
        self.attempt(None)
        self.page.signals["form_registration"] = {}
        self.attempt()
        del self.page.signals["form_registration"]
        self.page.page_class = "T4"
        self.attempt()
        self.page.page_class = "T5"
        self.auto["routed"] = True
        self.attempt()
        self.reader.segmenter.segment.assert_not_called()
        self.assertEqual(self.doc.unread, [])

    def test_empty_table_only(self):
        table = Block("table", cells=[[Cell("")]])
        self.assertIsNone(hw._retry_reason(self.page, [table], 2))
        self.page.flags.append("ocr_found_no_text")
        self.assertIsNone(hw._retry_reason(self.page, [table], 1.99))
        self.assertEqual(hw._retry_reason(self.page, [table], 2), "empty_row")
        self.assertIsNone(hw._retry_reason(self.page, [table, *self.blocks], 2))
        self.assertIsNone(hw._retry_reason(self.page, [table, table], 2))
        table.cells[0][0].text = "3"
        self.assertIsNone(hw._retry_reason(self.page, [table], 2))

    def test_keep_numbers_and_ticks_on_success(self):
        self.doc.unread = [Unread("page", why, page=2) for why in
                           ("ocr_found_no_text", "digit_boxes_unsure", "checkbox_state_unsure")]
        self.attempt()
        self.assertEqual(self.doc.pages[0].signals["hw_page_auto"]["retry"], "weak_print")
        self.assertEqual([b.text for b in self.doc.blocks], ["שלום עולם"] * 12)
        self.assertEqual([u.reason for u in self.doc.unread][:2], ["digit_boxes_unsure", "checkbox_state_unsure"])

    def test_stop_as_soon_as_twelve_is_impossible(self):
        for n, calls in ((11, 0), (12, 1), (20, 9)):
            with self.subTest(n=n):
                self.reader.segmenter.segment.return_value = [self.line] * n
                self.reader.reader.read.reset_mock()
                self.reader.reader.read.return_value = ("bad", .99)
                self.attempt()
                self.assertEqual(self.reader.reader.read.call_count, calls)
                self.assertIs(self.doc.pages[0], self.page)
        self.assertEqual(self.doc.unread, [])

    def test_same_trial_is_not_repeated(self):
        self.page.signals["hw_page_manuscript"] = dict(veto="line_confidence", confident_lines=8,
                                                      confident_weight=60, total_weight=100)
        self.attempt(2.3)
        self.reader.segmenter.segment.assert_not_called()
        self.assertEqual(len(self.doc.unread), 1)
        self.assertIn("--hw-page-mode force", self.doc.unread[0].detail)

    def test_mixed_sheet_notice_keeps_print(self):
        self.auto.update(scores={"forced": .79}, print_confidence=69)
        self.attempt()
        self.assertIs(self.doc.pages[0], self.page)
        self.reader.segmenter.segment.assert_not_called()
        self.assertEqual(self.blocks[0].text, "printed words")
        notice, = self.doc.unread
        self.assertEqual((notice.page, notice.scope, notice.reason), (2, "page", "handwriting_page_uncertain"))
        self.assertIn("--hw-page-path ruled", notice.detail)
        self.assertIn("--hw-page-mode force", notice.detail)

    def test_upper_bound_includes_skipped_lines(self):
        # Losing several long lines can make the share impossible before
        # the count is out of reach. Skips also consume their minimum weight.
        self.reader.segmenter.segment.return_value = [self.line] * 20
        self.reader.reader.read.return_value = ("x" * 64, .84)
        self.attempt()
        self.assertEqual(self.reader.reader.read.call_count, 7)
        self.assertIs(self.doc.pages[0], self.page)
        self.reader.reader.read.reset_mock()
        self.reader.segmenter.segment.return_value = [hw.TextLine((), ())] + [self.line] * 12
        self.reader.reader.read.return_value = ("abcd", .85)
        self.attempt()
        self.assertEqual(self.reader.reader.read.call_count, 12)
        decision = self.doc.pages[0].signals["hw_page_auto"]
        self.assertEqual((decision["confident_weight"], decision["total_weight"]), (48, 52))

    def test_rejected_response_probe_preserves_reading(self):
        self.auto.update(veto="code")
        with patch.object(hw, "_response_ink", return_value=True):
            self.attempt()
        self.reader.segmenter.segment.assert_not_called()
        self.assertEqual(len(self.doc.unread), 1)
        self.assertIs(self.doc.pages[0], self.page)
        self.assertEqual(self.doc.blocks[0].text, "printed words")
        self.assertEqual(self.page.coverage["status"], "partial")

    def test_geometry_rejection_does_not_cancel_print_protection(self):
        # The turn check can settle the manuscript route before a geometry
        # veto prevents reconsider() from writing the print veto to signals.
        self.auto.update(veto="geometry")
        self.blocks.append(Block("text", text="An unscored paragraph", page=2))
        self.assertTrue(hw.print_settles(self.page, self.blocks, self.reader))
        self.attempt()
        self.reader.segmenter.segment.assert_not_called()
        self.assertEqual(len(self.doc.blocks), 2)
        self.assertEqual(self.doc.unread, [])
