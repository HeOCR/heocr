"""Confirm a printed list marker on its own row without synthesizing missing numbers."""

import unittest
from unittest.mock import Mock

from heocr.contract import Document
from heocr.ocr.admin_marks import review
from heocr.ocr.crnn import LineReading
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrUnavailable, OcrWord
from tests.synth.list_gaps import inventory


class ListGapTest(unittest.TestCase):
    def check_page(self, page, marker="(8)", *, vote=None, confidence=92, unavailable=False, lang="eng"):
        block, sources, image = page
        doc = Document("0" * 64, 1, "png", "fixture")
        doc._crnn = Mock()
        doc._crnn.read_many.return_value = [LineReading(marker)]
        numbers = Mock(lang=lang)
        word = OcrWord(vote or marker, [20, 20, 76, 60], confidence)
        numbers.recognize_line_batch.return_value = [OcrResult([OcrLine(word.text, word.bbox, words=[word])])]
        if unavailable:
            numbers.recognize_line_batch.side_effect = OcrUnavailable("offline")
        engine = Mock()
        outcome = review(doc, engine, [block], sources, image, 1, 0, numbers=numbers)
        engine.recognize_line_batch.assert_not_called()
        return outcome, numbers.recognize_line_batch

    def test_symbol_between_aligned_markers(self):
        page = inventory()
        block = page[0]
        line = block.lines[1]
        line._word_source = line.text
        line.words = [{"start": 0, "end": 1}, {"start": 2, "end": 6}]
        self.assertEqual(self.check_page(page)[0], (1, 2))
        self.assertEqual(block.text, "(7) לוחות\n(8) סלים\n(9) חבלים")
        self.assertEqual(line.words, [{"start": 4, "end": 8}])
        self.assertEqual(line.number_boxes, [{"text": "8", "start": 1, "end": 2, "bbox": [300, 80, 328, 100]}])
        self.assertEqual(block.repairs, [{"rule": "ocr_admin_marks", "from": "₪", "to": "(8)", "count": 1}])

    def test_detached_column_missing_one_row(self):
        page = inventory(markers=("9.", "", "11."), detached=True)
        self.assertEqual(self.check_page(page, "10.")[0], (1, 3))
        self.assertEqual(page[0].text, "9.\nלוחות\n10. סלים\n11.\nחבלים")

    def test_sequence_cannot_supply_or_override_evidence(self):
        for kwargs in (dict(vote="(6)"), dict(marker="(6)"), dict(marker="8."), dict(confidence=48),
                       dict(unavailable=True), dict(lang="other")):
            with self.subTest(kwargs=kwargs):
                page = inventory()
                before = page[0].text
                self.assertEqual(self.check_page(page, **kwargs)[0], (0, 0))
                self.assertEqual(page[0].text, before)
                self.assertFalse(page[0].repairs)

    def test_no_request_for_unrelated_or_already_numbered_rows(self):
        for opts in (dict(markers=("(7)", "(8)", "(9)")), dict(markers=("(7)", "10", "(9)")),
                     dict(markers=("(7)", "₪", "9.")), dict(markers=("(7)", "₪", "(10)")),
                     dict(ink=False), dict(drift=24), dict(markers=("(7)", "(8)", "(9)"), detached=True)):
            with self.subTest(opts=opts):
                result, calls = self.check_page(inventory(**opts))
                self.assertEqual(result, (0, 0))
                calls.assert_not_called()

    def test_table_or_occupied_margin(self):
        page = inventory()
        page[0].kind = "table"
        self.check_page(page)[1].assert_not_called()
        page = inventory(markers=("(7)", "", "(9)"))
        page[1][999] = OcrLine("8", [302, 80, 324, 100])
        self.check_page(page)[1].assert_not_called()
