"""A second reading of a tiny heading needs both pixel and text agreement."""

from io import BytesIO
import unittest
from unittest.mock import Mock, patch

import heocr
from heocr.contract import Block, Line
from heocr.models import LINE_READER
from heocr.ocr.crnn import LineReading
from heocr.ocr.small_heading import review
from heocr.ocr.tesseract import OcrResult
from tests.synth.small_heading import DRAFT, PRINTED, workshop


def vote(text=PRINTED, confidence=.97):
    return LineReading(text, confidence=confidence)


def inputs(**kwargs):
    page, row = workshop(**kwargs)
    line = Line(row.text, row.bbox)
    block = Block("text", row.text, lines=[line], flags=["crnn_low_confidence"], ocr={"engine": "tesseract"})
    reader = Mock()
    reader.read_many.return_value = [vote(), vote()]
    return page, block, {id(line): row}, reader


class SmallHeadingTest(unittest.TestCase):
    def test_distinct_views_one_batch_and_audited_once(self):
        page, block, sources, reader = inputs()
        self.assertEqual(review(page, [block], sources, reader), 0)
        self.assertEqual(block.text, PRINTED)
        self.assertEqual(block.lines[0].text, PRINTED)
        self.assertEqual(block.repairs, [{"rule": "ocr_small_heading", "from": DRAFT, "to": PRINTED, "count": 1}])
        self.assertIsNone(review(page, [block], sources, reader))
        reader.read_many.assert_called_once()
        a, b = reader.read_many.call_args.args[0]
        self.assertNotEqual(a.size, b.size)

    def test_weak_internal_guess_needs_ink_on_both_sides_and_audit(self):
        page, block, sources, reader = inputs(numeric=True)
        line = block.lines[0]
        line._scan_digits = (("47", 38, [253, 61, 271, 95]),)
        old = line.text
        delta = review(page, [block], sources, reader)
        self.assertEqual(delta, len(PRINTED.replace(" ", "")) - len(old.replace(" ", "")))
        self.assertEqual(line.text, PRINTED)
        self.assertEqual(block.repairs[0]["from"], old)
        self.assertEqual(line._scan_digits, ())

    def test_only_one_batch_if_the_first_retry_fails(self):
        page, first, sources, reader = inputs()
        _, second, other, _ = inputs()
        reader.read_many.return_value = [None, None]
        self.assertIsNone(review(page, [first, second], sources | other, reader))
        reader.read_many.assert_called_once()

    def test_protect_separate_or_supported_numbers(self):
        for case in ("separate", "confident", "located", "reread", "verified"):
            with self.subTest(case=case):
                page, block, sources, reader = inputs(separate=case == "separate", numeric=True)
                line = block.lines[0]
                row = sources[id(line)]
                if case == "confident":
                    row.words[4].confidence = 55
                elif case == "located":
                    line.number_boxes = [{"start": 15, "end": 17}]
                elif case == "reread":
                    row.numbers_replaced = 1
                elif case == "verified":
                    line._scan_verified = True
                self.assertIsNone(review(page, [block], sources, reader))
                self.assertIn("47", block.text)
                reader.read_many.assert_not_called()

    def test_ambiguous_readings_do_not_replace_the_page_text(self):
        for pair in ([vote(), None], [vote(), vote(confidence=.8)], [vote(), vote("מועד, סדנה אחרת")],
                     [vote("היום, סדנה יצירה")] * 2, [vote("מועד, סדנה של יצירה")] * 2,
                     [vote("מועד, סדנה 2035")] * 2, [vote("מועד סדנה יצירה")] * 2):
            with self.subTest(pair=pair):
                page, block, sources, reader = inputs()
                reader.read_many.return_value = pair
                self.assertIsNone(review(page, [block], sources, reader))
                self.assertEqual(block.text, DRAFT)
                self.assertFalse(block.repairs)

    def test_skip_ordinary_or_protected_text(self):
        for case in ("tall", "accepted", "late", "low", "different", "confident", "annotated", "overlap"):
            with self.subTest(case=case):
                page, block, sources, reader = inputs(tall=case == "tall")
                line = block.lines[0]
                row = sources[id(line)]
                blocks = [block]
                if case == "accepted":
                    block.flags.clear()
                elif case == "late":
                    blocks = [Block("table"), Block("table"), block]
                elif case == "low":
                    page = page.crop((0, 0, 800, 400))
                elif case == "different":
                    row.words[1].text = "חדש"
                elif case == "confident":
                    row.words[2].confidence = 91
                elif case == "annotated":
                    line.words = [{"start": 0, "end": 5}]
                elif case == "overlap":
                    row.words[2].bbox[2] = 408
                self.assertIsNone(review(page, blocks, sources, reader))
                reader.read_many.assert_not_called()

    def test_scan_switch_and_coverage(self):
        for enabled in (True, False):
            page, row = workshop()
            buf = BytesIO()
            page.save(buf, "PNG", dpi=(192, 192))
            engine = Mock(lang="heocr_modern_measured", route=None, version="fixture", psm=3)
            engine.recognize.return_value = OcrResult([row])
            reader = Mock(sha256=LINE_READER.sha256, alphabet=tuple(row.text), version="fixture", settles_words=False)
            reader.read_many.side_effect = [[None], [vote(), vote()]]
            with (patch("heocr.pdf.reader.engine_for", return_value=engine),
                  patch("heocr.ocr.crnn.line_reader_for", return_value=reader),
                  patch("heocr.pdf.reader._taken_by_camera", return_value=False),
                  patch("heocr.pdf.reader.short_for_ink", return_value=(False, 0))):
                doc = heocr.extract(buf.getvalue(), repairs=enabled, check_numbers=False,
                                    ocr_try_turns=False, ocr_recover_lines=False)
            self.assertEqual(doc.text.strip(), PRINTED if enabled else DRAFT)
            self.assertEqual(doc.pages[0].signals.get("ocr_small_heading", 0), int(enabled))
            self.assertEqual(reader.read_many.call_count, 2 if enabled else 1)
            self.assertEqual(doc.pages[0].coverage["chars_ocr"], sum(not c.isspace() for c in doc.text))
            self.assertEqual(heocr.validate(doc.to_dict()), [])
