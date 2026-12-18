"""Printed quote pairs require evidence at both parentheses on the same scan line."""

from io import BytesIO
import unittest
from unittest.mock import Mock, patch

import heocr
from heocr.contract import Block, Line
from heocr.models import LINE_READER
from heocr.ocr.crnn import LineReading
from heocr.ocr.paired_quotes import review
from heocr.ocr.tesseract import OcrResult
from tests.synth.paired_quotes import caption


def apply(image, row, *, text=None, **kwargs):
    line = Line(text or row.text, row.bbox, **kwargs)
    block = Block("text", line.text, lines=[line], ocr={"engine": "crnn"})
    sources = {id(line): row}
    review([block], sources, image)
    return block


class PairedQuotesTest(unittest.TestCase):
    def test_recover_the_printed_partner_once_with_its_original_codepoint(self):
        for mark in ('"', "״"):
            for pair in (True, False):
                for stop in ("", ".", ","):
                    with self.subTest(mark=mark, pair=pair, stop=stop):
                        image, row = caption(mark=mark, pair=pair, stop=stop)
                        block = apply(image, row)
                        self.assertEqual(block.text, row.text.replace(")", mark + ")"))
                        self.assertEqual(block.text, block.lines[0].text)
                        self.assertEqual(block.repairs, [
                            {"rule": "ocr_paired_quotes", "from": ")", "to": mark + ")", "count": 1},
                        ])
                        self.assertEqual(review([block], {id(block.lines[0]): row}, image), 0)

    def test_one_quote_or_two_low_dots_are_insufficient(self):
        for options in ({"closing": 0}, {"closing": 1}, {"opening": 0}, {"opening": 1}, {"low": True}):
            with self.subTest(options=options):
                block = apply(*caption(**options))
                self.assertFalse(block.repairs)
        image, row = caption()
        for text in ('(משחקי קופסה)', '("משחקי קופסה")', '("משחקי 2026)', '("משחקי קופסה', '("משחקי קופסה) (עוד)'):
            self.assertFalse(apply(image, row, text=text).repairs)
        self.assertFalse(apply(image, row, direction="ltr").repairs)
        self.assertFalse(apply(image, row, _inserted=True).repairs)
        self.assertFalse(apply(image, row, words=[{"start": 0, "end": 2}]).repairs)
        row.words[0].unconfirmed = True
        self.assertFalse(apply(image, row).repairs)

    def test_skip_disputed_layout_and_overlapping_annotations(self):
        image, row = caption()
        self.assertFalse(apply(image, row, number_boxes=[{"start": 0, "end": len(row.text)}]).repairs)
        row.words.reverse()
        self.assertFalse(apply(image, row).repairs)
        image, row = caption()
        row.words[0].bbox[0] = 300
        self.assertFalse(apply(image, row).repairs)
        row.words.pop()
        self.assertFalse(apply(image, row).repairs)

    def test_later_number_and_confidence_offsets_move_with_the_inserted_mark(self):
        image, row = caption(suffix=True)
        start = row.text.index("24")
        number = {"start": start, "end": start + 2, "text": "24", "bbox": row.words[-1].bbox}
        scores = [{"start": 0, "end": row.text.index(" ")}, {"start": start, "end": start + 2}]
        line = apply(image, row, number_boxes=[number], words=scores, _word_source=row.text).lines[0]
        self.assertEqual(line.number_boxes, [{**number, "start": start + 1, "end": start + 3}])
        self.assertEqual(line.words, [scores[0], {"start": start + 1, "end": start + 3}])

    def test_scan_records_the_repair_only_when_enabled_without_extra_reads(self):
        for enabled in (True, False):
            image, row = caption(stop=".")
            buf = BytesIO()
            image.save(buf, "PNG", dpi=(192, 192))
            engine = Mock(lang="heocr_modern_measured", route=None, version="fixture", psm=3)
            engine.recognize.return_value = OcrResult([row])
            reader = Mock(sha256=LINE_READER.sha256, alphabet=tuple(row.text), version="fixture", settles_words=False)
            reader.read_many.return_value = [LineReading(row.text)]
            with (patch("heocr.pdf.reader.engine_for", return_value=engine),
                  patch("heocr.ocr.crnn.line_reader_for", return_value=reader),
                  patch("heocr.pdf.reader._taken_by_camera", return_value=False),
                  patch("heocr.pdf.reader.short_for_ink", return_value=(False, 0))):
                doc = heocr.extract(buf.getvalue(), repairs=enabled, check_numbers=False,
                                    ocr_try_turns=False, ocr_recover_lines=False)
            self.assertEqual(doc.text.strip(), '("משחקי קופסה").' if enabled else row.text)
            self.assertEqual(doc.pages[0].signals.get("ocr_paired_quotes", 0), int(enabled))
            self.assertEqual(heocr.validate(doc.to_dict()), [])
            engine.recognize_line_batch.assert_not_called()
