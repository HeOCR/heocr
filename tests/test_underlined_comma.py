"""A period needs matching physical evidence before it can become a comma."""

from io import BytesIO
import unittest
from unittest.mock import Mock, patch

import heocr
from heocr.contract import Block, Line
from heocr.models import LINE_READER
from heocr.ocr.crnn import LineReading
from heocr.ocr.tesseract import OcrResult, OcrWord
from heocr.ocr.underlined_comma import review
from tests.synth.underlined_comma import PRINTED, READING, workshop


def apply(image, row, *, text=READING, **kwargs):
    line = Line(text, row.bbox, **kwargs)
    block = Block("text", text, lines=[line], ocr={"engine": "crnn"})
    review(image, [block], {id(line): row})
    return block


class UnderlinedCommaTest(unittest.TestCase):
    def test_repair_one_mark_and_keep_source(self):
        image, row = workshop()
        block = apply(image, row)
        self.assertEqual(block.text, PRINTED)
        self.assertEqual(block.lines[0].text, PRINTED)
        self.assertEqual(row.text, READING)
        self.assertEqual(block.repairs, [{"rule": "ocr_underlined_comma", "from": ".", "to": ",", "count": 1}])
        self.assertEqual(review(image, [block], {id(block.lines[0]): row}), 0)

    def test_keep_compact_period_or_ambiguous_ink(self):
        for options in (dict(dot=True), dict(underline=False), dict(faint=True), dict(separate=True),
                        dict(shift=12), dict(broken=True)):
            with self.subTest(options=options):
                block = apply(*workshop(**options))
                self.assertEqual(block.text, READING)
                self.assertFalse(block.repairs)

    def test_require_two_reliable_boxes_and_an_internal_stop(self):
        for case in ("weak peer", "inserted", "strong period", "position", "disagreement", "truncated", "clipped"):
            with self.subTest(case=case):
                image, row = workshop()
                if case == "weak peer":
                    row.words[2].confidence = 25
                elif case == "inserted":
                    row.words[2].inserted = True
                elif case == "strong period":
                    row.words[1].confidence = 95
                elif case == "position":
                    row.words[0].bbox[0] = row.words[1].bbox[2]
                elif case == "disagreement":
                    row.words[1].text = "עפרון."
                elif case == "truncated":
                    row.words.pop()
                else:
                    row.words[1].bbox[0] = -1
                self.assertFalse(apply(image, row).repairs)
        image, row = workshop()
        self.assertFalse(apply(image, row, text=READING.replace(",", "")).repairs)
        self.assertFalse(apply(image, row, text=READING.replace("חוטים.", "12.")).repairs)

    def test_keep_a_period_on_a_number_even_with_matching_ink(self):
        image, row = workshop()
        row.words[1].text = "12."
        row.text = READING.replace("חוטים.", "12.")
        self.assertFalse(apply(image, row, text=row.text).repairs)

    def test_leave_a_line_final_period_alone(self):
        image, row = workshop()
        row.words = row.words[:3]
        row.words[1].text, row.words[2].text = "חוטים,", "צבעים."
        row.words[1].confidence, row.words[2].confidence = 96, 55
        row.text = "נביא חוטים, צבעים."
        self.assertFalse(apply(image, row, text=row.text).repairs)

    def test_retain_unrelated_annotation_offsets(self):
        image, row = workshop()
        start = len(READING) + 1
        row.text += " 2025"
        row.words.append(OcrWord("2025", [10, 90, 70, 121], 99))
        number = {"start": start, "end": start + 4, "text": "2025", "bbox": row.words[-1].bbox}
        block = apply(image, row, text=row.text, number_boxes=[number])
        self.assertEqual(block.text, PRINTED + " 2025")
        self.assertEqual(block.lines[0].number_boxes, [number])

    def test_protect_annotations(self):
        image, row = workshop()
        pos = READING.index(".")
        for kwargs in (dict(number_boxes=[{"start": pos, "end": pos + 1}]), dict(_scan_verified=True),
                       dict(direction="ltr"), dict(words=[{"start": 0, "end": 4}])):
            with self.subTest(kwargs=kwargs):
                self.assertFalse(apply(image, row, **kwargs).repairs)

    def test_scan_respects_repairs_switch_without_extra_ocr(self):
        for enabled in (True, False):
            image, row = workshop()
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
            self.assertEqual(doc.text.strip(), PRINTED if enabled else READING)
            self.assertEqual(doc.pages[0].signals.get("ocr_underlined_comma", 0), int(enabled))
            self.assertEqual(heocr.validate(doc.to_dict()), [])
            engine.recognize_line_batch.assert_not_called()
