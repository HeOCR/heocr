"""A disrupted stamp frame can yield a stray 1 on a modern scan."""

from io import BytesIO
import unittest
from unittest.mock import Mock, patch

from PIL import ImageDraw

import heocr
from heocr.contract import Block, Line
from heocr.models import LINE_READER
from heocr.ocr.crnn import LineReading
from heocr.ocr.overprint import review_border
from heocr.ocr.tesseract import OcrResult
from tests.synth.stamp_border import library_stamp


def inputs(scale=1):
    page, cleaned, place, rows, _ = library_stamp()
    lines = [Line("1" if row.text == "1" else "", [v / scale for v in row.bbox],
                  _words=((row.text, row.confidences[0]),)) for row in rows]
    block = Block("text", "\n\n\n1", lines=lines, flags=["covered_by_stamp", "crnn_empty_line"],
                  ocr={"engine": "crnn"})
    return block, place, page, cleaned


class StampBorderTest(unittest.TestCase):
    def test_keep_geometry_and_audit_the_removed_fragment_once(self):
        for scale in (1, 2.5):
            block, place, page, cleaned = inputs(scale)
            boxes = [line.bbox[:] for line in block.lines]
            last = block.lines[-1]
            last._scan_digits = (("1", 76, last.bbox),)
            self.assertEqual(review_border([block], [place], page, cleaned, scale), 1)
            self.assertEqual(block.text.strip(), "")
            self.assertEqual(last._scan_digits, ())
            self.assertEqual([line.bbox for line in block.lines], boxes)
            self.assertEqual(block.repairs, [{"rule": "ocr_stamp_border", "from": "1", "to": "", "count": 1}])
            self.assertEqual(review_border([block], [place], page, cleaned, scale), 0)

    def test_require_a_frame_that_cleaning_interrupted(self):
        for case in ("gap", "no cap", "no opposite edge", "unchanged", "blank", "colour"):
            with self.subTest(case=case):
                block, place, page, cleaned = inputs()
                draw = ImageDraw.Draw(page)
                if case == "gap":
                    draw.rectangle((425, 112, 441, 114), fill=255)
                elif case == "no cap":
                    draw.rectangle((440, 65, 550, 80), fill=255)
                elif case == "no opposite edge":
                    draw.rectangle((550, 80, 580, 195), fill=255)
                elif case == "blank":
                    ImageDraw.Draw(cleaned).rectangle(place.bbox, fill=255)
                elif case == "unchanged":
                    cleaned = page.copy()
                else:
                    place.kind = "colour"
                self.assertEqual(review_border([block], [place], page, cleaned, 1), 0)
                self.assertTrue(block.text.endswith("1"))

    def test_keep_a_printed_one_directly_beside_the_frame(self):
        for distance in (6, 10, 16):
            with self.subTest(distance=distance):
                block, place, page, cleaned = inputs()
                for line in block.lines:
                    line.bbox[0] += distance
                    line.bbox[2] += distance
                # Both images have ink at the digit. The frame continues
                # past it, but none of its vertical strokes enter this box.
                x = block.lines[-1].bbox[0]
                for image in (page, cleaned):
                    draw = ImageDraw.Draw(image)
                    draw.line((x + 2, 165, x + 2, 184), fill=20, width=3)
                    draw.line((x, 184, x + 5, 184), fill=20, width=2)
                self.assertEqual(review_border([block], [place], page, cleaned, 1), 0)
                self.assertEqual(block.lines[-1].text, "1")

    def test_keep_supported_digits_and_other_layouts(self):
        for case in ("verified", "confident", "words", "number", "body", "numeric stack", "misaligned", "other digit", "sparse"):
            with self.subTest(case=case):
                block, place, page, cleaned = inputs()
                digit = block.lines[-1]
                if case == "verified":
                    digit._scan_verified = True
                elif case == "confident":
                    digit._words = (("1", 98),)
                elif case == "words":
                    digit.words = [{"text": "1"}]
                elif case == "number":
                    digit.number_boxes = [{"start": 0, "end": 1}]
                elif case == "body":
                    block.lines[1].text = "פרק"
                elif case == "numeric stack":
                    block.lines[1]._words = (("7", 30),)
                elif case == "misaligned":
                    block.lines[0].bbox[0] += 5
                elif case == "other digit":
                    digit.text = "7"
                    block.text = "\n\n\n7"
                else:
                    block.lines.pop(0)
                    block.text = "\n\n1"
                self.assertEqual(review_border([block], [place], page, cleaned, 1), 0)
                self.assertFalse(block.repairs)

    def test_scan_gate_preserves_body_coverage_and_unsure_locations(self):
        for enabled in (True, False):
            page, cleaned, place, rows, body = library_stamp()
            buf = BytesIO()
            page.save(buf, "PNG", dpi=(192, 192))
            engine = Mock(lang="heocr_modern_measured", route=None, version="fixture", psm=3)
            engine.recognize.return_value = OcrResult([*rows, body])
            reader = Mock(sha256=LINE_READER.sha256, alphabet=tuple("ו1 " + body.text), version="fixture",
                          settles_words=False)
            reader.read_many.return_value = [LineReading("") for _ in rows] + [LineReading(body.text)]
            with (patch("heocr.pdf.reader.engine_for", return_value=engine),
                  patch("heocr.ocr.crnn.line_reader_for", return_value=reader),
                  patch("heocr.ocr.overprint.take_out", return_value=(cleaned, [place])),
                  patch("heocr.ocr.overprint.stamp_lines", return_value=[]),
                  patch("heocr.pdf.reader._taken_by_camera", return_value=False),
                  patch("heocr.pdf.reader.short_for_ink", return_value=(False, 0))):
                doc = heocr.extract(buf.getvalue(), repairs=enabled, check_numbers=False,
                                    ocr_under_stamps=True, ocr_try_turns=False, ocr_recover_lines=False)
            result = doc.pages[0]
            self.assertIn(body.text, doc.text)
            self.assertEqual("1" in doc.text, not enabled)
            self.assertEqual(result.signals.get("ocr_stamp_border", 0), int(enabled))
            self.assertEqual(len(result.signals["ocr_under_stamps"]["unsure"]), 3)
            self.assertEqual(result.coverage["chars_ocr"], sum(not c.isspace() for c in doc.text))
            self.assertEqual(heocr.validate(doc.to_dict()), [])
