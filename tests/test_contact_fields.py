"""A printed field boundary and an email's internal separator have different directions."""

from io import BytesIO
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

import heocr
from heocr import repairs
from heocr.contract import Block, Line
from heocr.models import LINE_READER
from heocr.ocr.contact_fields import review
from heocr.ocr.crnn import LineReading
from heocr.ocr.tesseract import OcrResult
from tests.synth.contact_fields import fields


MAIL = "kit+4@example.org"
WEB = "www.example.org"


def apply(original, text, **kwargs):
    line = Line(text, original.bbox, **kwargs)
    block = Block("text", text, lines=[line], ocr={"engine": "crnn"})
    review([block], {id(line): original})
    return block


class ContactFieldsTest(unittest.TestCase):
    def test_horizontal_positions_decide_rtl_fields_not_character_order(self):
        for left, right in ((MAIL, WEB), (WEB, MAIL)):
            source = fields(left, "|", right)
            raw = f"דואר {left} | {right} כאן"
            expected = f"דואר {right} | {left} כאן"
            block = apply(source, raw)
            self.assertEqual(block.text, expected)
            self.assertEqual(block.lines[0].text, expected)
            self.assertEqual(block.repairs, [{
                "rule": "ocr_contact_fields", "count": 1,
                "from": f"{left} | {right}", "to": f"{right} | {left}",
            }])
            self.assertFalse(apply(source, expected).repairs)

    def test_abstain_for_ambiguous_geometry_or_unrelated_fields(self):
        raw = f"דואר {MAIL} | {WEB}"
        for options in (dict(dy=12), dict(width=10), dict(gap=35), dict(gap=-2)):
            self.assertFalse(apply(fields(MAIL, "|", WEB, **options), raw).repairs)
        source = fields(MAIL, "|", WEB)
        for text in (raw.replace("דואר", "Contact"), raw.replace(WEB, "www.other.org"),
                     raw + " | אחר", raw + " " + WEB):
            self.assertFalse(apply(source, text).repairs)
        other = "www.other.org"
        self.assertFalse(apply(fields(MAIL, "|", other), raw.replace(WEB, other)).repairs)
        source.words[1].unconfirmed = True
        self.assertFalse(apply(source, raw).repairs)

    def test_preserve_line_spelling_punctuation_and_number_locations(self):
        source = fields("lab", "@&", "mail.exammple.org\u200f")
        text = "דואר lab( mail.example.org. קומה 23"
        box = dict(start=text.index("23"), end=len(text), text="23", bbox=[1, 1, 4, 6])
        block = apply(source, text, number_boxes=[box])
        self.assertEqual(block.text, "דואר lab@mail.example.org. קומה 23")
        self.assertEqual(block.lines[0].number_boxes, [dict(box, start=box["start"] - 1, end=box["end"] - 1)])
        self.assertEqual(block.repairs[0]["from"], "( ")
        self.assertEqual(block.repairs[0]["to"], "@")

    def test_do_not_guess_missing_or_conflicting_address_parts(self):
        text = "דואר lab( mail.example.org"
        source = fields("lab", "@", "mail.example.org")
        for raw in (text + ")", text.replace("lab", "other"), text.replace("org", "net"),
                    text.replace("mail", "mail3"), text.replace("example", "exam9ple")):
            self.assertFalse(apply(source, raw).repairs)
        for mark in ("(", "&", "|", ""):
            self.assertFalse(apply(fields("lab", mark, "mail.example.org"), text).repairs)
        source.words[2].inserted = True
        self.assertFalse(apply(source, text).repairs)

    def test_no_change_without_a_unique_source_or_with_an_overlapping_number(self):
        source = fields("lab", "@", "example.org")
        raw, _ = repairs.OCR_CONTACT_FIELDS.example
        start = raw.index("(")
        self.assertFalse(apply(source, raw, number_boxes=[dict(start=start, end=start + 2)]).repairs)
        source.words.append(source.words[-1])
        self.assertFalse(apply(source, raw).repairs)
        line = Line(raw, source.bbox)
        block = Block("text", raw, lines=[line], ocr={"engine": "crnn"})
        self.assertEqual(review([block], {}), 0)
        self.assertEqual(block.text, raw)

    def test_extract_respects_repairs_and_uses_existing_evidence(self):
        raw, fixed = repairs.OCR_CONTACT_FIELDS.example
        for enabled in (True, False):
            rows = [fields("lab", "@", "example.org")]
            buf = BytesIO()
            page = Image.new("L", (380, 480), 255)
            for word in rows[0].words:
                ImageDraw.Draw(page).rectangle(word.bbox, fill=0)
            page.save(buf, "PNG", dpi=(192, 192))
            engine = Mock(lang="heocr_modern_measured", route=None, version="fixture", psm=3)
            engine.recognize.return_value = OcrResult(rows)
            reader = Mock(sha256=LINE_READER.sha256, alphabet=tuple(raw), version="fixture", settles_words=False)
            reader.read_many.return_value = [LineReading(raw)]
            with (patch("heocr.pdf.reader.engine_for", return_value=engine),
                  patch("heocr.ocr.crnn.line_reader_for", return_value=reader),
                  patch("heocr.pdf.reader._taken_by_camera", return_value=False),
                  patch("heocr.pdf.reader.short_for_ink", return_value=(False, 0))):
                doc = heocr.extract(buf.getvalue(), repairs=enabled, check_numbers=False,
                                    ocr_try_turns=False, ocr_recover_lines=False)
            self.assertEqual(doc.text.strip(), fixed if enabled else raw)
            self.assertEqual(heocr.validate(doc.to_dict()), [])
            engine.recognize_line_batch.assert_not_called()
