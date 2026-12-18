"""Verify heading letter changes with invented letterforms and scripted OCR."""

from io import BytesIO
import unittest
from unittest.mock import Mock, patch

import heocr
from heocr.contract import Block, Line
from heocr.models import LINE_READER
from heocr.ocr.crnn import LineReading
from heocr.ocr.heading_letters import review
from heocr.ocr.tesseract import OcrLine, OcrResult
from tests.synth.heading_letters import DRAFT, PRINTED, flyer


def inputs(**kwargs):
    image, rows = flyer(**kwargs)
    lines = [Line(row.text, row.bbox) for row in rows]
    blocks = [Block("text", "\n".join(line.text for line in group), lines=group, ocr={"engine": "crnn"})
              for group in (lines[:1], lines[1:])]
    return image, blocks, dict(zip(map(id, lines), rows, strict=True))


class HeadingLetterTest(unittest.TestCase):
    def test_read_larger_phrase_with_or_without_wrap(self):
        for wrap in (False, True):
            image, blocks, sources = inputs(wrap=wrap)
            heading, body = blocks
            original = body.text
            self.assertEqual(review(image, blocks, sources), 1)
            self.assertEqual(heading.lines[0].text, PRINTED)
            self.assertEqual(heading.text, PRINTED)
            self.assertEqual(body.text, original)
            self.assertEqual(heading.repairs, [
                {"rule": "ocr_heading_letters", "from": "ו", "to": "ר", "count": 1},
                {"rule": "ocr_heading_letters", "from": "נ", "to": "כ", "count": 1},
            ])
            self.assertEqual(review(image, blocks, sources), 0)

    def test_no_substitution_from_wording_alone(self):
        for options in (dict(narrow=True), dict(foot=False), dict(touching=True),
                        dict(faint=True), dict(controls=False)):
            with self.subTest(options=options):
                image, blocks, sources = inputs(**options)
                self.assertEqual(review(image, blocks, sources), 0)
                self.assertEqual((blocks[0].text, blocks[0].repairs), (DRAFT, []))

    def test_only_a_supported_opening_line_is_eligible(self):
        for case in ("late", "not first", "no control", "page disagrees", "verified", "bad crop"):
            with self.subTest(case=case):
                image, blocks, sources = inputs()
                heading = blocks[0]
                line = heading.lines[0]
                source = sources[id(line)]
                if case == "late":
                    source.bbox[3] = 250
                elif case == "not first":
                    blocks.insert(0, Block("table"))
                elif case == "no control":
                    # Both readers keep the first word but there is no other vav.
                    heading.text = line.text = line.text.replace("מועדון", "מפגשים")
                    source.words[0].text = "מפגשים"
                    first = blocks[1].lines[0]
                    first.text = first.text.replace("מועדון", "מפגשים")
                    sources[id(first)].words[1].text = "מפגשים"
                elif case == "page disagrees":
                    source.words[-1].text = "הכפר"
                elif case == "verified":
                    line._scan_verified = True
                else:
                    source.words[-1].bbox[0] = -2
                original = line.text
                self.assertEqual(review(image, blocks, sources), 0)
                self.assertEqual(line.text, original)

    def test_skip_unreliable_or_conflicting_evidence(self):
        for case in ("no copy", "mixed", "weak", "number", "inserted", "too small", "disagree",
                     "other letter", "other block", "far apart", "competing", "unverified"):
            with self.subTest(case=case):
                image, blocks, sources = inputs()
                heading, body = blocks
                line = body.lines[0]
                word = sources[id(line)].words[-1]
                if case == "no copy":
                    blocks.pop()
                elif case == "mixed":
                    body.flags.append("crnn_low_confidence_lines")
                elif case == "weak":
                    word.confidence = 42
                elif case == "number":
                    heading.lines[0].number_boxes = [{"start": 0, "end": 1}]
                elif case == "inserted":
                    word.inserted = True
                elif case == "too small":
                    word.bbox[3] = word.bbox[1] + 15
                elif case == "disagree":
                    line.text = line.text.replace("ברחבי", "בוחבי")
                elif case == "other letter":
                    word.text = "ברחבת"
                    line.text = line.text.replace("ברחבי", word.text)
                elif case == "other block":
                    blocks.append(Block("text", lines=[body.lines.pop()], ocr=body.ocr))
                elif case == "far apart":
                    sources[id(body.lines[1])].bbox[1] += 300
                elif case == "competing":
                    extra = Line(DRAFT, line.bbox)
                    sources[id(extra)] = OcrLine(DRAFT, line.bbox, words=sources[id(heading.lines[0])].words)
                    blocks.append(Block("text", DRAFT, lines=[extra], ocr=body.ocr))
                else:
                    sources[id(heading.lines[0])].words[0].unconfirmed = True
                self.assertEqual(review(image, blocks, sources), 0)
                self.assertEqual(heading.text, DRAFT)

    def test_scan_route_respects_repairs_switch(self):
        for enabled, complete in ((False, True), (True, False), (True, True)):
            image, rows = flyer(wrap=False)
            buf = BytesIO()
            image.save(buf, "PNG", dpi=(192, 192))
            engine = Mock(lang="heocr_modern_measured", route=None, version="fixture", psm=3)
            engine.recognize.return_value = OcrResult(rows)
            alphabet = " ".join(row.text for row in rows) if complete else DRAFT
            reader = Mock(sha256=LINE_READER.sha256, alphabet=tuple(alphabet), version="fixture", settles_words=False)
            reader.read_many.return_value = [LineReading(row.text) for row in rows]
            with (patch("heocr.pdf.reader.engine_for", return_value=engine),
                  patch("heocr.ocr.crnn.line_reader_for", return_value=reader),
                  patch("heocr.pdf.reader._taken_by_camera", return_value=False),
                  patch("heocr.pdf.reader.short_for_ink", return_value=(False, 0))):
                doc = heocr.extract(buf.getvalue(), repairs=enabled, check_numbers=False,
                                    ocr_try_turns=False, ocr_recover_lines=False)
            self.assertEqual(doc.blocks[0].text, PRINTED if enabled and complete else DRAFT)
            self.assertEqual("ocr_heading_letters" in doc.pages[0].flags, enabled and complete)
            self.assertEqual(heocr.validate(doc.to_dict()), [])
