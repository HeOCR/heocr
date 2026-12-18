"""Guard numbers on scans with two-line headings."""

from io import BytesIO
import unittest
from unittest.mock import Mock, patch

import heocr
from heocr.contract import Block, Line
from heocr.models import LINE_READER
from heocr.ocr.crnn import LineReading
from heocr.ocr.header_graphic import review
from heocr.ocr.tesseract import OcrResult
from tests.synth.header_graphic import stationery


def fixture(pattern="tile"):
    image, rows = stationery(pattern)
    lines = [Line(row.text, row.bbox) for row in rows]
    blocks = [Block("text", line.text, lines=[line], ocr={"engine": engine})
              for line, engine in zip(lines, ("crnn", "tesseract"), strict=True)]
    blocks[1].flags.append("crnn_low_confidence")
    return image, blocks, dict(zip(map(id, lines), rows, strict=True))


class HeaderGraphicTest(unittest.TestCase):
    def test_audited_once_and_no_stale_number_retry(self):
        image, blocks, sources = fixture()
        line = blocks[1].lines[0]
        line._scan_digits = (("88", 42, [710, 40, 830, 160]),)
        self.assertEqual(review(image, blocks, sources), 2)
        self.assertEqual(line.text, "חוג יצירה")
        self.assertEqual(blocks[1].text, line.text)
        self.assertEqual(blocks[1].repairs, [{"rule": "ocr_header_graphic", "from": "88 ", "to": "", "count": 1}])
        self.assertEqual(line._scan_digits, ())
        self.assertEqual(sources[id(line)].words[0].text, "88")
        self.assertEqual(review(image, blocks, sources), 0)

    def test_keep_touching_eights_and_framed_numbers(self):
        for pattern in ("eights", "frame"):
            with self.subTest(pattern=pattern):
                image, blocks, sources = fixture(pattern)
                self.assertEqual(review(image, blocks, sources), 0)
                self.assertTrue(blocks[1].text.startswith("88 "))

    def test_ambiguous_ink_preserves_the_original_reading(self):
        for shade in (130, 255):
            with self.subTest(shade=shade):
                image, blocks, sources = fixture()
                # Only the lighter threshold sees all the holes, or neither
                # does. The same word geometry must not authorize removal.
                image = image.point(lambda v: max(v, shade))
                self.assertEqual(review(image, blocks, sources), 0)
                self.assertEqual(blocks[1].repairs, [])

    def test_only_an_isolated_pair_of_digits_is_eligible(self):
        for text in ("8", "888", "88.", "ב88", "8-8"):
            with self.subTest(text=text):
                image, blocks, sources = fixture()
                line, = blocks[1].lines
                source = sources[id(line)]
                source.words[0].text = text
                source.text = line.text = blocks[1].text = text + " חוג יצירה"
                self.assertEqual(review(image, blocks, sources), 0)
                self.assertEqual(blocks[1].text, source.text)

    def test_require_both_rows_page_position_and_unverified_fallback(self):
        for case in ("missing", "overlap", "low", "offset", "confident", "accepted", "number",
                     "reread", "weak text", "words", "modified", "out of bounds"):
            with self.subTest(case=case):
                image, blocks, sources = fixture()
                line = blocks[1].lines[0]
                lower = sources[id(line)]
                upper = sources[id(blocks[0].lines[0])]
                if case == "missing":
                    blocks.pop(0)
                elif case == "overlap":
                    upper.words[0].bbox[3] = 113
                elif case == "low":
                    image = image.crop((0, 0, 900, 500))
                elif case == "offset":
                    upper.words[0].bbox[2] -= 20
                elif case == "confident":
                    lower.words[0].confidence = 92
                elif case == "accepted":
                    blocks[1].flags.clear()
                elif case == "number":
                    line.number_boxes = [{"start": 0, "end": 2}]
                elif case == "reread":
                    lower.numbers_replaced = 1
                elif case == "weak text":
                    lower.words[-1].confidence = 40
                elif case == "words":
                    line.words = [{"text": "88"}]
                elif case == "modified":
                    lower.words[0].text = "99"
                else:
                    image = image.crop((0, 0, 820, 1200))
                self.assertEqual(review(image, blocks, sources), 0)
                self.assertTrue(line.text.startswith("88 "))

    def test_scan_route_and_repair_switch(self):
        for enabled in (False, True):
            image, rows = stationery()
            buf = BytesIO()
            image.save(buf, "PNG", dpi=(192, 192))
            engine = Mock(lang="heocr_modern_measured", route=None, version="fixture", psm=3)
            engine.recognize.return_value = OcrResult(rows)
            alphabet = " ".join(row.text for row in rows)
            reader = Mock(sha256=LINE_READER.sha256, alphabet=tuple(alphabet), version="fixture", settles_words=False)
            reader.read_many.return_value = [LineReading(rows[0].text), None]
            with (patch("heocr.pdf.reader.engine_for", return_value=engine),
                  patch("heocr.ocr.crnn.line_reader_for", return_value=reader),
                  patch("heocr.pdf.reader._taken_by_camera", return_value=False),
                  patch("heocr.pdf.reader.short_for_ink", return_value=(False, 0))):
                doc = heocr.extract(buf.getvalue(), repairs=enabled, check_numbers=False,
                                    ocr_try_turns=False, ocr_recover_lines=False)
            self.assertEqual(doc.blocks[1].text, "חוג יצירה" if enabled else rows[1].text)
            self.assertEqual("ocr_header_graphic" in doc.pages[0].flags, enabled)
            self.assertEqual(doc.pages[0].signals.get("ocr_header_graphic", 0), int(enabled))
            self.assertEqual(doc.pages[0].coverage["chars_ocr"], sum(not c.isspace() for c in doc.text))
            self.assertEqual(heocr.validate(doc.to_dict()), [])
