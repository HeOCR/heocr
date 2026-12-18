"""A damaged heading needs two independent readings of the intact phrase."""

from io import BytesIO
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

import heocr
from heocr.contract import Block, Line
from heocr.models import LINE_READER
from heocr.ocr.crnn import LineReading
from heocr.ocr.repeated_heading import review
from heocr.ocr.tesseract import OcrResult
from tests.synth.repeated_heading import HEADING, INTACT, row, schedule


def page(rows):
    blocks, sources = [], {}
    for i, source in enumerate(rows):
        line = Line(source.text, source.bbox)
        sources[id(line)] = source
        blocks.append(Block("text", line.text, lines=[line], flags=[] if i else ["crnn_low_confidence"],
                            ocr={"engine": "crnn" if i else "tesseract"}))
    return blocks, sources


class RepeatedHeadingTest(unittest.TestCase):
    def test_repair_uses_intact_form_and_records_both_fragments_once(self):
        blocks, sources = page(schedule())
        self.assertEqual(review(blocks, sources, 900), 1)
        self.assertEqual(blocks[0].text, INTACT)
        self.assertEqual(blocks[0].lines[0].text, INTACT)
        self.assertEqual(blocks[0].repairs, [
            {"rule": "ocr_repeated_heading", "from": "המטז קים", "to": "המשחקים", "count": 1},
        ])
        self.assertEqual(review(blocks, sources, 900), 0)

    def test_two_independent_locations_and_both_readers_required(self):
        target, first, second = schedule()
        for rows in ([target, first], [target, first, first], [target, first, row(INTACT, 325)],
                     [target, first, second, row("פינת לוח החדשות", 500)]):
            self.assertEqual(review(*page(rows), 900), 0)
        blocks, sources = page(schedule())
        blocks[1].lines[0].text = "פינת לוח החדשות"
        self.assertEqual(review(blocks, sources, 900), 0)
        for attr, value in (("confidence", 45), ("inserted", True), ("unconfirmed", True)):
            rows = schedule()
            setattr(rows[1].words[2], attr, value)
            self.assertEqual(review(*page(rows), 900), 0)

    def test_mixed_reader_blocks_neither_confirm_nor_receive_repairs(self):
        for index in (0, 1):
            blocks, sources = page(schedule())
            blocks[index].ocr = {"engine": "crnn"}
            blocks[index].flags = ["crnn_low_confidence_lines"]
            self.assertEqual(review(blocks, sources, 900), 0)
            self.assertEqual(blocks[0].text, HEADING)

    def test_protect_spaces_other_words_and_annotations(self):
        for text in ("פינת לוח המטז 123", "פינת לוח המטז קים.", "פינת לוח שונה קים",
                     "פינת לוח המשל קום", "פינת לוח המש קים"):
            rows = schedule()
            rows[0] = row(text, 40, split=True)
            self.assertEqual(review(*page(rows), 900), 0)
        rows = schedule()
        rows[0].words[-1].confidence = 95
        self.assertEqual(review(*page(rows), 900), 0)
        rows = schedule()
        rows[0].words[-1].bbox[2] -= 20
        self.assertEqual(review(*page(rows), 900), 0)
        self.assertEqual(review(*page(schedule()), 250), 0)
        blocks, sources = page(schedule())
        blocks[0].lines[0].number_boxes = [{"start": 0, "end": 1}]
        self.assertEqual(review(blocks, sources, 900), 0)
        self.assertEqual(blocks[0].text, HEADING)

    def test_extract_changes_only_the_heading_with_repairs_enabled(self):
        for enabled in (True, False):
            rows = schedule()
            image = Image.new("L", (600, 900), 255)
            for source in rows:
                for word in source.words:
                    ImageDraw.Draw(image).rectangle(word.bbox, fill=0)
            buf = BytesIO()
            image.save(buf, "PNG", dpi=(192, 192))
            engine = Mock(lang="heocr_modern_measured", route=None, version="fixture", psm=3)
            engine.recognize.return_value = OcrResult(rows)
            reader = Mock(sha256=LINE_READER.sha256, alphabet=tuple(" ".join(s.text for s in rows)),
                          version="fixture", settles_words=False)
            reader.read_many.return_value = [None, LineReading(rows[1].text), LineReading(rows[2].text)]
            with (patch("heocr.pdf.reader.engine_for", return_value=engine),
                  patch("heocr.ocr.crnn.line_reader_for", return_value=reader),
                  patch("heocr.pdf.reader._taken_by_camera", return_value=False),
                  patch("heocr.pdf.reader.short_for_ink", return_value=(False, 0))):
                doc = heocr.extract(buf.getvalue(), repairs=enabled, check_numbers=False,
                                    ocr_try_turns=False, ocr_recover_lines=False)
            self.assertEqual(doc.text.split(), ((INTACT if enabled else HEADING) + " " +
                                                rows[1].text + " " + INTACT).split())
            self.assertEqual(heocr.validate(doc.to_dict()), [])
            engine.recognize_line_batch.assert_not_called()
