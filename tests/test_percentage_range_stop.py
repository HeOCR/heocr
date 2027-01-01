"""Check the scan record and copied text with scripted offline readers."""

from io import BytesIO
import unittest
from unittest.mock import Mock, patch

import heocr
from heocr.models import LINE_READER
from heocr.ocr.crnn import LineReading
from heocr.ocr.tesseract import OcrResult
from tests.synth.percentage_range_stop import sample


class PercentageRangeStopTest(unittest.TestCase):
    def test_scan_with_and_without_repairs(self):
        for enabled in (False, True):
            image, rows = sample()
            buf = BytesIO()
            image.save(buf, "PNG", dpi=(192, 192))
            engine = Mock(lang="heocr_modern_measured", route=None, version="fixture", psm=3)
            engine.recognize.return_value = OcrResult(rows)
            reader = Mock(sha256=LINE_READER.sha256, alphabet=tuple("".join(r.text for r in rows)),
                          version="fixture", settles_words=False)
            reader.read_many.return_value = [LineReading(r.text.replace(":", ".")) for r in rows]
            with (patch("heocr.pdf.reader.engine_for", return_value=engine),
                  patch("heocr.ocr.crnn.line_reader_for", return_value=reader),
                  patch("heocr.pdf.reader._taken_by_camera", return_value=False),
                  patch("heocr.pdf.reader.short_for_ink", return_value=(False, 0))):
                doc = heocr.extract(buf.getvalue(), repairs=enabled, check_numbers=False,
                                    ocr_try_turns=False, ocr_recover_lines=False)
            expected = "35%-42%." if enabled else ".35%-42%"
            self.assertIn(expected, doc.text.splitlines())
            self.assertIn(expected, [line.text for block in doc.blocks for line in block.lines or ()])
            self.assertEqual(doc.pages[0].signals.get("ocr_percentage_range_stop", 0), int(enabled))
            self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_percentage_label_above_a_range(self):
        from heocr.contract import Block, Line
        from heocr.ocr.percentage_range_stop import review

        for label, expected in (("אחוז ההשתתפות בחורף", True), ("אחוזי ההצלחה", True),
                                ("אחוז ההשתתפות בחורף.", False), ("אחוז ההצלחה 12", False),
                                ("נוסף אחוז אחד", False), ("תוצאות החורף", False)):
            with self.subTest(label=label):
                image, (lead, row) = sample()
                line = Line(row.text, row.bbox)
                lines = [Line(label, lead.bbox), line]
                block = Block("text", label + "\n" + row.text, lines=lines, ocr={"engine": "crnn"},
                              flags=["number_readers_differ"])
                self.assertEqual(review(image, [block], {id(line): row}), int(expected))
                self.assertEqual(line.text, "35%-42%." if expected else row.text)
                self.assertEqual(block.text.splitlines(), [label, line.text])
                self.assertEqual(block.flags, ["number_readers_differ"])

    def test_only_a_wrapped_range_with_a_separate_stop(self):
        from heocr.contract import Block, Line
        from heocr.ocr.percentage_range_stop import review

        for case in ("plain", "descending", "peer", "unrelated number", "no dot", "tight", "unrelated", "separate column", "annotated",
                     "decimal", "fraction", "inline", "already final", "no stop", "verified"):
            with self.subTest(case=case):
                image, (lead, row) = sample()
                reading = {"descending": ".42%–35%", "decimal": ".3.5%-4.2%", "fraction": ".35%-.42%",
                           "inline": "השיעור .35%-42%", "already final": "35%-42%.",
                           "no stop": "35%-42%"}.get(case, row.text)
                row.text = row.words[0].text = reading
                previous = Line(lead.text, lead.bbox)
                line = Line(reading, row.bbox)
                if case == "no dot":
                    x, y = row.bbox[:2]
                    image.paste(255, (x, y + 23, x + 5, y + 28))
                if case == "tight":
                    x, y = row.bbox[:2]
                    image.paste(25, (x + 7, y, x + 12, y + 28))
                if case == "peer":
                    previous.text = "בין 21%-34%."
                if case == "unrelated number":
                    previous.text = "נרשמו 34%."
                if case == "unrelated":
                    previous.text = "תמה הפגישה."
                if case == "separate column":
                    previous.bbox[2] -= 180
                if case == "annotated":
                    line.number_boxes = [{"start": 1, "end": 3}]
                if case == "verified":
                    line._scan_verified = True
                blocks = [Block("text", item.text, lines=[item], ocr={"engine": "crnn"})
                          for item in (previous, line)]
                changed = case in ("plain", "descending", "peer")
                sources = {id(line): row}
                self.assertEqual(review(image, blocks, sources), int(changed))
                self.assertEqual(line.text, reading[1:] + "." if changed else reading)
                self.assertEqual(blocks[1].text, line.text)
                self.assertEqual(bool(blocks[1].repairs), changed)
                self.assertEqual(review(image, blocks, sources), 0)
