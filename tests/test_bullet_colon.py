"""Check the scan record and copied text with scripted offline readers."""

from io import BytesIO
import unittest
from unittest.mock import Mock, patch

import heocr
from heocr.models import LINE_READER
from heocr.ocr.crnn import LineReading
from heocr.ocr.tesseract import OcrResult
from tests.synth.bullet_colon import sample


class BulletColonTest(unittest.TestCase):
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
            expected = "בתכנית נכללים:" if enabled else "בתכנית נכללים."
            self.assertIn(expected, doc.text.splitlines())
            self.assertIn(expected, [line.text for block in doc.blocks for line in block.lines or ()])
            self.assertEqual(doc.pages[0].signals.get("ocr_bullet_colon", 0), int(enabled))
            self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_require_both_dots_a_matching_word_and_an_indented_bullet(self):
        from heocr.contract import Block, Line
        from heocr.ocr.bullet_colon import review

        for case in ("plain", "word bullet", "period", "weak", "different", "no bullet", "distant", "aligned",
                     "inserted", "no colon", "annotation"):
            with self.subTest(case=case):
                image, (lead, row) = sample()
                word = lead.words[-1]
                line = Line(lead.text[:-1] + ".", lead.bbox)
                item = Line(row.text, row.bbox)
                if case == "period":
                    x, y = word.bbox[:2]
                    image.paste(255, (x, y, x + 5, y + 10))
                if case == "weak":
                    word.confidence = 25
                if case == "different":
                    word.text = "אחרים:"
                if case == "no colon":
                    word.text = "נכללים."
                if case == "inserted":
                    word.inserted = True
                if case == "annotation":
                    line.words = [{"start": 0, "end": 6}]
                if case in ("word bullet", "no bullet"):
                    item.text = item.text[2:]
                if case == "no bullet":
                    row.text = item.text
                if case == "distant":
                    item.bbox[1] += 150
                if case == "aligned":
                    item.bbox[2] = line.bbox[2]
                blocks = [Block("text", part.text, lines=[part], ocr={"engine": "crnn"})
                          for part in (line, item)]
                sources = {id(line): lead, id(item): row}
                changed = case in ("plain", "word bullet")
                self.assertEqual(review(image, blocks, sources), int(changed))
                self.assertEqual(line.text, "בתכנית נכללים:" if changed else "בתכנית נכללים.")
                self.assertEqual(blocks[0].text, line.text)
                self.assertEqual(bool(blocks[0].repairs), changed)
                self.assertEqual(review(image, blocks, sources), 0)
