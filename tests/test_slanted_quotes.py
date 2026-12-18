"""Synthetic Hebrew abbreviations and quoted phrases on one printed sheet."""

import unittest

from PIL import Image, ImageDraw

from heocr.contract import Block, Line
from heocr.ocr.slanted_quotes import review
from heocr.ocr.tesseract import OcrLine, OcrWord


class SlantedQuotesTest(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("L", (360, 360), 255)
        self.draw = ImageDraw.Draw(self.image)
        self.blocks = []
        self.sources = {}

    def row(self, text, y, *, slopes=(4, 4), confidence=45, stroke=14):
        words = []
        for index, token in enumerate(text.split()):
            x = 255 - 100 * index
            box = [x, y, x + 80, y + 30]
            words.append(OcrWord(token, box, confidence))
            self.draw.rectangle((x + 24, y, x + 56, y + 29), fill=0)
            if not token.startswith('"'):
                self.draw.rectangle((x + 64, y, x + 79, y + 29), fill=0)
            if not token.endswith('"'):
                self.draw.rectangle((x, y, x + 10, y + 29), fill=0)
            offset = 60 if token.startswith('"') else 0 if token.endswith('"') else 13
            if offset == 13:
                self.draw.rectangle((x + 24, y, x + 35, y + 29), fill=255)
            for dx in (0, 10):
                left = x + offset + dx
                self.draw.line((left + slopes[index] + 1, y + 2, left + 1, y + stroke + 1), fill=0, width=3)
        bbox = [words[-1].bbox[0], y, 335, y + 30]
        line = Line(text, bbox)
        self.sources[id(line)] = OcrLine(text, bbox, words=words)
        self.blocks.append(Block("text", text, lines=[line], ocr={"engine": "crnn"}))
        return line

    def run_review(self):
        return review(self.image, self.blocks, self.sources)

    def test_match_one_abbreviation_and_both_edges_without_changing_boxes(self):
        phrase = self.row('"שביל ירוק"', 20)
        line = self.row('תנ״ך בי"ס', 75)
        self.assertEqual(self.run_review(), 3)
        self.assertEqual(line.text, "תנ״ך בי״ס")
        self.assertEqual(phrase.text, "״שביל ירוק״")
        self.assertEqual(self.blocks[0].text, phrase.text)
        self.assertEqual(self.sources[id(phrase)].text, '"שביל ירוק"')
        self.assertEqual(self.blocks[0].repairs, [
            {"rule": "ocr_slanted_quotes", "from": '"', "to": "״", "count": 2}])
        self.assertEqual(self.run_review(), 0)

    def test_upright_marks_and_lone_sloping_end_stay_typed(self):
        self.row("תנ״ך", 10)
        self.row('"שביל ירוק"', 55, slopes=(4, 0))
        self.row('בי"ס', 100, slopes=(0,))
        self.row('בי"ס', 145, slopes=(-3,))
        self.assertEqual(self.run_review(), 0)

    def test_keep_confident_typed_agreement_even_with_slanted_ink(self):
        self.row("תנ״ך", 10)
        line = self.row('בי"ס', 55, confidence=96)
        self.assertEqual(self.run_review(), 0)
        self.sources[id(line)].words[0].text = "בייס"
        self.assertEqual(self.run_review(), 1)
        self.assertEqual(line.text, "בי״ס")

    def test_require_local_witness_and_matching_size(self):
        self.row('בי"ס', 20)
        self.assertEqual(self.run_review(), 0)
        self.row("תנ״ך", 300)
        self.row("תנ״ך", 75, stroke=18)
        self.assertEqual(self.run_review(), 0)

    def test_ambiguous_geometry_and_protected_spans(self):
        self.row("תנ״ך", 10)
        self.row('"שביל ירוק"', 50, confidence=95)
        inserted = self.row('בי"ס', 95)
        self.sources[id(inserted)].words[0].inserted = True
        number = self.row('בי"ס', 140)
        number.number_boxes = [{"start": 0, "end": 4}]
        wrong = self.row('"שביל ירוק"', 175)
        self.sources[id(wrong)].words.reverse()
        self.assertEqual(self.run_review(), 0)
