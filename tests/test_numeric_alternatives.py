"""Invented line readings for the scan numeric-alternative guard."""

from inspect import signature
import unittest
from unittest.mock import Mock

from PIL import Image

from heocr import extract
from heocr.cli import _parser
from heocr.contract import Block, Document, Line
from heocr.ocr.crnn import LineReading, read_page_lines
from heocr.ocr.numeric_alternatives import Review, nominate
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrUnavailable, OcrWord
from heocr.repairs import OCR_NUMERIC_ALTERNATIVES


def reread(text, confidence=92):
    words = [OcrWord(word, [0, 0, 40, 14], confidence) for word in text.split()]
    return OcrResult([OcrLine(text, [0, 0, 40, 14], words=words)])


class NumericAlternativesTest(unittest.TestCase):
    def apply(self, before, reading, confirmation):
        line = Line(before, [0, 0, 20, 8])
        block = Block("text", text=before, lines=[line])
        engine = Mock()
        if isinstance(confirmation, Exception):
            engine.recognize_line_batch.side_effect = confirmation
        else:
            engine.recognize_line_batch.return_value = [confirmation]
        image = Image.new("L", (70, 30), 255)
        box = (9, 7, 48, 25)
        review = Review(Document("", 0, "png", "invented"), engine, 0)
        review.consider(block, line, reading, image, box)
        line.text = block.text = reading.text
        count = review.apply(216)
        return block, engine, count

    def test_opt_in_in_api_and_cli(self):
        self.assertIsNone(signature(extract).parameters["ocr_numeric_alternatives"].default)
        self.assertIsNone(_parser().parse_args(["invented.png"]).ocr_numeric_alternatives)
        self.assertTrue(_parser().parse_args(["invented.png", "--ocr-numeric-alternatives"]).ocr_numeric_alternatives)
        self.assertIs(_parser().parse_args(["invented.png", "--no-ocr-numeric-alternatives"]).ocr_numeric_alternatives, False)

    def test_documented_example_with_corroborating_crop(self):
        before, after = OCR_NUMERIC_ALTERNATIVES.example
        block, _, count = self.apply(after, LineReading(before), reread(after))
        self.assertEqual((block.text, count), (after, 1))
        self.assertEqual(block.repairs[0]["rule"], OCR_NUMERIC_ALTERNATIVES.rule_id)

    def test_signed_decimal_has_exact_sign_digits_unit_after_corroboration(self):
        primary = "מדידה −76.40% ולידה +5.12"
        picked = LineReading("מדידה −76.48% ולידה +5.12", (("76.48", .61), ("5.12", .97)))
        block, engine, count = self.apply(primary, picked, reread(primary))
        self.assertEqual(count, 1)
        self.assertEqual(block.text, primary)
        self.assertEqual(block.lines[0].text, primary)
        self.assertEqual(block.repairs, [{"rule": "ocr_numeric_alternatives", "from": "−76.48%", "to": "−76.40%", "count": 1}])
        crops, dpi = engine.recognize_line_batch.call_args.args
        self.assertEqual((len(crops), crops[0].size, dpi), (1, (39, 18), 216))

    def test_line_reader_and_confirmation_receive_identical_signed_line_pixels(self):
        primary, predicted = "לחץ +28.31 וסטייה −4.60%", "לחץ +28.37 וסטייה −4.60%"
        line = Line(primary, [2, 3, 60, 15])
        block = Block("text", text=primary, source="ocr", lines=[line])
        image = Image.linear_gradient("L").resize((250, 120))
        engine = Mock()
        engine.recognize_line_batch.return_value = [reread(primary)]
        reader = Mock()
        reader.version = "fixture"
        reader.sha256 = "a" * 64
        reader.alphabet = set(primary + predicted)
        reader.settles_words = True
        reader.read_many.return_value = [LineReading(predicted, (("28.37", .80), ("4.60", .99)))]
        doc = Document("", 0, "png", "invented")
        doc._crnn = reader
        review = Review(doc, engine, 0)
        read_page_lines(doc, [block], image, 3, numeric_review=review)
        self.assertEqual(line.text, predicted)
        self.assertEqual(review.apply(216), 1)
        first_crop, = reader.read_many.call_args.args[0]
        second_crop, = engine.recognize_line_batch.call_args.args[0]
        self.assertEqual((first_crop.size, first_crop.tobytes()), (second_crop.size, second_crop.tobytes()))
        self.assertEqual((line.text, block.text), (primary, primary))

    def test_declines_conflicting_sign_or_low_confidence_reread(self):
        primary = "מדידה −76.40%"
        picked = LineReading("מדידה −76.48%", (("76.48", .61),))
        for confirmation in (reread("מדידה +76.40%"), reread(primary, 59), OcrUnavailable("scripted")):
            with self.subTest(confirmation=confirmation):
                block, _, count = self.apply(primary, picked, confirmation)
                self.assertEqual((block.text, count), (picked.text, 0))
                self.assertEqual(block.repairs, [])

    def test_keeps_high_confidence_digit_and_different_lexical_anchor(self):
        self.assertIsNone(nominate("סכום 39", LineReading("סכום 38", (("38", .98),))))
        self.assertIsNone(nominate("סכום 39", LineReading("סהכ 38", (("38", .42),))))

    def test_transposition_keeps_the_printed_range_separator_and_other_signed_text(self):
        source = "אסמכתה 4-72 וערך −8.25"
        reading = LineReading("אסמכתה 72–4 וערך −8.25")
        block, _, count = self.apply(source, reading, reread(source))
        self.assertEqual((block.text, count), ("אסמכתה 4–72 וערך −8.25", 1))

    def test_parenthetical_pair_keeps_marker_ownership(self):
        source = "אסמכתה (2)46 ועוד 8"
        selected = LineReading("אסמכתה 46(2) ועוד 8")
        block, _, count = self.apply(source, selected, reread("אסמכתה 2(46) ועוד 8"))
        self.assertEqual((block.text, count), (source, 1))
        self.assertIsNone(nominate("אסמכתה (2)46 ועוד 8", LineReading("אסמכתה (46)2 ועוד 8")))

    def test_declines_merged_note_digit_and_signed_range_swap(self):
        self.assertIsNone(nominate("אזכור 11940", LineReading("אזכור 1940", (("1940", .51),))))
        self.assertIsNone(nominate("טווח +21–4", LineReading("טווח 4–+21")))
