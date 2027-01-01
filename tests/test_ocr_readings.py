"""Invented print. Comparing the readers cannot change the text that is kept."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image

import heocr
from heocr.contract import Document, _is_ocr_readings
from heocr.ocr.comparison import compare
from heocr.ocr.crnn import LineReading, read_page_lines, read_pieces
from heocr.ocr.pieces import Piece
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
from heocr.pdf.reader import _move_records, _ocr_blocks, _one_line
from tests.synth.pdf import PdfPage, make_pdf


def line(text):
    words = [OcrWord(w, [80 - i * 30, 10, 100 - i * 30, 30], 92 - i) for i, w in enumerate(text.split())]
    return OcrLine(text, [0, 10, 100, 30], [w.confidence for w in words], words=words)


def document():
    doc = Document("0" * 64, 200, "pdf", "pdf", options={"ocr": {"keep_readings": True}})
    doc._crnn = Mock(sha256="0" * 64, version="test", alphabet=tuple("אבגדהוזחטיךכלםמןנסעףפץצקרשת0123456789.,:/-%< "))
    return doc


def put(doc, found):
    engine = Mock(version="test", lang="heb", psm=3, route=None)
    _ocr_blocks(doc, 0, engine, OcrResult([found]), 2, offset=(5, 7))
    return doc.blocks[0].lines[0]


class BothReadingsTest(unittest.TestCase):
    def test_cli_requires_explicit_opt_in(self):
        from heocr.cli import _parser

        self.assertFalse(_parser().parse_args(["scan.pdf"]).ocr_keep_readings)
        self.assertTrue(_parser().parse_args(["scan.pdf", "--ocr-keep-readings"]).ocr_keep_readings)

    def test_joined_photo_requires_a_complete_pair_and_one_choice(self):
        first, second = line("גשם"), line("היום")
        first.comparison = ("גשם", "גשר", False, first.words)
        self.assertIsNone(_one_line([first, second], 1).comparison)
        second.comparison = ("מחר", "היום", True, line("מחר").words)
        self.assertIsNone(_one_line([first, second], 1).comparison)
        second.comparison = ("היום", "היום", True, second.words)
        result = put(document(), _one_line([first, second], 1))
        self.assertEqual(result.ocr_readings["tesseract"], "גשם היום")
        self.assertEqual(result.ocr_readings["crnn"], "גשר היום")
        self.assertEqual(result.ocr_readings["selected"], "tesseract")
        self.assertEqual(len(result.ocr_readings["words"]), 2)

    def test_page_keeps_the_rejected_model_and_moves_the_original_boxes(self):
        doc = document()
        result = put(doc, line("מחיר <25"))
        doc._crnn.read_many.return_value = [LineReading("מחיר 25")]
        read_page_lines(doc, doc.blocks, Image.new("L", (200, 90)), 2)
        self.assertEqual(result.text, "מחיר <25")
        pair = result.ocr_readings
        self.assertEqual(pair["selected"], "tesseract")
        self.assertEqual(pair["crnn"], "מחיר 25")
        self.assertEqual(pair["words"][1], {"bbox": [30, 12, 40, 22], "confidence": 91})
        _move_records(doc, 0, 0, 0, lambda b: [b[1], 60 - b[2], b[3], 60 - b[0]])
        self.assertEqual(pair["words"][1]["bbox"], [12, 20, 22, 30])

    def test_photo_does_not_mistake_the_new_words_for_measured_boxes(self):
        doc = document()
        doc._crnn.read_many.return_value = [LineReading("שלום לך עולם"), LineReading("חדש")]
        pieces = [Piece((50, y), 100, 20, 0) for y in (20, 60)]
        found, extra = read_pieces(doc, Image.new("L", (120, 90)), pieces, [(line("שלום עולם"), 0)], 2)
        result = put(doc, _one_line([found[0]], 1))
        pair = result.ocr_readings
        self.assertEqual(result.text, "שלום לך עולם")
        self.assertEqual(pair["selected"], "crnn")
        self.assertEqual(pair["tesseract"], "שלום עולם")
        self.assertEqual(pair["differences"], [{"tesseract": [1, 1], "crnn": [1, 2]}])
        self.assertEqual(len(pair["words"]), 2)
        self.assertEqual(pair["words"][1], {"bbox": [30, 12, 40, 22], "confidence": 91})
        self.assertIsNone(put(document(), extra[0]).ocr_readings)
        doc._crnn.read_many.assert_called_once()

    def test_missing_boxes_are_not_guessed_and_differences_can_span_words(self):
        pair = compare("מחר בא החורף", "מחר באהחורף", True, [])
        self.assertNotIn("words", pair)
        self.assertEqual(pair["differences"], [{"tesseract": [1, 3], "crnn": [1, 2]}])
        self.assertTrue(_is_ocr_readings(pair))
        self.assertFalse(_is_ocr_readings({**pair, "words": []}))
        pair["differences"][0]["crnn"][0] = 0
        self.assertFalse(_is_ocr_readings(pair))
        self.assertIsNone(compare("א ב", "א   ב", True, []))
        self.assertIsNone(compare("א ב", "", False, []))

    def test_repeated_words_and_absent_confidence(self):
        words = [(w, -1, [1, 2, 3, 4]) for w in "א ב א".split()]
        pair = compare("א ב א", "א ג א", True, words)
        self.assertEqual(pair["differences"], [{"tesseract": [1, 2], "crnn": [1, 2]}])
        self.assertNotIn("confidence", pair["words"][1])
        self.assertTrue(_is_ocr_readings(pair))
        pair["words"][1]["confidence"] = 103
        self.assertFalse(_is_ocr_readings(pair))

    def test_extract_is_opt_in_and_only_adds_evidence(self):
        fake = [sys.executable, str(Path(__file__).parent / "synth" / "fake_tesseract.py")]
        pdf = make_pdf([PdfPage(images=[(0, 0, 595, 842)], image_gray=0xFF)])
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"FAKE_TESSDATA": directory}):
            os.environ.pop("TESSDATA_PREFIX", None)
            (Path(directory) / "heb.traineddata").write_bytes(b"fake heb model")
            options = dict(tesseract=fake, ocr_model="heb", check_numbers=False, repairs=False)
            baseline = heocr.extract(pdf, **options)
            with patch("heocr.ocr.crnn.CrnnReader") as constructor:
                reader = constructor.return_value
                reader.sha256 = "0" * 64
                reader.version = "test"
                reader.read_many.side_effect = lambda cuts, **kw: [LineReading("ירד גשם") for _ in cuts]
                options.update(crnn_model="local.onnx", crnn_sha256=reader.sha256)
                plain = heocr.extract(pdf, **options)
                calls = reader.read_many.call_count
                reader.read_many.reset_mock()
                both = heocr.extract(pdf, ocr_keep_readings=True, **options)
                self.assertEqual(calls, reader.read_many.call_count)
        self.assertNotIn("ocr_readings", plain.to_json())
        self.assertEqual((plain.text, plain.markdown, plain.to_docx()), (both.text, both.markdown, both.to_docx()))
        data = json.loads(both.to_json())
        self.assertTrue(data["options"]["ocr"].pop("keep_readings"))
        first = [x.text for b in baseline.blocks for x in b.lines or ()]
        pairs = [x.pop("ocr_readings") for b in data["blocks"] for x in b["lines"]]
        self.assertTrue(pairs)
        self.assertEqual([p["tesseract"] for p in pairs], first)
        self.assertEqual([x.ocr_readings for b in both.blocks for x in b.lines], pairs)
        self.assertEqual(data, plain.to_dict())
        with self.assertRaisesRegex(ValueError, "needs OCR"):
            heocr.extract(pdf, ocr=False, ocr_keep_readings=True)
