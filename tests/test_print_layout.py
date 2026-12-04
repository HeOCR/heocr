"""The deliberate old-print route shares PR C's reader and the photo layout."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image, ImageDraw

import heocr
from heocr.contract import Document
from heocr.models import PRINT_LINE_READER
from heocr.ocr import crnn, pieces
from heocr.ocr.ink_padding import InkPadding, without_mark_pieces
from heocr.ocr.tesseract import OcrLine, OcrWord
from heocr.pdf import reader


class PaddingTest(unittest.TestCase):
    def test_mark_piece_in_the_line_stays_with_its_letters(self):
        line = pieces.Piece((100, 50), 176, 20, 0.0)
        mark = pieces.Piece((64, 61), 10, 5, 0.0)
        verse_number = pieces.Piece((184, 58), 11, 6, 0.0)
        page_number = pieces.Piece((100, 18), 12, 6, 0.0)
        heading = pieces.Piece((80, 36), 64, 16, 0.0)
        named = [line, mark, verse_number, page_number, heading]
        self.assertEqual(without_mark_pieces(named), [line, verse_number, page_number, heading])

    def test_detached_points_can_expand_a_cut_without_taking_the_neighbour(self):
        image = Image.new("L", (200, 120), 255)
        draw = ImageDraw.Draw(image)
        lines = [pieces.Piece((100, y), 150, 20, 0.0) for y in (25, 60, 93)]
        for y in (25, 60, 93):
            for x in range(33, 165, 16):
                draw.rectangle((x, y-7, x+7, y+7), fill=0)
        normal, _ = pieces.cut(image, lines[1], pieces._near(lines, 1))
        self.assertEqual(InkPadding(image, lines).crop(1).tobytes(), normal.tobytes())
        for x in (36, 52, 68):
            draw.rectangle((x, 74, x+3, 76), fill=0)
        expanded = InkPadding(image, lines).crop(1)
        self.assertGreater(expanded.height, normal.height)
        self.assertEqual(expanded.crop((0, expanded.height-3, expanded.width, expanded.height)).histogram()[0], 12)
        self.assertLess(expanded.height, 32)  # the next line's body starts 26 pixels below the centre


class PrintLayoutTest(unittest.TestCase):
    def test_switch_only_accepts_an_explicit_old_or_pointed_model(self):
        source = b"<p>sample</p>"
        self.assertNotIn("print_layout", heocr.extract(source).options["ocr"])
        for model in ("old-print", "pointed"):
            self.assertTrue(heocr.extract(source, ocr_model=model, ocr_print_layout=True).options["ocr"]["print_layout"])
        for model in ("auto", "modern-documents", "modern-literature"):
            with self.subTest(model=model), self.assertRaisesRegex(ValueError, "needs OCR with a named"):
                heocr.extract(source, ocr_model=model, ocr_print_layout=True)

    def test_failed_print_reader_leaves_the_ordinary_page_to_the_caller(self):
        doc = self.document()
        doc._crnn = None
        with patch.object(pieces, "detector_for") as detect:
            chosen = reader._ocr_print_pieces(doc, 1, None, 150, 90, "T5", {}, reader.PageText(), [], None, None)
        self.assertFalse(chosen)
        detect.assert_not_called()

    def test_the_existing_photo_order_receives_lines_read_from_guarded_crops(self):
        doc = self.document()
        image = Image.new("L", (120, 60), 255)
        piece = pieces.Piece((60, 22), 96, 12, 0.0)
        mark = pieces.Piece((68, 29), 6, 4, 0.0)
        box = [12, 16, 108, 28]
        line = OcrLine("שלום", box, [94.0], ("1", "0"), [OcrWord("שלום", box, 94.0)])
        detector = SimpleNamespace(find=lambda image: [piece, mark])
        with patch.object(pieces, "detector_for", return_value=detector), \
                patch.object(reader, "engine_for", return_value=SimpleNamespace(psm=3)), \
                patch.object(crnn, "read_pieces", return_value=[(line, 0)]) as read, \
                patch.object(reader, "_pieces_to_blocks", return_value=(4, False)) as blocks:
            chosen = reader._ocr_print_pieces(doc, 1, None, 120, 60, "T5", {}, reader.PageText(), [],
                                              (image, 1.0), None)
        self.assertTrue(chosen)
        self.assertEqual(read.call_args.args[2], [piece])
        self.assertEqual(read.call_args.kwargs["crop"](0).mode, "L")
        self.assertTrue(blocks.call_args.kwargs["photo_order"])
        self.assertIn("ocr_print_pieces", doc.pages[0].flags)

    def document(self):
        doc = Document(sha256="0"*64, size=1, format="png", format_evidence="")
        doc._ocr_settings = {"model": "heocr_pointed", "line_reader": True, "print_layout": True}
        doc._crnn = SimpleNamespace(sha256=PRINT_LINE_READER.sha256, version="print line reader")
        return doc
