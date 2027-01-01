"""Invented letterheads and digits."""

import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

import heocr
from heocr.repairs import OCR_LOGO_MARK
from heocr.ocr.header_graphic import above_heading
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
from heocr.pdf.reader import _ordinary_reading
from tests.synth.pdf import PdfPage, lines_block, make_pdf


def heading():
    def line(text, box, confidence):
        parts = text.split()
        x, y, r, b = box
        step = (r - x) // len(parts)
        words = [OcrWord(t, [x + i * step, y, x + (i + 1) * step, b], confidence) for i, t in enumerate(parts)]
        return OcrLine(text, box, [confidence] * len(parts), words=words)

    return [line("7", [100, 10, 300, 110], 18),
            line("בית האור", [30, 135, 370, 168], 94),
            line("LIGHT HOUSE", [20, 180, 380, 210], 93)]


def graphic():
    image = Image.new("L", (400, 240), 255)
    draw = ImageDraw.Draw(image)
    draw.polygon([(100, 75), (200, 10), (300, 75)], fill=0)
    draw.rectangle((100, 63, 299, 77), fill=0)
    for x in (100, 185, 270):
        draw.rectangle((x, 77, x + 29, 109), fill=0)
    for y in (135, 180):
        for x in range(30, 370, 18):
            draw.rectangle((x, y, x + 10, y + 30), fill=0)
    return image


class LogoTest(unittest.TestCase):
    def test_option_keeps_ordinary_page_reader(self):
        data = make_pdf([PdfPage(lines=lines_block(["ההר הירוק מעל הכפר הקטן"] * 6))])
        for options, enabled in (({}, False), ({"ocr_logo_marks": True}, True),
                                 ({"ocr_logo_marks": True, "repairs": False}, False)):
            with self.subTest(options=options):
                doc = heocr.extract(data, **options)
                self.assertEqual(doc.options["ocr"].get("logo_marks", False), enabled)
                self.assertTrue(_ordinary_reading(doc))

    def test_region_repairs_and_log(self):
        page = PdfPage(lines=lines_block(["ההר הירוק מעל הכפר הקטן"] * 6, top=650),
                       rasters=[(240, 768, 96, 57.6, graphic())])
        data = make_pdf([page])
        engine = Mock(version="invented", lang="heb+eng", psm=3, route=None)
        engine.recognize.side_effect = lambda *a, **kw: OcrResult(heading())
        with (patch("heocr.pdf.reader.engine_for", return_value=engine),
              patch("heocr.pdf.reader._ocr_number_engine", return_value=None)):
            for options, enabled in (({}, False), ({"ocr_logo_marks": True}, True),
                                     ({"ocr_logo_marks": True, "repairs": False}, False)):
                with self.subTest(options=options):
                    doc = heocr.extract(data, **options)
                    block = next(b for b in doc.blocks if "from_image_region" in b.flags)
                    caption = "בית האור\nLIGHT HOUSE"
                    if enabled:
                        self.assertEqual((block.repairs[0]["from"], block.repairs[0]["to"]), OCR_LOGO_MARK.example)
                    self.assertEqual(block.text, caption if enabled else "7\n" + caption)
                    self.assertEqual(block.repairs, [{"rule": "ocr_logo_mark", "from": "7\n",
                                                      "to": "", "count": 1}] if enabled else [])

    def test_branching_mark(self):
        self.assertTrue(above_heading(graphic(), heading()))

    def test_real_digit_and_bar(self):
        image = Image.new("L", (400, 240), 255)
        draw = ImageDraw.Draw(image)
        draw.line([(100, 22), (279, 22), (176, 102)], fill=0, width=24)
        self.assertFalse(above_heading(image, heading()))
        draw.rectangle((100, 10, 299, 109), fill=0)
        self.assertFalse(above_heading(image, heading()))

    def test_keep_uncertain_context_and_confirmed_numbers(self):
        mark, upper, lower = heading()
        for lines in ([mark, upper], [mark, upper, upper],
                      [replace(mark, number_readings=[{}]), upper, lower],
                      [replace(mark, words=[replace(mark.words[0], confidence=91)]), upper, lower],
                      [mark, replace(upper, paragraph=("1", "2")), lower],
                      [mark, upper, replace(lower, bbox=[0, 180, 160, 210])]):
            with self.subTest(lines=lines):
                self.assertFalse(above_heading(graphic(), lines))
