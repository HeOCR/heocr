"""Invented glyph geometry and scripted OCR for RTL numeric lists."""

from dataclasses import replace
from io import BytesIO
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

import heocr
from heocr import repairs
from heocr.models import LINE_READER
from heocr.ocr.crnn import LineReading
from heocr.ocr.rtl_number_commas import restore
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord


BEFORE, AFTER = repairs.OCR_RTL_NUMBER_COMMAS.example


def fixture(*, side="left", gaps=10, trailing=False, y=0):
    image = Image.new("L", (210, 42), 245)
    draw = ImageDraw.Draw(image)
    words = []
    for i, token in enumerate(("78", "62", "51", "47")):
        x = 16 + i * (26 + gaps)
        comma = i > 0 or trailing
        lead = 6 if comma and side == "left" else 0
        for start in (x + lead, x + lead + 8):
            draw.rectangle((start, 8, start + 4, 22), fill=18)
        if comma:
            start = x if side == "left" else x + 18
            draw.rectangle((start, 20, start + 2, 24), fill=18)
        words.append(OcrWord(token + ("," if comma else ""), [x, y + 8, x + 26, y + 26], 95))
    words.reverse()
    return image, words


class RtlNumberCommasTest(unittest.TestCase):
    def test_visual_list_boundaries_and_order(self):
        image, words = fixture()
        self.assertEqual(restore(BEFORE, words, image), AFTER)
        self.assertEqual(restore(AFTER, list(reversed(words)), image), AFTER)
        self.assertEqual(restore(AFTER.replace(" ", "  "), words, image), AFTER.replace(" ", "  "))
        image, words = fixture(trailing=True)
        self.assertEqual(restore(BEFORE + ",", words, image), AFTER + ",")

    def test_close_grouping_and_commas_on_the_other_side(self):
        for settings in ({"side": "right"}, {"gaps": 2}):
            with self.subTest(settings=settings):
                image, words = fixture(**settings)
                self.assertEqual(restore(BEFORE, words, image), BEFORE)

    def test_disagreeing_digits_or_punctuation_and_unconfirmed_layout(self):
        image, words = fixture()
        for text in ("51,48, 62, 78", "51,47 62, 78", "+51,47, 62, 78", "51.47, 62, 78",
                     "51,47, 62, 78%", "שורה 51,47, 62, 78"):
            self.assertEqual(restore(text, words, image), text)
        self.assertEqual(restore(BEFORE, [replace(words[0], unconfirmed=True), *words[1:]], image), BEFORE)
        self.assertEqual(restore(BEFORE, [replace(words[0], text="47"), *words[1:]], image), BEFORE)

    def test_scanned_page_requires_opt_in_and_repairs(self):
        image = Image.new("L", (210, 260), 245)
        draw = ImageDraw.Draw(image)
        hebrew = "כותרת"
        draw.rectangle((130, 12, 187, 25), fill=18)
        lines = [OcrLine(hebrew, [130, 12, 188, 26], [95], words=[OcrWord(hebrew, [130, 12, 188, 26], 95)])]
        for y in (48, 90, 132, 174):
            strip, words = fixture(y=y)
            image.paste(strip, (0, y))
            lines.append(OcrLine(" ".join(word.text for word in words), [16, y + 8, 152, y + 26],
                                 [95] * len(words), words=words))
        raster = BytesIO()
        image.save(raster, "PNG", dpi=(300, 300))
        for enabled, repairs, wanted in ((False, True, False), (True, True, True), (True, False, False)):
            with self.subTest(enabled=enabled, repairs=repairs):
                engine = Mock(lang="heocr_modern_measured", route=None, version="tesseract fixture", psm=3)
                engine.recognize.return_value = OcrResult(lines)
                reader = Mock(sha256=LINE_READER.sha256, alphabet=tuple(hebrew + BEFORE), version="fixture", settles_words=False)
                reader.read_many.return_value = [LineReading(hebrew)] + [LineReading(BEFORE)] * (len(lines) - 1)
                with (patch("heocr.pdf.reader.engine_for", return_value=engine),
                      patch("heocr.ocr.crnn.line_reader_for", return_value=reader),
                      patch("heocr.ocr.crnn.ordered_as", side_effect=lambda reading, *_, **__: reading),
                      patch("heocr.pdf.reader._taken_by_camera", return_value=False),
                      patch("heocr.pdf.reader.short_for_ink", return_value=(False, 0))):
                    doc = heocr.extract(raster.getvalue(), ocr_rtl_number_commas=enabled, repairs=repairs,
                                        check_numbers=False, ocr_try_turns=False, ocr_recover_lines=False)
                activated = [r for block in doc.blocks for r in block.repairs if r["rule"] == "ocr_rtl_number_commas"]
                self.assertEqual(bool(activated), wanted)
                self.assertEqual(doc.text.count(AFTER), 4 if wanted else 0)
                self.assertEqual(doc.options["ocr"].get("rtl_number_commas", False), enabled)
                self.assertEqual(heocr.validate(doc.to_dict()), [])
