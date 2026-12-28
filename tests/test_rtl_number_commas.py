"""Invented glyph geometry and scripted OCR for RTL numeric lists."""

from dataclasses import replace
from io import BytesIO
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

import heocr
from heocr import repairs
from heocr.contract import Block, Line, Page
from heocr.models import LINE_READER
from heocr.ocr.crnn import LineReading
from heocr.ocr.rtl_number_commas import apply_falling, falling_apart, restore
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

    def test_falling_numbers_can_be_no_single_number(self):
        for text, expected in (("5, 6, 8,7, 10", "5, 6, 7, 8, 10"), ("גוש: 5, 9,8,7, 10, 11", "גוש: 5, 7, 8, 9, 10, 11"), ("4, 505,504,503,502,501, 9", "4, 501, 502, 503, 504, 505, 9"), ("חלקות 14,13,12,11", "חלקות 11, 12, 13, 14"),
                               ("5, 6, 1804,1803, 7", "5, 6, 1803, 1804, 7"), ("5, 6, 1804,803, 9", "5, 6, 803, 1804, 9"), ("98, 99, 101,100,99", "98, 99, 99, 100, 101"),
                               ("1801 ,1802 ,1804,1803 ,1805", "1801 ,1802 ,1803 ,1804 ,1805"), ("5, 6, 8,7, 12,345", "5, 6, 7, 8, 12,345")):
            with self.subTest(text=text):
                self.assertEqual(falling_apart(text), expected)

    def test_numbers_that_can_be_one_or_are_printed_tight_stay(self):
        for text in ("5, 6, 812,811, 9", "5, 6, 987,654,321, 9", "5, 6, 987,654,321,210, 9", "5, 6, 7,8,9, 10", "5, 6, 7,7, 10", "5, 6, 9,7,8, 10", "Sections 5, 6, 8,7, 10", "5, 6, 7, 8, 12,3.5", "5, 6, 7, 1/9,8", "גוש 8,7", "5, 6, 7"):
            with self.subTest(text=text):
                self.assertEqual(falling_apart(text), text)

    def test_each_change_is_on_record_and_tables_are_left(self):
        def block(kind="text", engine="crnn", source="ocr", **line):
            text = "5, 6, 8,7, 9"
            return Block(kind, text, page=0, source=source, ocr={"engine": engine}, lines=[Line(text, [0, 0, 90, 12], _words=((text, 90.0),), **line)])

        found = block()
        others = [block("table"), block(engine="tesseract"), block(source="text"), block(_inserted=True), block(number_boxes=[[0, 0, 9, 12]])]
        apply_falling([found, *others])
        self.assertEqual((found.text, found.lines[0].text), ("5, 6, 7, 8, 9",) * 2)
        self.assertEqual([(r["rule"], r["count"]) for r in found.repairs], [("ocr_falling_list_numbers", 1)])
        for other in others:
            self.assertEqual((other.text, other.lines[0].text, other.repairs), ("5, 6, 8,7, 9", "5, 6, 8,7, 9", []))
        joined, apart = block(), block()
        joined.text, apart.text = "חלקות 5, 6, 8,7, 9 בגוש", "חלקות"  # the paragraph isn't its lines one under the other
        apply_falling([joined, apart])
        self.assertEqual((joined.text, joined.lines[0].text), ("חלקות 5, 6, 7, 8, 9 בגוש", "5, 6, 7, 8, 9"))
        self.assertEqual((apart.text, apart.lines[0].text, apart.repairs), ("חלקות", "5, 6, 8,7, 9", []))

    def test_a_page_read_in_pieces_is_repaired_too(self):
        def in_pieces(doc, index, page, width, height, *_, **__):
            doc._rtl = True
            line = Line("5, 6, 8,7, 9", [0, 0, 90, 12], _words=(("5, 6, 8,7, 9", 90.0),))
            doc.blocks.append(Block("text", line.text, page=index, bbox=[0, 0, 90, 12], source="ocr", ocr={"engine": "crnn"}, lines=[line], flags=["ocr_photo_pieces"]))
            doc.pages.append(Page(index, width, height, "T5", "ocr", {}, {"chars_total": 0, "chars_read": 0, "chars_ocr": 8, "status": "ocr"}, ["ocr_photo_pieces"]))

        image, raster = Image.new("L", (210, 260), 245), BytesIO()
        ImageDraw.Draw(image).rectangle((30, 100, 180, 130), fill=18)
        image.save(raster, "PNG", dpi=(300, 300))
        for on, text in ((True, "5, 6, 7, 8, 9"), (False, "5, 6, 8,7, 9")):
            with self.subTest(repairs=on), patch("heocr.pdf.reader._ocr_page_routed", side_effect=in_pieces):
                doc = heocr.extract(raster.getvalue(), repairs=on)
                self.assertEqual(doc.text.strip(), text)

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
                falling = [r for block in doc.blocks for r in block.repairs if r["rule"] == "ocr_falling_list_numbers"]
                self.assertEqual(bool(falling), repairs and not enabled)  # it needs no asking for, and leaves nothing to do twice
                self.assertEqual(doc.text.count(AFTER), 4 if repairs else 0)
                self.assertEqual(doc.options["ocr"].get("rtl_number_commas", False), enabled)
                self.assertEqual(heocr.validate(doc.to_dict()), [])
