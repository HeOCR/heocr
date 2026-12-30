"""Invented glyph geometry and scripted OCR for RTL numeric lists."""

from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

import heocr
from heocr import repairs
from heocr.contract import Block, Line, Page
from heocr.models import LINE_READER, TABLE_LINE_READER
from heocr.ocr.crnn import CrnnReader, LineReading, reread_lines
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
    def refused_cell(self, text="78 ,62 ,51 ,47", *, raw="47, 51, 62, 78", repairs=True, whole_rows=False,
                     model=TABLE_LINE_READER, **settings):
        image, words = fixture(**settings)
        words = [replace(w, text=w.text.rstrip(",") if i == 0 else "," + w.text.rstrip(","))
                 for i, w in enumerate(reversed(words))]
        line = OcrLine(text, [0, 0, *image.size], [95] * len(words), words=words)
        reader = Mock(spec=CrnnReader, sha256=model.sha256, settles_words=True, alphabet=tuple("0123456789, "))
        reader.read_many.side_effect = lambda crops, gated=True, **kw: [None if gated else LineReading(raw, confidence=.8)]
        doc = SimpleNamespace(_crnn=reader, _deadline=None, options={"repairs": repairs})
        return reread_lines(doc, image, [line], whole_rows=whole_rows)

    def test_cell_refusal_needs_both_printed_commas_and_exact_reverse_reading(self):
        result = self.refused_cell()
        self.assertIsNotNone(result)
        self.assertEqual(result[0].text, "47, 51, 62, 78")
        self.assertEqual(result[0].confidence, .8)
        for change in ({"raw": "47, 51, 63, 78"}, {"raw": "47, 62, 51, 78"}, {"side": "right"},
                       {"gaps": 2}, {"repairs": False}, {"whole_rows": True}, {"model": LINE_READER}):
            with self.subTest(change=change):
                self.assertIsNone(self.refused_cell(**change))

    def test_cell_refusal_leaves_other_number_forms_and_hebrew_alone(self):
        for text, raw in (("78–92", "92–78"), ("12/03/2024", "2024/03/12"), ("-1,234.56", "234.56, -1"),
                          ("1 ,234 ,567 ,890", "890, 567, 234, 1"), ("פריטים 78 ,62 ,51 ,47", "47, 51, 62, 78 פריטים"),
                          ("78, 62, 51, 47", "47, 51, 62, 78"), ("78 ,62 ,51", "51, 62, 78")):
            with self.subTest(text=text):
                self.assertIsNone(self.refused_cell(text, raw=raw))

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
        for text, expected in (("5, 6, 8,7, 10", "5, 6, 7, 8, 10"), ("גוש: 5, 9,8,7, 10, 11", "גוש: 5, 7, 8, 9, 10, 11"), ("חלקות 4, 505,504,503,502,501, 9", "חלקות 4, 501, 502, 503, 504, 505, 9"), ("חלקות 14,13,12,11", "חלקות 11, 12, 13, 14"),
                               ("חלקות 5, 6, 1804,1803, 7", "חלקות 5, 6, 1803, 1804, 7"), ("חלקות 5, 6, 1804,803, 9", "חלקות 5, 6, 803, 1804, 9"), ("98, 99, 101,100,99", "98, 99, 99, 100, 101"),
                               ("1801 ,1802 ,1804,1803 ,1805", "1801 ,1802 ,1803 ,1804 ,1805"), ("5, 6, 8,7, 12,345", "5, 6, 7, 8, 12,345")):
            with self.subTest(text=text):
                self.assertEqual(falling_apart(text), expected)

    def test_numbers_that_can_be_one_or_are_printed_tight_stay(self):
        for text in ("5, 6, 812,811, 9", "5, 6, 987,654,321, 9", "5, 6, 987,654,321,210, 9", "5, 6, 7,8,9, 10", "5, 6, 7,7, 10", "5, 6, 9,7,8, 10", "Sections 5, 6, 8,7, 10", "חלקות 5, 6, 8,7, 10 of Block 9", "סעיפים 5, 6, 8,7, 10 é", "5, 6, 7, 8, 12,3.5", "5, 6, 7, 1/9,8", "גוש 8,7", "5, 6, 7"):
            with self.subTest(text=text):
                self.assertEqual(falling_apart(text), text)

    def test_each_change_is_on_record_and_tables_are_left(self):
        def block(kind="text", engine="crnn", source="ocr", **line):
            text = "חלקות 5, 6, 8,7, 9"
            return Block(kind, text, page=0, source=source, ocr={"engine": engine}, lines=[Line(text, [0, 0, 90, 12], _words=((text, 90.0),), **line)])

        found = block()
        others = [block("table"), block(engine="tesseract"), block(source="text"), block(_inserted=True), block(number_boxes=[[0, 0, 9, 12]])]
        apply_falling([found, *others])
        self.assertEqual((found.text, found.lines[0].text), ("חלקות 5, 6, 7, 8, 9",) * 2)
        self.assertEqual([(r["rule"], r["count"]) for r in found.repairs], [("ocr_falling_list_numbers", 1)])
        for other in others:
            self.assertEqual((other.text, other.lines[0].text, other.repairs), ("חלקות 5, 6, 8,7, 9", "חלקות 5, 6, 8,7, 9", []))
        joined, apart = block(), block()
        joined.text, apart.text = "גוש: חלקות 5, 6, 8,7, 9 בתל אביב", "חלקות"  # the paragraph isn't its lines one under the other
        apply_falling([joined, apart])
        self.assertEqual((joined.text, joined.lines[0].text), ("גוש: חלקות 5, 6, 7, 8, 9 בתל אביב", "חלקות 5, 6, 7, 8, 9"))
        self.assertEqual((apart.text, apart.lines[0].text, apart.repairs), ("חלקות", "חלקות 5, 6, 8,7, 9", []))

    def test_the_numbers_of_a_line_without_words_must_agree(self):
        # Turned, a number may not stand before a lower one: the list falls, or a number was misread ("7,3" for "7,8").
        for text in ("5, 6, 7,3, 9", "5, 6, 9,1, 10", "30, 20,10, 5", "20, 12,11, 5", "5, 6, 8,7, 10, 9,1", "5, 6, 9,8, 7"):
            with self.subTest(text=text):
                self.assertEqual(falling_apart(text), text)
        self.assertEqual(falling_apart("5, 6, 7,3, 9 בגוש"), "5, 6, 3, 7, 9 בגוש")  # words show it
        self.assertEqual(falling_apart("13,12, 12,345, 12,346"), "12, 13, 12,345, 12,346")  # an amount is one number
        self.assertEqual(falling_apart("120, 122,121, 127,126,125,124,123, 128"), "120, 122,121, 123, 124, 125, 126, 127, 128")  # or two

    def test_a_list_that_goes_on_from_latin_words_stays(self):
        numbers, fixed = "5, 6, 8,7, 9", "5, 6, 7, 8, 9"

        def read(*blocks):
            """The number lines after the repair. Each block: its page and lines, or a table's."""
            made = [Block("table" if page is None else "text", "\n".join(texts), page=page or 0, source="ocr", ocr={"engine": "crnn"},
                          lines=[Line(text, [0, 0, 90, 12], _words=((text, 90.0),)) for text in texts]) for page, *texts in blocks]
            apply_falling(made)
            return [line.text for block in made if block.kind != "table" for line in block.lines if not line.text.strip("0123456789, ")]

        for name, blocks in {"the line before": [(0, "Sections", numbers)], "two lines before": [(0, "Sections", numbers, numbers)],
                             "the block before": [(0, "חלקות and Sections"), (0, numbers)], "the line after": [(0, "חלקות", numbers, "of the Law")],
                             "the block after": [(0, numbers), (0, "of the Law חוק")], "Hebrew before, Latin after": [(0, "חלקות", numbers), (0, "of the Law")],
                             "no letters on the page": [(0, numbers), (1, "חלקות")], "letters in a table only": [(None, "חלקות"), (0, numbers)]}.items():
            with self.subTest(name):
                self.assertEqual(set(read(*blocks)), {numbers})
        for name, blocks in {"Hebrew before": [(0, "Sections חלקות", numbers)], "Hebrew after": [(0, numbers, "בגוש of")], "Hebrew around": [(0, "חלקות"), (0, numbers), (0, "בגוש")],
                             "Latin on another page": [(0, "Sections"), (1, "חלקות", numbers), (2, "of the Law")], "Latin in a table": [(None, "Sections"), (0, numbers, "בגוש")]}.items():
            with self.subTest(name):
                self.assertEqual(read(*blocks), [fixed])
        mixed = [Block("text", text, page=0, source="ocr", ocr={"engine": "crnn"}, lines=[Line(text, [0, 0, 90, 12], _words=((text, 90.0),))]) for text in ("Law", "8,7, 9, 10 חלקות", "8,7, 9, 10 חלקות", "of the Law")]
        apply_falling(mixed)  # the second list stands between Hebrew words
        self.assertEqual([block.text for block in mixed], ["Law", "8,7, 9, 10 חלקות", "7, 8, 9, 10 חלקות", "of the Law"])

    def test_a_page_read_in_pieces_is_repaired_too(self):
        def in_pieces(doc, index, page, width, height, *_, **__):
            doc._rtl = True
            line = Line("חלקות 5, 6, 8,7, 9", [0, 0, 90, 12], _words=(("חלקות 5, 6, 8,7, 9", 90.0),))
            doc.blocks.append(Block("text", line.text, page=index, bbox=[0, 0, 90, 12], source="ocr", ocr={"engine": "crnn"}, lines=[line], flags=["ocr_photo_pieces"]))
            doc.pages.append(Page(index, width, height, "T5", "ocr", {}, {"chars_total": 0, "chars_read": 0, "chars_ocr": 8, "status": "ocr"}, ["ocr_photo_pieces"]))

        image, raster = Image.new("L", (210, 260), 245), BytesIO()
        ImageDraw.Draw(image).rectangle((30, 100, 180, 130), fill=18)
        image.save(raster, "PNG", dpi=(300, 300))
        for on, text in ((True, "חלקות 5, 6, 7, 8, 9"), (False, "חלקות 5, 6, 8,7, 9")):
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
