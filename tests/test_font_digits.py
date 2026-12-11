"""Digits whose text map (ToUnicode) the embedded font's own cmap contradicts (heocr.pdf.fontdigits).

The fixture font draws each digit as a rectangle of its own size; the PDF's ToUnicode map is right,
swaps digit glyphs, or maps an extra alternate glyph to a digit. Every number here is invented."""

import unittest
from types import SimpleNamespace
from unittest import mock

import pypdfium2 as pdfium
import pypdfium2.raw as raw

import heocr
from heocr.pdf import reader
from heocr.pdf.fontdigits import DigitFonts, contradicted_digits
from tests.synth.truetype_digits import ALT_TWO_GLYPH, DIGIT_GLYPH, SLASH_GLYPH, digit_pdf

LINES = ["7031 4250", "96 18"]
# Not one-to-one, as the producers' maps are: the glyphs of 2 and 5 both decode as 0, and 0's as 5.
SWAPPED = {DIGIT_GLYPH["2"]: "0", DIGIT_GLYPH["0"]: "5", DIGIT_GLYPH["5"]: "0"}
# 9 drawn with 6's rectangle: two digit glyphs of one size, which their boxes cannot tell apart.
SAME_SIZE = {"9": "6"}
NINES = ["2 19", "19 3", "19 1", "19 7"]  # the 9s' glyph is the only one of its size drawn
SIXES = ["2 96", "96 3", "96 1", "96 7"]  # one glyph box for two digits


def font_check(body: bytes) -> set[str]:
    pdf = pdfium.PdfDocument(body)
    page = pdf[0]
    textpage = page.get_textpage()
    try:
        text = textpage.get_text_range()
        font = raw.FPDFTextObj_GetFont(raw.FPDFText_GetTextObject(textpage, 0))
        return contradicted_digits(raw, font, sorted({ord(ch) for ch in text if ch.isdigit()}))
    finally:
        textpage.close()
        page.close()
        pdf.close()


class FakeDigitsEngine:
    """An OCR engine that reads every crop as ``reading``, confidently."""

    def __init__(self, reading: str) -> None:
        self.reading, self.calls = reading, 0

    def recognize(self, image, dpi=None, psm=None):
        self.calls += 1
        return SimpleNamespace(lines=[SimpleNamespace(text=self.reading)], mean_confidence=90.0)


class FontDigitsTest(unittest.TestCase):
    def test_a_right_map_is_not_contradicted(self) -> None:
        self.assertEqual(font_check(digit_pdf(LINES)), set())

    def test_swapped_digit_glyphs_are_contradicted(self) -> None:
        self.assertEqual(font_check(digit_pdf(LINES, tounicode=SWAPPED)), {"0", "5"})

    def test_an_alternate_glyph_of_the_same_digit_is_not_a_swap(self) -> None:
        body = digit_pdf(LINES, glyphs={"2": ALT_TWO_GLYPH}, tounicode={ALT_TWO_GLYPH: "2"})
        self.assertEqual(font_check(body), set())

    def test_the_reader_keeps_a_right_layer(self) -> None:
        doc = heocr.extract(digit_pdf(LINES), ocr=False)
        self.assertIn("7031", doc.text)
        self.assertNotIn("font_digits_contradict_text_map", doc.pages[0].flags)
        self.assertEqual(doc.font_maps, [])

    def test_macintosh_subset_slots_do_not_override_a_valid_text_map(self) -> None:
        doc = heocr.extract(digit_pdf(LINES, mac_slots=True), ocr=False)
        self.assertEqual(doc.text.split(), "7031 4250 96 18".split())
        self.assertEqual(doc.font_maps, [])
        self.assertNotIn("font_digits_contradict_text_map", doc.pages[0].flags)


class GlyphDigitsTest(unittest.TestCase):
    def test_each_digit_is_read_from_its_glyph(self) -> None:
        doc = heocr.extract(digit_pdf(LINES, tounicode=SWAPPED), ocr=False)
        page = doc.pages[0]
        self.assertIn("7031 4250", doc.text)
        self.assertIn("96 18", doc.text)
        self.assertIn("font_digits_contradict_text_map", page.flags)
        self.assertEqual(page.page_class, "T1")
        self.assertEqual(page.signals["text_layer_misdrawn_digits"], sum(ch.isdigit() for line in LINES for ch in line))
        self.assertEqual(page.signals["misdrawn_digits_by_glyph"], 4)  # two 0s, the 2 and the 5
        logged = [r for b in doc.blocks for r in b.repairs if r["rule"] == "font_digit_glyphs"]
        self.assertEqual(sum(r["count"] for r in logged), 4)
        [record] = doc.font_maps
        self.assertEqual(record["rule"], "font_digit_glyphs")
        self.assertEqual(record["map"]["0"], {"2": 1, "5": 1})  # the layer's 0s were a 2 and a 5
        self.assertEqual(record["map"]["5"], {"0": 2})
        self.assertEqual(record["map"]["7"], {"7": 1})
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_glyph_that_is_no_digit_is_the_character_the_font_has_for_it(self) -> None:
        # the 2 (decoded as 0) shows the font contradicts its map; the slash decodes as 8
        doc = heocr.extract(digit_pdf(["2 14/37"], tounicode={**SWAPPED, SLASH_GLYPH: "8"}), ocr=False)
        self.assertIn("2 14/37", doc.text)
        [record] = doc.font_maps
        self.assertEqual(record["map"]["8"], {"/": 1})

    def test_repairs_off_keeps_the_layer_and_flags_the_page(self) -> None:
        doc = heocr.extract(digit_pdf(LINES, tounicode=SWAPPED), ocr=False, repairs=False)
        self.assertIn("7531 4005", doc.text)  # as the text map has it
        self.assertIn("font_digits_contradict_text_map", doc.pages[0].flags)
        self.assertEqual(doc.pages[0].signals["misdrawn_digits_by_glyph"], 0)

    def test_glyphs_of_one_size_without_ocr_stay_unmapped_and_the_page_stays_on_the_layer(self) -> None:
        doc = heocr.extract(digit_pdf(LINES, tounicode=SWAPPED, same_size=SAME_SIZE), ocr=False)
        page = doc.pages[0]
        self.assertIn("7031 4250", doc.text)
        self.assertIn("\ufffd\ufffd 18", doc.text)
        self.assertEqual(page.signals["misdrawn_digits_unresolved"], 2)
        self.assertIn("text_layer_unmapped_glyphs", page.flags)
        self.assertEqual(page.page_class, "T1")  # not sent to whole-page OCR
        self.assertEqual(heocr.validate(doc.to_dict()), [])


class OcrDigitsTest(unittest.TestCase):
    def extract(self, lines: list[str], engine: FakeDigitsEngine):
        with mock.patch.object(reader, "number_engine_for", return_value=engine):
            return heocr.extract(digit_pdf(lines, tounicode=SWAPPED, same_size=SAME_SIZE))

    def test_a_glyph_learned_from_three_readings_needs_no_more(self) -> None:
        engine = FakeDigitsEngine("19")
        doc = self.extract(NINES, engine)
        page = doc.pages[0]
        for line in NINES:
            self.assertIn(line, doc.text)
        self.assertEqual(engine.calls, 3)  # the fourth 19 takes the learned glyph
        self.assertEqual(page.signals["misdrawn_digit_crops"], 3)
        self.assertNotIn("misdrawn_digits_unresolved", page.signals)
        [record] = doc.font_maps
        self.assertEqual(record["by_ocr"]["9"], {"9": 4})

    def test_one_glyph_box_read_as_two_digits_is_not_learned(self) -> None:
        engine = FakeDigitsEngine("96")
        doc = self.extract(SIXES, engine)
        for line in SIXES:
            self.assertIn(line, doc.text)
        self.assertEqual(engine.calls, 4)  # each 96 is read on its own

    def test_a_reading_the_glyph_does_not_allow_is_not_taken(self) -> None:
        doc = self.extract(SIXES[:1], FakeDigitsEngine("11"))
        self.assertIn("2 \ufffd\ufffd", doc.text)

    def test_past_the_page_cap_digits_stay_unmapped(self) -> None:
        engine = FakeDigitsEngine("96")
        with mock.patch.object(reader, "UNSURE_RUNS_PAGE_MAX", 1):
            doc = self.extract(SIXES, engine)
        page = doc.pages[0]
        self.assertEqual(engine.calls, 1)
        self.assertEqual(page.signals["misdrawn_digit_tokens_capped"], 3)
        self.assertEqual(page.signals["misdrawn_digits_unresolved"], 6)
        self.assertEqual(page.page_class, "T1")

    def test_no_reading_once_the_time_is_up(self) -> None:
        body = digit_pdf(SIXES, tounicode=SWAPPED, same_size=SAME_SIZE)
        doc = heocr.extract(body, ocr=False)
        doc.options["repairs"], doc._deadline = True, 0.0
        pdf = pdfium.PdfDocument(body)
        page = pdf[0]
        try:
            fonts = DigitFonts()
            text = reader.page_text(page, digit_fonts=fonts)
            engine = FakeDigitsEngine("96")
            with mock.patch.object(reader, "number_engine_for", return_value=engine):
                settled = reader._settle_unsure_digits(doc, page, text, fonts)
        finally:
            page.close()
            pdf.close()
        self.assertEqual(engine.calls, 0)
        self.assertEqual(settled["misdrawn_digits_unresolved"], 8)


if __name__ == "__main__":
    unittest.main()
