"""Raised notes on text layers and scans, including false friends."""

from io import BytesIO
import unittest
from unittest.mock import Mock, patch

import heocr
from heocr.models import LINE_READER
from heocr.ocr.crnn import LineReading
from heocr.ocr.raised_numbers import _review_word
from heocr.ocr.tesseract import OcrResult
from heocr.pdf.lines import logical_text
from heocr.raised_numbers import UNCERTAIN
from tests.synth.raised_numbers import atoms, scan


class RaisedFigures(unittest.TestCase):
    def test_layer(self):
        for text, small, result in (
            ("915%", (0,), "15% 9"), ("135%", (0, 1), "5% 13"),
            ("112003", (0, 1), "2003 11"), ("93,450", (0,), "3,450 9"),
            ("15%9", (3,), "9 15%"), ("200311", (4, 5), "11 2003"),
        ):
            with self.subTest(text=text):
                self.assertEqual(logical_text(atoms(text, small))[0], "ב " + result)

    def test_plain_digits_powers_prices_fractions_and_units(self):
        for text, raised in (("915%", ()), ("103", (2,)), ("m2", (1,)), ("21st", (2, 3)),
                             ("21/3", (1, 2, 3)), ("4990", (2, 3)), ("120000", ())):
            with self.subTest(text=text):
                self.assertEqual(logical_text(atoms(text, raised)), logical_text(atoms(text, ())))
                image, rows = scan(text, raised)
                self.assertIsNone(_review_word(image, rows[1].words[-1], text))
        self.assertEqual(logical_text(atoms("915%", (0,), lift=0))[0], "ב 915%")

    def test_unclear_size_warns_only_on_the_text_layer(self):
        text, _, flags = logical_text(atoms("915%", (0,), height=21, lift=4))
        self.assertEqual(text, "ב 915%")
        self.assertIn(UNCERTAIN, flags)
        image, rows = scan(small_height=21)
        self.assertEqual(_review_word(image, rows[1].words[-1], "915%"), UNCERTAIN)

    def test_minor_units_and_notes_after_amounts(self):
        for text, small, expected in (
            ("₪5,71299", (6, 7), "₪5,71299"),
            ("5,71299₪", (5, 6), "5,71299₪"),
            ("₪5,7129", (6,), "9 ₪5,712"),
            ("₪5,712.2513", (9, 10), "13 ₪5,712.25"),
            ("5,71213", (5, 6), "13 5,712"),
            ("2.25%13", (5, 6), "13 2.25%"),
        ):
            with self.subTest(text=text):
                value, _, flags = logical_text(atoms(text, small))
                self.assertEqual(value, "ב " + expected)
                self.assertNotIn(UNCERTAIN, flags)

    def test_decimal_power_or_note(self):
        for text in ("2.253", "6.3852"):
            small = (len(text) - 1,)
            value, _, flags = logical_text(atoms(text, small))
            self.assertEqual(value, "ב " + text)
            self.assertIn(UNCERTAIN, flags)
            self.assertNotIn(UNCERTAIN, logical_text(atoms(text, ()))[2])
            image, rows = scan(text, small)
            self.assertEqual(_review_word(image, rows[1].words[-1], text), UNCERTAIN)

    def test_scan_keeps_both_ends_of_a_range_together(self):
        for text, small, expected in (("132001-2008", (0, 1), "2001-2008 13"),
                                      ("2001-200813", (9, 10), "13 2001-2008"),
                                      ("920%-25%", (0,), "20%-25% 9")):
            image, rows = scan(text, small)
            self.assertEqual(_review_word(image, rows[1].words[-1], text), expected)

    def test_scan_does_not_guess_a_dropped_digit(self):
        image, rows = scan()
        self.assertEqual(_review_word(image, rows[1].words[-1], "15%"), UNCERTAIN)

    def test_uncertain_scan_keeps_the_whole_number_without_a_warning(self):
        self.assert_scan(scan("1215%", (0, 1), small_height=21), "1215%")
        self.assert_scan(scan("1984", (0,), small_height=20), "1984")

        # A doubtful first part still stops the check before a plausible
        # note at the other end of the range.
        image, rows = scan("1984)-920%", (0, 1, 2, 3, 6), small_height=18)
        self.assertEqual(_review_word(image, rows[1].words[-1], "1984-920%"), UNCERTAIN)

    def test_old_figures_with_a_shared_top_stay_whole(self):
        for text, short in (("1876", (0,)), ("2358", (0, 1)), ("47.6", (0,)),
                            ("19741", (4,)), ("315%", (0,))):
            with self.subTest(text=text):
                self.assert_scan(scan(text, short, rise=0), text)

    def test_speck_below_a_digit_does_not_split_a_number(self):
        image, rows = scan("46", ())
        word = rows[1].words[-1]
        x, _, _, bottom = word.bbox
        image.putpixel((x + 24, bottom + 12), 0)
        word.bbox[3] = bottom + 13
        rows[1].bbox[3] = bottom + 13
        self.assert_scan((image, rows), "46")

    def test_note_must_clear_the_nearer_baseline_too(self):
        # One tall digit makes the first look high against the lowest foot.
        # The middle digit ends too close to the suspected note.
        image, rows = scan("347", (0,), small_height=16, rise=1)
        x, _, _, bottom = rows[1].words[-1].bbox
        image.paste(255, (x + 18, bottom - 3, x + 30, bottom))
        self.assert_scan((image, rows), "347")

    def test_raised_note_on_either_side_of_a_year(self):
        self.assert_scan(scan("81876", (0,)), "1876 8", changed=True)
        self.assert_scan(scan("18768", (4,)), "8 1876", changed=True)

    def test_scan_record(self):
        for enabled, height, expected in ((True, 15, "15% 9"), (False, 15, "915%"), (True, 21, "915%")):
            self.assert_scan(scan(small_height=height), expected, enabled=enabled,
                             changed=enabled and height == 15)

    def test_scan_prices_and_decimal_powers(self):
        self.assert_scan(scan("5,71299", (5, 6), prefix="₪ "), "₪ 5,71299")
        self.assert_scan(scan("5,71299", (5, 6)), "99 5,712", changed=True)
        self.assert_scan(scan("2.253", (4,)), "2.253")
        self.assert_scan(scan("2.253", (4,), prefix="₪ "), "₪ 3 2.25", changed=True)

    def assert_scan(self, fixture, expected, *, enabled=True, changed=False):
        image, rows = fixture
        buf = BytesIO()
        image.save(buf, "PNG", dpi=(192, 192))
        engine = Mock(lang="heocr_modern_measured", route=None, version="fixture", psm=3)
        engine.recognize.return_value = OcrResult(rows)
        reader = Mock(sha256=LINE_READER.sha256, alphabet=tuple("".join(r.text for r in rows)),
                      version="fixture", settles_words=False)
        reader.read_many.return_value = [LineReading(r.text) for r in rows]
        with (patch("heocr.pdf.reader.engine_for", return_value=engine),
              patch("heocr.ocr.crnn.line_reader_for", return_value=reader),
              patch("heocr.pdf.reader._taken_by_camera", return_value=False),
              patch("heocr.pdf.reader.short_for_ink", return_value=(False, 0))):
            doc = heocr.extract(buf.getvalue(), repairs=enabled, check_numbers=False,
                                ocr_try_turns=False, ocr_recover_lines=False)
        self.assertIn("השיעור היה " + expected, doc.text)
        self.assertEqual(doc.pages[0].signals.get("ocr_raised_number", 0), int(changed))
        for block in doc.blocks:
            self.assertNotIn(UNCERTAIN, block.flags)
            for line in block.lines or []:
                self.assertNotIn(UNCERTAIN, line.flags)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
