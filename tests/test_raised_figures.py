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

    def test_unclear_size_only_flags(self):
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

    def test_dropped_digit_is_flagged_without_guessing_its_value(self):
        image, rows = scan()
        self.assertEqual(_review_word(image, rows[1].words[-1], "15%"), UNCERTAIN)

    def test_scan_warning_needs_a_reliable_baseline(self):
        # The opening parenthesis in RTL is at the physical right.
        image, rows = scan("1984)", (0, 1, 2, 3), small_height=18)
        word = rows[1].words[-1]
        self.assertIsNone(_review_word(image, word, "(1984"))

        # A slightly short first digit and a low last one, on a small scan.
        image, rows = scan("1984", (0,), small_height=20)
        word = rows[1].words[-1]
        left, top, right, bottom = word.bbox
        image.paste(255, (left + 18, top + 22, right - 18, bottom))
        self.assertIsNone(_review_word(image, word, "1984"))

        image, rows = scan("15%", (0,), small_height=10)
        word = rows[1].words[-1]
        left, top, right, _ = word.bbox
        word.bbox = [left, top, right, top + 12]
        self.assertIsNone(_review_word(image, word, "15%"))

        # A suppressed warning must still stop the range check. Otherwise
        # the second part can suddenly be split when it was left intact.
        image, rows = scan("1984)-920%", (0, 1, 2, 3, 6), small_height=18)
        self.assertIsNone(_review_word(image, rows[1].words[-1], "1984-920%"))

    def test_scan_keeps_warning_for_two_raised_digits(self):
        image, rows = scan("1215%", (0, 1), small_height=21)
        self.assertEqual(_review_word(image, rows[1].words[-1], "1215%"), UNCERTAIN)

    def test_scan_record(self):
        for enabled, height, expected in ((True, 15, "15% 9"), (False, 15, "915%"), (True, 21, "915%")):
            self.assert_scan(scan(small_height=height), expected, enabled=enabled,
                             changed=enabled and height == 15, uncertain=height == 21)

    def test_scan_prices_and_decimal_powers(self):
        self.assert_scan(scan("5,71299", (5, 6), prefix="₪ "), "₪ 5,71299")
        self.assert_scan(scan("5,71299", (5, 6)), "99 5,712", changed=True)
        self.assert_scan(scan("2.253", (4,)), "2.253", uncertain=True)
        self.assert_scan(scan("2.253", (4,), prefix="₪ "), "₪ 3 2.25", changed=True)

    def assert_scan(self, fixture, expected, *, enabled=True, changed=False, uncertain=False):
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
        self.assertEqual(any(UNCERTAIN in b.flags for b in doc.blocks), uncertain)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
