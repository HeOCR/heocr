import unittest

from PIL import Image, ImageDraw

from heocr.ocr.crnn import LineReading, _with_printed_sign, number_reading, ordered_as
from heocr.ocr.polarity import correct_printed_sign, printed_sign, word_signs
from heocr.ocr.settle import settle
from tests.synth.sign_settlement import cases, check


class PolarityTest(unittest.TestCase):
    def test_visible_cross_corrects_a_quantity_and_a_real_minus_stays_negative(self):
        crop = Image.new("L", (95, 38), 248)
        draw = ImageDraw.Draw(crop)
        draw.rectangle((30, 5, 34, 32), fill=35)  # the first digit
        draw.rectangle((42, 5, 52, 32), fill=35)
        draw.line((6, 19, 24, 19), fill=35, width=2)
        self.assertEqual(correct_printed_sign("-17°C", crop), ("-17°C", None))
        self.assertEqual(correct_printed_sign("+17°C", crop), ("-17°C", "-"))
        self.assertEqual(correct_printed_sign("+17 widgets", crop), ("-17 widgets", "-"))
        draw.line((15, 10, 15, 28), fill=35, width=2)
        self.assertEqual(correct_printed_sign("-17°C", crop), ("+17°C", "+"))
        self.assertEqual(correct_printed_sign("17°C-", crop), ("+17°C", "+"))
        self.assertEqual(correct_printed_sign("Temperature -17°C", crop), ("Temperature -17°C", None))
        draw.line((6, 32, 24, 32), fill=35, width=2)  # the separate bar of a tolerance
        self.assertEqual(correct_printed_sign("-17°C", crop), ("-17°C", None))

    def test_word_boxes_resolve_separate_disagreements_on_one_line(self):
        plus, minus = (Image.new("L", (95, 38), 248) for _ in range(2))
        for crop in (plus, minus):
            draw = ImageDraw.Draw(crop)
            draw.rectangle((30, 5, 34, 32), fill=35)
            draw.rectangle((42, 5, 52, 32), fill=35)
            draw.line((6, 19, 24, 19), fill=35, width=2)
        ImageDraw.Draw(plus).line((15, 10, 15, 28), fill=35, width=2)
        first, second = "A: -28kg B: +17°C", "A: +28kg B: -17°C"
        self.assertEqual(word_signs(first, second, "A: 28kg B: 17°C", (("-28kg", minus), ("+17°C", plus)),
                                    lambda crop: crop), ("A: -28kg B: +17°C", "- +"))
        self.assertEqual(word_signs(first, second, "A: 28kg B: 17°C", (("-28kg", minus), ("28", plus)),
                                    lambda crop: crop), ("A: 28kg B: 17°C", None))
        self.assertEqual(word_signs("A: 170+", "A: 17°C-", "A: 17°C", (("170+", plus),), lambda crop: crop),
                         ("A: 17°C", None))

    def test_wide_plus_and_a_narrow_digit_four_are_distinguishable(self):
        crop = Image.new("L", (120, 34), 248)
        draw = ImageDraw.Draw(crop)
        draw.line((8, 17, 31, 17), fill=35, width=3)
        draw.line((19, 10, 19, 24), fill=35, width=3)
        draw.line((40, 17, 55, 17), fill=35, width=2)
        draw.line((49, 5, 49, 28), fill=35, width=2)
        draw.rectangle((65, 5, 76, 28), fill=35)
        self.assertEqual(printed_sign(crop, inner=True), "+")
        self.assertIsNone(printed_sign(crop.crop((37, 0, 120, 34)), inner=True))

    def test_a_faint_cross_cannot_settle_opposite_readings_as_minus(self):
        crop = Image.new("L", (96, 38), 248)
        draw = ImageDraw.Draw(crop)
        draw.rectangle((30, 5, 34, 32), fill=35)
        draw.rectangle((42, 5, 52, 32), fill=35)
        draw.line((15, 10, 15, 28), fill=166, width=2)
        draw.line((6, 19, 24, 19), fill=35, width=2)
        self.assertEqual(printed_sign(crop), "-")
        self.assertIsNone(printed_sign(crop, verify=True))
        first, second = "Before +17°C after", "Before -17°C after"
        self.assertEqual(word_signs(first, second, "Before 17°C after", (("+17°C", crop),), lambda image: image),
                         ("Before 17°C after", None))

    def test_generated_sign_agreement_ignores_confidence_unit_and_placement(self):
        for case in cases(1200):
            with self.subTest(case=case):
                check(case)

    def test_below_threshold_words_stay_out_but_sign_disagreements_stay_in(self):
        result = ordered_as(LineReading("Skewed -17 mm", confidence=.3, signs_only=True), "Actual +17 mm")
        self.assertEqual(result.text, "Actual 17 mm")
        self.assertEqual(result.polarity, ("+17", "-17"))
        result = ordered_as(LineReading("Skewed 17 mm+", confidence=.3, signs_only=True), "Actual 17 mm")
        self.assertEqual(result.text, "Actual +17 mm")
        self.assertEqual(result.polarity, ("17", "17 mm+"))

    def test_signs_are_matched_to_values_even_when_their_order_differs(self):
        reading = ordered_as(LineReading("חשיפה: -17°C, +11°C"), "חשיפה: -11°C, +17°C")
        self.assertEqual(reading.text, "חשיפה: 17°C, 11°C")
        self.assertEqual(reading.polarity, ("+17°C -11°C", "-17°C +11°C"))

    def test_explicit_opposites_stay_flagged_beside_words_or_spaced_units(self):
        pairs = (
            ("מדד+7°C, שאר 11°C.", "מדד-7°C, שאר 11°C."),
            ("ערך: +7 ° C, שאר 11°C.", "ערך: 7 ° C-, שאר 11°C."),
            ("ערך: 7 m / s+, שאר 11°C.", "ערך: -7 m / s, שאר 11°C."),
        )
        for first, second in pairs + tuple((b, a) for a, b in pairs):
            with self.subTest(first=first, second=second):
                reading = ordered_as(LineReading(second), first)
                self.assertTrue(any(reading.polarity))
                self.assertNotIn("+", reading.text)
                self.assertNotIn("-", reading.text)

    def test_a_disagreeing_value_still_records_the_only_sign(self):
        reading = ordered_as(LineReading("17°C-", left="-17°C"), "170")
        self.assertEqual(reading.text, "-17°C")
        evidence = number_reading([("170", 91)], "170", reading, (1, 2, 3, 4))
        self.assertEqual((evidence["first"], evidence["second"]), ("170", "17°C-"))
        self.assertTrue(evidence["sign_disagreement"])

    def test_later_word_settling_cannot_put_back_an_unconfirmed_polarity(self):
        first = "ניכוי: 965+, חוף: 21.990, הנחה: 139+."
        reading = ordered_as(LineReading("ניכוי: 96°C-, חוף: 21.9°C-, הנחה: 13°C-."), first)
        reading = reading._replace(text="ניכוי: -96°C, חוף: -21.9°C, הנחה: -13°C.")
        crop = Image.new("L", (200, 28), 248)
        settled = _with_printed_sign(reading, crop, (0, 0, *crop.size), first)
        self.assertEqual(settled.text, "ניכוי: 96°C, חוף: -21.9°C, הנחה: 13°C.")
        self.assertTrue(any(settled.polarity))

    def test_a_plus_in_an_equation_and_hyphens_inside_identifiers_stay_intact(self):
        for text in ("5 + 2 = 7", "עמודים 1-9", "Part K7-OO46 here", "טווח: +5 – −7"):
            self.assertFalse(any(ordered_as(LineReading(text), text).polarity))

    def test_dashes_in_phone_numbers_dates_and_labels_are_not_signs(self):
        pairs = (
            ("04-5101184", "5101184 04-"),
            ("+972-4-5550152", "972 4 5550152+"),
            ("תאריך לידה:—17/1/08", "תאריך לידה–-17/1/08"),
            ('תקנות התשפ"ו-2026', 'תקנות התשפ"ו -2026'),
            ('תקנות התשנ״ו-31996', 'תקנות התשנ"ו -11996'),
            ("פרוטוקול מס' 7 – ועדת התרבות", "פרוטוקול מס' 7 - ועדת התרבות"),
            ("פרוטוקול מס' 7 – ועדת התרבות", "פרוטוקול מס' 7 -– ועדת התרבות"),
            ("(חמ 2914—3—ת1)", "(חמ 3-2914-–תו1)"),
        )
        for second, first in pairs:
            with self.subTest(second=second, first=first):
                result = ordered_as(LineReading(second), first)
                self.assertEqual(result.text, settle(second, first))
                self.assertFalse(any(result.polarity))
