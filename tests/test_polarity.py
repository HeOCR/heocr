import unittest

from heocr.ocr.crnn import LineReading, number_reading, ordered_as
from heocr.ocr.settle import settle
from tests.synth.sign_settlement import cases, check


class PolarityTest(unittest.TestCase):
    def test_generated_sign_agreement_ignores_confidence_unit_and_placement(self):
        for case in cases(1200):
            with self.subTest(case=case):
                check(case)

    def test_signs_are_matched_to_values_even_when_their_order_differs(self):
        reading = ordered_as(LineReading("חשיפה: -17°C, +11°C"), "חשיפה: -11°C, +17°C")
        self.assertEqual(reading.text, "חשיפה: 17°C, 11°C")
        self.assertEqual(reading.polarity, ("+17°C -11°C", "-17°C +11°C"))

    def test_a_disagreeing_value_still_records_the_only_sign(self):
        reading = ordered_as(LineReading("17°C-", left="-17°C"), "170")
        self.assertEqual(reading.text, "-17°C")
        evidence = number_reading([("170", 91)], "170", reading, (1, 2, 3, 4))
        self.assertEqual((evidence["first"], evidence["second"]), ("170", "17°C-"))
        self.assertTrue(evidence["sign_disagreement"])

    def test_a_plus_in_an_equation_and_hyphens_inside_identifiers_stay_intact(self):
        for text in ("5 + 2 = 7", "עמודים 1-9", "Part K7-OO46 here", "טווח: +5 – −7"):
            self.assertFalse(any(ordered_as(LineReading(text), text).polarity))

    def test_dashes_in_phone_numbers_dates_and_labels_are_not_signs(self):
        pairs = (
            ("04-5101184", "5101184 04-"),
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
