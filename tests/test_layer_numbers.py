"""The numbers of a damaged hidden OCR layer, read again alone on their own places. Invented text."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

from heocr.ocr.tesseract import OcrUnavailable
from heocr.pdf import layer_numbers
from heocr.pdf.layer_numbers import confirmed, lost, missing
from heocr.pdf.lines import Atom


def line(text: str, visual: str) -> SimpleNamespace:
    """A line of ``text`` whose characters stand on the page as ``visual``, 6 points wide and 10 high."""
    return SimpleNamespace(text=text, atoms=[Atom(ch, 6.0 * k, 10.0, 6.0 * k + 5.5, 20.0, 10.0, k) for k, ch in enumerate(visual) if ch != " "])


class MissingNumbers(unittest.TestCase):
    def test_only_numbers_the_reading_lacks_with_their_places(self) -> None:
        (number,) = missing([line("12 of 345", "12 fo 345")], "12 of 349")
        self.assertEqual((number.text, number.box), ("345", [36.0, 10.0, 53.5, 20.0]))
        self.assertEqual(number.limits, (29.5, None))

    def test_other_punctuation_is_the_same_number(self) -> None:
        self.assertEqual(missing([line("1,484", "1,484")], "1484"), [])

    def test_a_number_stored_from_right_to_left(self) -> None:
        (number,) = missing([line("24", "42")], "")
        self.assertEqual(number.text, "24")

    def test_a_number_joined_to_a_letter_is_a_piece_of_a_word(self) -> None:
        self.assertEqual(missing([line("s550", "s550"), line("10N", "10N")], ""), [])


    def test_numbers_on_either_side_are_counted_separately(self) -> None:
        for text, read, expected in (("4.8 = 51", "4.8", ["51"]), ("₪42", "", ["42"]), ("1/2", "1", ["2"]),
                                     ("20°", "20", []), ("15%", "", ["15"]), ("³", "", []),
                                     ("12.3.2026", "12.3.2026", []), ("11–17", "11", ["17"]), ("4.8²", "4.8", [])):
            with self.subTest(text=text):
                self.assertEqual([n.text for n in missing([line(text, text)], read)], expected)

    def test_a_bracket_beside_it_is_noted(self) -> None:
        self.assertEqual([number.bracketed for number in missing([line("(345) 67", "(345) 67")], "")], [True, False])


class LostNumbers(unittest.TestCase):
    def test_a_number_that_is_in_the_reading_as_often_as_on_the_page_is_not_lost(self) -> None:
        lines = [line("10", "10"), line("- 10 -", "- 10 -")]  # the first one was never printed: the page has "TO" there
        numbers = missing(lines, "- 10 -")
        self.assertEqual(len(numbers), 2)
        self.assertEqual(lost(numbers[1:], "- 10 -"), [])
        self.assertEqual(lost(numbers, "- 10 -"), numbers[:1])

    def test_the_place_where_nothing_was_read_is_the_lost_one(self) -> None:
        first, second = (layer_numbers.LayerNumber("24", [x, 10.0, x + 12.0, 20.0], (None, None)) for x in (50.0, 90.0))
        self.assertEqual(lost([first, second], "24", [[40.0, 8.0, 70.0, 22.0]]), [second])


class Engine:
    """Reads "345" on every crop; ``runs`` holds each run's time limit, and run ``fails_at`` fails."""

    def __init__(self, fails_at: int = 0):
        self.timeout, self.runs, self.fails_at = 180.0, [], fails_at

    def recognize_batch(self, images, dpi, *, psm):
        self.runs.append(self.timeout)
        if len(self.runs) == self.fails_at:
            raise OcrUnavailable("tesseract timed out")
        return [SimpleNamespace(lines=[SimpleNamespace(words=[SimpleNamespace(text="345", confidence=95.0)])]) for _ in images]


class ConfirmedNumbers(unittest.TestCase):
    def read(self, *readings, text: str = "345", ink: bool = True, bracket: bool = False, bracketed: bool = False):
        from PIL import Image, ImageDraw

        page = Image.new("L", (400, 100), 255)
        if ink:
            for k in range(3):
                ImageDraw.Draw(page).rectangle((102 + 12 * k, 40, 110 + 12 * k, 60), fill=0)
        if bracket:
            ImageDraw.Draw(page).rectangle((138, 34, 170, 66), fill=0)
        number = layer_numbers.LayerNumber(text, [50.0, 20.0, 68.0, 30.0], (None, None), bracketed)
        answers = iter(readings)
        with mock.patch("heocr.pdf.layer_numbers.read_crops", lambda engine, images, *_: [next(answers)] * len(images)):
            return confirmed([number], page, 2.0, object(), object())

    def test_two_readings_of_three_confirm_a_number(self) -> None:
        self.assertEqual(len(self.read(("345", 40.0), ("(345)", 90.0), ("גג", 95.0))), 1)

    def test_one_reading_or_unsure_ones_do_not(self) -> None:
        self.assertEqual(self.read(("345", 95.0), ("343", 95.0), ("", -1.0)), [])
        self.assertEqual(self.read(("345", 40.0), ("345", 50.0), ("", -1.0)), [])

    def test_a_sure_reading_of_another_number_leaves_it_open(self) -> None:
        self.assertEqual(self.read(("345", 90.0), ("845", 85.0), ("345", 95.0)), [])
        self.assertEqual(len(self.read(("345", 90.0), ("845", 30.0), ("345", 95.0))), 1)

    def test_letters_beside_the_digits_do_not(self) -> None:
        self.assertEqual(self.read(("S345", 95.0), ("S345", 95.0), ("345", 95.0)), [])

    def test_a_symbol_must_not_join_separate_numbers_into_one_vote(self) -> None:
        for reading in ("4.8=51", "4.8 ₪51", "4.8/51", "4.8°51", "4.8%51", "4.85¹1", "4.8 51", "4.8–51"):
            with self.subTest(reading=reading):
                self.assertEqual(self.read((reading, 85), (reading, 90), ("", -1), text="4.851"), [])
        for reading in ("12/03/26", "12-03-26", "12–0326"):
            with self.subTest(reading=reading):
                self.assertEqual(self.read((reading, 92), (reading, 93), ("", -1), text="120326"), [])

    def test_symbols_outside_a_number_do_not_cost_its_vote(self) -> None:
        for text in ("345 =", "=345", "₪345", "345%", "345°", "(345)", "345¹"):
            with self.subTest(text=text):
                self.assertEqual(len(self.read((text, 90), (text, 85), ("", -1))), 1)

    def test_a_confident_split_blocks_two_joined_readings(self) -> None:
        self.assertEqual(self.read(("4851", 90), ("4851", 95), ("4.8 = 51", 89), text="4851"), [])

    def test_two_false_votes_cannot_overrule_an_equals_sign_in_the_print(self) -> None:
        from PIL import Image, ImageDraw

        page = Image.new("L", (180, 80), 255)
        draw = ImageDraw.Draw(page)
        for x in (25, 49, 92, 110):
            draw.rectangle((x, 20, x + 11, 49), fill=0)
        draw.rectangle((40, 45, 44, 49), fill=0)
        for y in (28, 36):
            draw.rectangle((68, y, 78, y + 5), fill=0)
        number = layer_numbers.LayerNumber("4.8551", [25, 20, 122, 50], (None, None))
        with mock.patch("heocr.pdf.layer_numbers.read_crops", lambda engine, images, *_: [("4.8551", 95)] * len(images)):
            self.assertEqual(confirmed([number], page, 1, object(), object()), [])

    def test_a_number_that_something_touches_is_read_only_beside_a_bracket(self) -> None:
        same = [("345", 95.0)] * 3
        self.assertEqual(self.read(*same, bracket=True), [])
        self.assertEqual(len(self.read(*same, bracket=True, bracketed=True)), 1)

    def test_a_place_without_ink_confirms_nothing(self) -> None:
        self.assertEqual(self.read(("345", 95.0), ("345", 95.0), ("345", 95.0), ink=False), [])

    def ask(self, engine, count: int = 1, **limits):
        from PIL import Image, ImageDraw

        page = Image.new("L", (400, 100), 255)
        ImageDraw.Draw(page).rectangle((102, 40, 134, 60), fill=0)
        number = layer_numbers.LayerNumber("345", [50.0, 20.0, 68.0, 30.0], (None, None))
        with mock.patch.multiple(layer_numbers, **{"MOST": 400, **limits}):
            return confirmed([number] * count, page, 2.0, engine, engine)

    def test_a_failed_run_confirms_nothing_and_says_so(self) -> None:
        for fails_at in (1, 2, 3):
            engine = Engine(fails_at)
            self.assertIsNone(self.ask(engine))
            self.assertEqual(len(engine.runs), fails_at)  # nothing more is run after it

    def test_too_many_numbers_are_not_read(self) -> None:
        engine = Engine()
        self.assertIsNone(self.ask(engine, 4, MOST=3))
        self.assertEqual(engine.runs, [])
        self.assertEqual(len(self.ask(engine, 3, MOST=3)), 3)

    def test_the_readings_end_when_their_time_is_over(self) -> None:
        engine = Engine()
        with mock.patch.object(layer_numbers.time, "monotonic", lambda: 8.0 * len(engine.runs)):
            self.assertIsNone(self.ask(engine, SECONDS=15.0))
        self.assertEqual(engine.runs, [15.0, 7.0])  # each run gets what is left, and the third none
        self.assertEqual(engine.timeout, 180.0)  # the document's own engine keeps its limit


if __name__ == "__main__":
    unittest.main()
