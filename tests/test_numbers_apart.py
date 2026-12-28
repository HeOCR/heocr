"""Numbers of a list that the line model joined at a comma (heocr.ocr.crnn.numbers_apart). Invented text only."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image

from heocr.contract import Block, Line
from heocr.ocr.crnn import LineReading, falling_numbers_apart, numbers_apart, read_page_lines


class NumbersApartTests(unittest.TestCase):
    def test_the_space_comes_back_where_the_other_model_has_it(self):
        self.assertEqual(numbers_apart("חלקות: 11, 12,345, 13, 14,", "חלקות: 11, 12, 345, 13, 14,"), "חלקות: 11, 12, 345, 13, 14,")
        self.assertEqual(numbers_apart("5, 6, 7,8,9, 10", "5, 6, 7, 8, 9, 10"), "5, 6, 7, 8, 9, 10")

    def test_a_hebrew_list_gets_its_order_back(self):
        self.assertEqual(numbers_apart("גוש: 5, 6, 9,8,7, 10", "גוש: 5, 6, 7, 8, 9, 10"), "גוש: 5, 6, 7, 8, 9, 10")
        self.assertEqual(numbers_apart("5, 6, 9,8,7, 10", "5, 6, 7, 8,9, 10"), "5, 6, 9,8,7, 10")  # not all are apart there
        self.assertEqual(numbers_apart("5, 6, 8,7, 10", "5, 6, 7, 8, 7, 10"), "5, 6, 8,7, 10")  # either order would do

    def test_a_space_before_the_comma_stays_there(self):
        self.assertEqual(numbers_apart("1801 ,1802 ,1803,1804 ,1805", "1801 ,1802 ,1803 ,1804 ,1805"), "1801 ,1802 ,1803 ,1804 ,1805")

    def test_a_number_that_the_other_model_reads_whole_stays_whole(self):
        self.assertEqual(numbers_apart("5, 6, 7, 12,345", "5, 6, 7, 12,345"), "5, 6, 7, 12,345")
        self.assertEqual(numbers_apart("5, 6, 7, 12,345", "5, 6, 7, 12, 345, 12,345"), "5, 6, 7, 12,345")  # it reads both

    def test_other_numbers_say_nothing(self):
        self.assertEqual(numbers_apart("5, 6, 7, 12,345", "5, 6, 7, 412, 345, 13, 3456"), "5, 6, 7, 12,345")
        self.assertEqual(numbers_apart("5, 6, 7, 12,345", ""), "5, 6, 7, 12,345")

    def test_only_in_a_list(self):
        self.assertEqual(numbers_apart("סך 12,345 ועוד 5, 6", "סך 12, 345 ועוד 5, 6"), "סך 12,345 ועוד 5, 6")

    def test_dates_decimals_and_codes_stay(self):
        for text in ("5, 6, 7, 8, 1/2,3", "5, 6, 7, 8, 12,345.50", "5, 6, 7, 8, 12,3-4"):
            self.assertEqual(numbers_apart(text, text.replace(",3", ", 3")), text)

    def test_falling_numbers_need_no_other_reading(self):
        for text, expected in (("5, 6, 8,7, 10", "5, 6, 7, 8, 10"), ("גוש: 5, 9,8,7, 10, 11", "גוש: 5, 7, 8, 9, 10, 11"), ("חלקות 14,13,12,11", "חלקות 11, 12, 13, 14"),
                               ("5, 6, 1804,1803, 7", "5, 6, 1803, 1804, 7"), ("5, 6, 1804,803, 9", "5, 6, 803, 1804, 9"), ("98, 99, 101,100,99", "98, 99, 99, 100, 101"),
                               ("1801 ,1802 ,1804,1803 ,1805", "1801 ,1802 ,1803 ,1804 ,1805"), ("5, 6, 8,7, 12,345", "5, 6, 7, 8, 12,345")):
            with self.subTest(text=text):
                self.assertEqual(falling_numbers_apart(text), expected)

    def test_numbers_that_can_be_one_or_are_printed_tight_stay(self):
        for text in ("5, 6, 812,811, 9", "5, 6, 987,654,321, 9", "5, 6, 7,8,9, 10", "5, 6, 7,7, 10", "5, 6, 9,7,8, 10", "Sections 5, 6, 8,7, 10", "5, 6, 7, 8, 12,3.5", "5, 6, 7, 1/9,8"):
            with self.subTest(text=text):
                self.assertEqual(falling_numbers_apart(text), text)

    def test_only_joined_lines_are_read_again_and_only_when_asked(self):
        first, second = "חלקות: 11, 12, 345, 13, 14", "חלקות: 11, 12,345, 13, 14"
        for other, expected in ((None, second), (first, first), ("חלקות: 11, 12, 346, 13, 14", second)):
            lines = [Line(text, [10, y, 90, y + 12], _words=((text, 90.0),)) for text, y in ((first, 0), ("5, 6, 7, 8", 20))]
            block = Block("text", first, page=1, bbox=[10, 0, 90, 32], source="ocr", ocr={"engine": "tesseract"}, lines=lines)
            reader, cells = (Mock(sha256="0" * 64, version="test", alphabet=tuple("חלקות0123456789,: ")) for _ in range(2))
            reader.read_many.return_value = [LineReading(second), LineReading("5, 6, 7, 8")]
            cells.read_many.return_value = [LineReading(other)]
            read_page_lines(SimpleNamespace(_crnn=reader, _deadline=None, unread=[], options={}), [block],
                            Image.new("L", (100, 40), 255), 1.0, lists_reader=(lambda: cells) if other else None)
            self.assertEqual([line.text for line in block.lines], [expected, "5, 6, 7, 8"])
            if other:
                self.assertEqual(len(cells.read_many.call_args.args[0]), 1)

    def test_the_other_model_is_not_loaded_for_nothing(self):
        for text, asked, expected in (("5, 6, 7, 8", 0, None), ("12,345 1,234", 0, None), ("1,234,567", 0, None), ("5, 6, 12,345, 9", 1, None),
                                      ("5, 6, 8,7, 9", 1, "5, 6, 7, 8, 9"), ("8,7", 0, None)):
            line = Line(text, [10, 0, 90, 12], _words=((text, 90.0),))
            block = Block("text", text, page=1, bbox=[10, 0, 90, 12], source="ocr", ocr={"engine": "tesseract"}, lines=[line])
            reader = Mock(sha256="0" * 64, version="test", alphabet=tuple("0123456789, "))
            reader.read_many.return_value = [LineReading(text)]
            load = Mock(return_value=reader)  # no other model here: the page's own comes back
            read_page_lines(SimpleNamespace(_crnn=reader, _deadline=None, unread=[], options={}), [block], Image.new("L", (100, 20), 255), 1.0, lists_reader=load)
            self.assertEqual((load.call_count, block.text), (asked, expected or text))


if __name__ == "__main__":
    unittest.main()
