"""Dates that Tesseract cut in two (heocr.ocr.dates): made-up words and boxes."""

import unittest
from unittest import mock

from heocr.ocr import dates
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord, Tesseract


def line(*words, gap=4, rtl=True, height=30):
    """Words ``text`` or ``(text, gap before it)`` side by side, 15 pixels a character, right to left unless told."""
    at, out = 1000, []
    for word in words:
        text, before = word if isinstance(word, tuple) else (word, gap)
        width = 15 * len(text)
        if rtl:
            out.append(OcrWord(text, [at - before - width, 10, at - before, 10 + height], 90.0 + len(out)))
            at -= before + width
        else:
            out.append(OcrWord(text, [at + before, 10, at + before + width, 10 + height], 90.0 + len(out)))
            at += before + width
    return OcrLine(" ".join(w.text for w in out), [0, 10, 1100, 10 + height], [w.confidence for w in out], words=out)


class JoinTest(unittest.TestCase):
    def test_the_parts_of_a_cut_date_are_put_together(self):
        for words, want in ((("הוגש", "2031", "/17/04"), "הוגש 17/04/2031"), (("הוגש", "2031", "/04", "/17"), "הוגש 17/04/2031"),
                            (("הוגש", "2031/", "17/04", "בבוקר"), "הוגש 17/04/2031 בבוקר"), (("04/2031", "/17"), "17/04/2031"),
                            (("2031", ".04", ".7"), "7.04.2031"), (("2031", "/", "17/04"), "17/04/2031"), (("הוגש", "31", "/17/04"), "הוגש 17/04/31"),
                            (("55", "2031", "/17/04"), "55 17/04/2031")):
            with self.subTest(words=words):
                read = line(*words)
                self.assertEqual(dates.join([read]), 1)
                self.assertEqual(read.text, want)
                self.assertEqual([w.text for w in read.words], want.split())
                self.assertEqual(len(read.confidences), len(read.words))

    def test_a_cut_date_in_a_line_read_left_to_right(self):
        read = line("17/04/", "2031", rtl=False)
        self.assertEqual(dates.join([read]), 1)
        self.assertEqual(read.text, "17/04/2031")

    def test_the_joined_word_covers_its_parts_and_is_as_sure_as_the_least_sure(self):
        read = line("הוגש", "2031", "/17/04")
        boxes = [w.bbox for w in read.words[1:]]
        dates.join([read])
        self.assertEqual(read.words[1].bbox, [boxes[1][0], 10, boxes[0][2], 40])
        self.assertEqual((read.words[1].confidence, read.confidences), (91.0, [90.0, 91.0]))

    def test_everything_else_stays_as_it_is(self):
        for words in (("17/04/2031",), ("2031", "17/04"), ("054-", "1234567"), ("12-", "10"), ("2031", "/17/14"), ("2031", "/41/04"),
                      ("2031", ("/17/04", 20)), ("2031", "-17/04"), ("17/04/2031", "18/04/2031"), ("3/", "4"), ("2031", "/ו17/0"),
                      ("1,250.", "17"), ("31", ".17.04"), ("31", "-17-04"), ("10.12.", "20"),
                      ("2031/04/", "17"), ("2031/04/17",), ("17", "/2031/04"), ("17/04/2031", "2031"), ("17/04/2031", "/"), ("2031/", "2032"), ("17/04/20", "31"), ("3031", "/17/04")):
            with self.subTest(words=words):
                read = line(*words)
                text, count = read.text, len(read.words)
                self.assertEqual(dates.join([read]), 0)
                self.assertEqual((read.text, len(read.words)), (text, count))

    def test_an_english_line_is_read_left_to_right(self):
        for words in (("Paid", "2031", "/17/04"), ("pages", "12/", "14"), ("Due", "17/04/2031", "ref.", "04/31")):
            with self.subTest(words=words):
                read = line(*words, rtl=False)
                self.assertEqual((dates.join([read]), read.text), (0, " ".join(words)))
        read = line("Paid", "17/04/", "2031", "in", "full", rtl=False)
        self.assertEqual((dates.join([read]), read.text), (1, "Paid 17/04/2031 in full"))

    def test_two_cut_dates_in_one_line(self):
        read = line("2031", "/17/04", ("עד", 12), ("2031", 12), "/18/04")
        self.assertEqual(dates.join([read]), 2)
        self.assertEqual(read.text, "17/04/2031 עד 18/04/2031")


class HookTest(unittest.TestCase):
    def test_tesseract_joins_dates_on_hebrew_pages_only(self):
        for hebrew, want in ((True, "17/04/2031"), (False, "2031 /17/04")):
            with self.subTest(hebrew=hebrew):
                engine = mock.Mock(hebrew_page=hebrew)
                result = Tesseract._in_reading_order(engine, OcrResult([line("2031", "/17/04")]), 7)
                self.assertEqual(result.lines[0].text, want)


if __name__ == "__main__":
    unittest.main()
