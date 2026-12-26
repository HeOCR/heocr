"""Raised footnote numbers of a scan (heocr.ocr.note_marks): drawn letters and numbers, and scripted readers."""

import unittest
import unittest.mock
from unittest import mock

from PIL import Image, ImageDraw, ImageFont

from heocr.ocr import note_marks
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord

LETTERS, SMALL = ImageFont.load_default(40), ImageFont.load_default(24)


class Scripted:
    """Stands in for Tesseract. Gives every crop the same text, or each crop its own."""

    psm, version, route, failures, models, hebrew_page = 3, "tesseract made up", None, 0, {}, None

    def __init__(self, *texts, lang="eng", sure=97.0):
        self.texts, self.lang, self.sure, self.asked = texts, lang, sure, 0

    def recognize_batch(self, images, dpi, *, psm):
        out = []
        for _ in images:
            text = self.texts[self.asked % len(self.texts)]
            self.asked += 1
            word = OcrWord(text, [0, 0, 9, 9], self.sure)
            out.append(OcrResult([OcrLine(text, [0, 0, 9, 9], [self.sure], ("1", "1"), [word])] if text else []))
        return out


def page(words, marks=()):
    """A line of (text, left, letters drawn) words with (text, left, top) marks; the letters stand from 109 to about 138."""
    image = Image.new("L", (1000, 260), 236)
    draw, made = ImageDraw.Draw(image), []
    for text, left, letters in words:
        draw.text((left, 100), letters, font=LETTERS, fill=30)
        box = draw.textbbox((left, 100), letters, font=LETTERS)
        made.append(OcrWord(text, [float(v) for v in box], 92.0))
    for text, left, top in marks:
        draw.text((left, top), text, font=SMALL, fill=30)
    box = [min(w.bbox[0] for w in made), 100, max(w.bbox[2] for w in made), 140]
    return image, OcrLine(" ".join(w.text for w in made), box, [92.0] * len(made), ("1", "1"), made)


FIRST, SECOND = ("הגן", 700, "HHHHH"), ("נפתח", 400, "HHHHHH")  # a right-to-left line: the first word stands on the right
WIDTH = round(LETTERS.getlength("HHHHHH"))


class NoteMarksTest(unittest.TestCase):
    def run_on(self, words, marks, number, again, sure=97.0):
        image, line = page(words, marks)
        note_marks.read(image, [line], Scripted(*number, sure=sure), Scripted(*again, lang="heb"))
        return [w.text for w in line.words], line

    def test_the_number_joins_the_word_it_follows(self):
        words, line = self.run_on([FIRST, SECOND], [("14", 370, 96)], ["14"], ["נפתח"])
        self.assertEqual(words, ["הגן", "נפתח14"])
        self.assertEqual(line.text, "הגן נפתח14")
        self.assertTrue(line.words[1].inserted)

    def test_a_number_that_opens_the_line_is_a_word_of_its_own(self):
        right = 700 + round(LETTERS.getlength("HHHHH"))
        words, line = self.run_on([FIRST, SECOND], [("3", right + 12, 96)], ["3"], ["הגן"])
        self.assertEqual(words, ["3", "הגן", "נפתח"])
        self.assertEqual(len(line.confidences), 3)

    def test_a_number_on_the_line_is_left_alone(self):
        words, _ = self.run_on([FIRST, SECOND], [("14", 370, 113)], ["14"], ["נפתח"])
        self.assertEqual(words, ["הגן", "נפתח"])

    def test_readings_that_do_not_agree_change_nothing(self):
        words, _ = self.run_on([FIRST, SECOND], [("14", 370, 96)], ["14", "11", "74"], ["נפתח"])
        self.assertEqual(words, ["הגן", "נפתח"])

    def test_part_of_a_number_is_not_taken(self):
        words, _ = self.run_on([FIRST, SECOND], [("14", 370, 96)], ["4"], ["נפתח"], sure=70.0)
        self.assertEqual(words, ["הגן", "נפתח"])

    def test_a_lone_1_needs_sure_readings(self):
        for sure, wanted in ((97.0, "נפתח1"), (65.0, "נפתח")):
            words, _ = self.run_on([FIRST, SECOND], [("1", 383, 96)], ["1"], ["נפתח"], sure=sure)
            self.assertEqual(words[1], wanted)

    def test_what_the_page_made_of_the_mark_goes_and_the_letters_stay(self):
        image, line = page([FIRST, SECOND], [("14", 370, 96)])
        line.words[1] = OcrWord("נפתח.יי'", [366.0, 96.0, 400.0 + WIDTH, 140.0], 80.0)
        note_marks.read(image, [line], Scripted("14"), Scripted("נפתה", lang="heb"))
        self.assertEqual(line.words[1].text, "נפתח.14")

    def test_a_word_whose_new_reading_has_other_letters_is_left_alone(self):
        image, line = page([FIRST, SECOND], [("14", 370, 96)])
        line.words[1] = OcrWord("נפתחי", [366.0, 96.0, 400.0 + WIDTH, 140.0], 80.0)
        note_marks.read(image, [line], Scripted("14"), Scripted("נפתח", lang="heb"))
        self.assertEqual(line.words[1].text, "נפתחי")

    def test_a_year_keeps_its_digits(self):
        for read, again, wanted in (("48-1999.", ".1999", ["הגן", "1999.", "48"]), ("1849011", "2011", ["הגן", "1849011"])):
            image, line = page([FIRST, SECOND], [("48", 370, 96)])
            line.words[1] = OcrWord(read, [366.0, 96.0, 400.0 + WIDTH, 140.0], 80.0)
            note_marks.read(image, [line], Scripted("48"), Scripted(again, lang="heb"))
            self.assertEqual([w.text for w in line.words], wanted)

    def test_a_number_the_page_read_already_is_not_put_twice(self):
        image, line = page([FIRST, SECOND], [("14", 370, 96)])
        line.words.append(OcrWord("14", [368.0, 96.0, 398.0, 122.0], 90.0))
        self.assertEqual(note_marks.read(image, [line], Scripted("14"), Scripted("נפתח", lang="heb")), 0)
        self.assertEqual([w.text for w in line.words], ["הגן", "נפתח", "14"])

    def test_a_longer_number_the_page_read_is_not_cut(self):
        for found in ("3", "7"):
            image, line = page([FIRST, SECOND], [("37", 370, 96)])
            line.words.append(OcrWord("37", [368.0, 96.0, 398.0, 122.0], 90.0))
            with unittest.mock.patch.object(note_marks, "_agreed", lambda mark, readings, found=found: found):
                self.assertEqual(note_marks.read(image, [line], Scripted("37"), Scripted("נפתח", lang="heb")), 0)
            self.assertEqual([w.text for w in line.words], ["הגן", "נפתח", "37"])

    def test_a_question_mark_in_a_latin_word_stays(self):
        image, line = page([("Matter?,", 400, "HHHHHH"), ("Does", 200, "HHHH")], [("2", 400 + WIDTH + 4, 96)])
        line.words[0].bbox[2] = 400.0 + WIDTH + 22
        note_marks.read(image, [line], Scripted("2"), Scripted("Matter,"))
        self.assertEqual(line.words[0].text, "Matter?,")

    def test_vowel_points_are_not_added(self):
        image, line = page([FIRST, SECOND], [("14", 370, 96)])
        line.words[1].text = "נפתח.?"
        line.words[1].bbox[0] = 366.0
        note_marks.read(image, [line], Scripted("14"), Scripted("נִפְתַּח.", lang="heb"))
        self.assertEqual(line.words[1].text, "נפתח.14")


    def test_ink_that_was_a_letter_of_the_word_stays_a_letter(self):
        image, line = page([FIRST, SECOND], [("5", 383, 96)])
        line.words[1] = OcrWord("קרי,", [381.0, 96.0, 400.0 + WIDTH, 140.0], 80.0)
        note_marks.read(image, [line], Scripted("5"), Scripted("קר,", lang="heb"))
        self.assertEqual(line.words[1].text, "קרי,")

    def test_a_word_with_no_stop_and_no_sure_reading_stays(self):
        image, line = page([FIRST, SECOND], [("14", 370, 96)])
        line.words[1] = OcrWord("נפתחג", [366.0, 96.0, 400.0 + WIDTH, 140.0], 80.0)
        note_marks.read(image, [line], Scripted("14"), Scripted("", lang="heb"))
        self.assertEqual(line.words[1].text, "נפתחג")

    def test_two_words_over_the_mark_are_left_alone(self):
        image, line = page([FIRST, SECOND], [("14", 370, 96)])
        line.words[1] = OcrWord("1999", [340.0, 96.0, 400.0 + WIDTH, 140.0], 80.0)
        line.words.append(OcrWord("2014", [300.0, 96.0, 399.0, 140.0], 80.0))
        self.assertEqual(note_marks.read(image, [line], Scripted("14"), Scripted("1999", lang="heb")), 0)
        self.assertEqual([w.text for w in line.words], ["הגן", "1999", "2014"])

    def test_signs_the_page_made_of_the_mark_are_not_left_before_a_stop(self):
        image, line = page([FIRST, SECOND], [("14", 370, 96)])
        line.words[1] = OcrWord("נפתח*,", [366.0, 96.0, 400.0 + WIDTH, 140.0], 80.0)
        note_marks.read(image, [line], Scripted("14"), Scripted("נפ", lang="heb"))
        self.assertEqual(line.words[1].text, "נפתח*,")

    def test_a_number_after_a_number_is_a_word_of_its_own(self):
        words, _ = self.run_on([FIRST, ("ב-919/15", 400, "HHHHHH")], [("45", 370, 96)], ["45"], ["ב-919/15"])
        self.assertEqual(words, ["הגן", "ב-919/15", "45"])

    def test_a_raised_number_inside_a_word_is_a_formula(self):
        image, line = page([FIRST, ("PV", 400, "HHH"), ("SC", 520, "HHH")], [("2", 490, 96)])
        line.words[1:] = [OcrWord("PV*SC", [400.0, 96.0, 600.0, 140.0], 80.0)]
        note_marks.read(image, [line], Scripted("2"), Scripted("PVSC", lang="heb"))
        self.assertEqual(line.words[1].text, "PV*SC")

    def marks(self, *marks, words=(FIRST, SECOND), change=None):
        image, line = page(list(words), marks)
        if change:
            change(ImageDraw.Draw(image))
        return [mark.digits for mark in note_marks.find(image, line)]

    def test_a_number_with_a_broken_digit_is_not_taken_in_part(self):
        def big(draw, broken):
            draw.text((358, 88), "74", font=ImageFont.load_default(32), fill=30)
            if broken:
                draw.rectangle((356, 111, 373, 130), fill=236)  # the foot of the first digit is gone

        self.assertEqual(self.marks(change=lambda draw: big(draw, False)), [2])
        self.assertEqual(self.marks(change=lambda draw: big(draw, True)), [])

    def test_a_question_mark_is_not_a_number(self):
        self.assertEqual(self.marks(("2", 383, 96)), [1])
        for left in (388, 381):  # straight under it, and beside its foot as in a slanted letter
            dot = lambda draw, left=left: draw.rectangle((left, 130, left + 3, 135), fill=30)
            self.assertEqual(self.marks(("2", 383, 96), change=dot), [])

    def test_a_number_cut_by_the_edge_of_the_look_is_not_taken(self):
        short, end = ("הגן", 400, "HHHH"), 400 + round(LETTERS.getlength("HHHH"))
        with mock.patch.object(note_marks, "EDGE", -1.5):
            found = [self.marks(("14", left, 96), words=(short,)) for left in range(end + 6, end + 200, 3)]
        self.assertTrue(any(found))
        self.assertNotIn([1], found)

    def test_low_ink_that_may_be_quotation_marks_needs_sure_readings(self):
        mark = note_marks.Mark((0, 0, 20, 15), 2, 30.0, 0.2, 9.0, 236)
        self.assertEqual(note_marks._agreed(mark, [("59", 65.0), ("59", 57.0), ("99", 53.0)]), "")
        self.assertEqual(note_marks._agreed(mark, [("59", 95.0), ("59", 97.0), ("99", 53.0)]), "59")


if __name__ == "__main__":
    unittest.main()
