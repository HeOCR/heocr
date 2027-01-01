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


def with_note(line, number):
    """A matching note already read at the foot of the page."""
    return [line, OcrLine(f"{number}) הערה", [400, 205, 850, 235])]


def below(image, line, other, lower):
    """Put two lines on one page, with the second line below the first."""
    result = Image.new("L", (1000, 520), 236)
    result.paste(image)
    result.paste(other, (0, 260))
    for item in [lower, *lower.words]:
        item.bbox[1] += 260
        item.bbox[3] += 260
    return result, [line, lower]


class CandidateTest(unittest.TestCase):
    def test_diagonals_splits_and_joins_preserve_run_order_and_brackets(self):
        import numpy as np

        from heocr.ocr.pieces import _components

        rng = np.random.default_rng(510)
        for density in (0, 0.05, 0.2, 0.45, 0.8, 1):
            mask = rng.random((48, 92)) < density
            expected, brackets = [], set()
            for rows, first, last in _components(mask):
                box = (first.min(), rows.min(), last.max() + 1, rows.max() + 1)
                expected.append(box)
                if note_marks._bracket(rows, first, last):
                    brackets.add(box)
            parts, bowed = note_marks._ink_parts(mask)
            self.assertEqual(parts, expected)
            self.assertEqual({box for box in parts if bowed(box)}, brackets)

    def test_histogram_keeps_interpolated_thresholds(self):
        import numpy as np

        for width in (8, 15, 22, 79):
            pixels = np.arange(9 * width, dtype=np.uint8).reshape((9, width))
            self.assertEqual(note_marks._levels(Image.fromarray(pixels)), tuple(np.percentile(pixels, [90, 2])))

    def test_no_other_reference_or_lower_label_needs_no_crop(self):
        image, line = page([FIRST, SECOND], [("5", 372, 96)])
        self.assertTrue(note_marks.find(image, line))
        numbers = Scripted("5")
        lower = OcrLine("מילה", [400, 205, 850, 235])
        with mock.patch.object(note_marks, "_crop", side_effect=AssertionError):
            self.assertFalse(note_marks.look(image, [line, lower], numbers, Scripted("נפתח", lang="heb")))
        self.assertEqual(numbers.asked, 0)

    def test_a_page_of_candidates_uses_one_digit_batch(self):
        image = Image.new("L", (1000, 260 * 24), 236)
        lines = []
        for offset in range(0, image.height, 260):
            strip, line = page([FIRST, SECOND], [("3", 383, 96)])
            image.paste(strip, (0, offset))
            for item in [line, *line.words]:
                item.bbox[1] += offset
                item.bbox[3] += offset
            lines.append(line)
        numbers = Scripted("3")
        with mock.patch.object(numbers, "recognize_batch", wraps=numbers.recognize_batch) as batch:
            note_marks.look(image, lines, numbers, Scripted("נפתח", lang="heb"))
        self.assertGreater(numbers.asked, 64)
        batch.assert_called_once()


class PageTest(unittest.TestCase):
    def test_a_lone_raised_letter_even_if_read_surely_as_a_digit_is_left_alone(self):
        for text in ("J", "J'", "5"):
            image, line = page([FIRST, SECOND], [(text, 372, 96)])
            self.assertTrue(note_marks.find(image, line))
            self.assertEqual(note_marks.read(image, [line], Scripted("5"), Scripted("נפתח", lang="heb")), 0)
            self.assertEqual(line.text, "הגן נפתח")
            self.assertFalse(note_marks.look(image, with_note(line, "15"), Scripted("5"), Scripted("נפתח", lang="heb")))
            listing = OcrLine("5. סעיף", [400, 205, 850, 245])
            self.assertFalse(note_marks.look(image, [line, listing], Scripted("5"), Scripted("נפתח", lang="heb")))

    def test_the_neighbouring_columns_ink_is_not_claimed_by_a_wide_line(self):
        image, line = page([FIRST, SECOND], [("14", 370, 96)])
        line.bbox[0] = 300
        line.words.append(OcrWord("?", [368, 96, 399, 122], 65))
        other = OcrLine("מילה", [120, 98, 399, 141], words=[OcrWord("מילה", [120, 98, 399, 141], 90)])
        self.assertIn(0, note_marks.look(image, with_note(line, "14"), Scripted("14"), Scripted("נפתח", lang="heb")))
        for lines in ([line, other], [other, line]):
            found = note_marks.look(image, [*lines, with_note(line, "14")[1]], Scripted("14"), Scripted("נפתח", lang="heb"))
            self.assertNotIn(lines.index(line), found)

    def test_consecutive_raised_references_but_not_consecutive_list_labels(self):
        right = 700 + round(LETTERS.getlength("HHHHH"))
        for x, wanted in ((383, 2), (right + 12, 0)):
            image, lines = below(*page([FIRST, SECOND], [("3", x, 96)]), *page([FIRST, SECOND], [("4", x, 96)]))
            found = note_marks.look(image, lines, Scripted("3", "3", "3", "4", "4", "4"), Scripted("נפתח", lang="heb"))
            self.assertEqual(len(found), wanted)

    def test_a_reference_does_not_overrule_an_existing_note_label(self):
        right = 700 + round(LETTERS.getlength("HHHHH"))
        image, lines = below(*page([FIRST, SECOND], [("3", 383, 96)]), *page([FIRST, SECOND], [("3", right + 12, 96)]))
        lines[1].words.insert(0, OcrWord("9)", [right + 10, 360, right + 30, 385], 90))
        lines[1].text = "9) " + lines[1].text
        self.assertEqual(note_marks.read(image, lines, Scripted("3"), Scripted("נפתח", lang="heb")), 0)
        self.assertEqual(lines[1].text, "9) הגן נפתח")


class NoteMarksTest(unittest.TestCase):
    def run_on(self, words, marks, number, again, sure=97.0):
        image, line = page(words, marks)
        note_marks.read(image, with_note(line, number[0]), Scripted(*number, sure=sure), Scripted(*again, lang="heb"))
        return [w.text for w in line.words], line

    def test_the_number_joins_the_word_it_follows(self):
        words, line = self.run_on([FIRST, SECOND], [("14", 370, 96)], ["14"], ["נפתח"])
        self.assertEqual(words, ["הגן", "נפתח14"])
        self.assertEqual(line.text, "הגן נפתח14")
        self.assertTrue(line.words[1].inserted)

    def test_a_number_that_opens_the_line_is_a_word_of_its_own(self):
        right = 700 + round(LETTERS.getlength("HHHHH"))
        image, lines = below(*page([FIRST, SECOND], [("3", 383, 96)]), *page([FIRST, SECOND], [("3", right + 12, 96)]))
        self.assertEqual(note_marks.read(image, lines, Scripted("3"), Scripted("נפתח", "הגן", lang="heb")), 2)
        self.assertEqual([word.text for word in lines[1].words], ["3", "הגן", "נפתח"])
        self.assertEqual(len(lines[1].confidences), 3)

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
        note_marks.read(image, with_note(line, "14"), Scripted("14"), Scripted("נפתה", lang="heb"))
        self.assertEqual(line.words[1].text, "נפתח.14")

    def test_a_word_whose_new_reading_has_other_letters_is_left_alone(self):
        image, line = page([FIRST, SECOND], [("14", 370, 96)])
        line.words[1] = OcrWord("נפתחי", [366.0, 96.0, 400.0 + WIDTH, 140.0], 80.0)
        note_marks.read(image, with_note(line, "14"), Scripted("14"), Scripted("נפתח", lang="heb"))
        self.assertEqual(line.words[1].text, "נפתחי")

    def test_a_year_keeps_its_digits(self):
        for read, again, wanted in (("48-1999.", ".1999", ["הגן", "1999.", "48"]), ("1849011", "2011", ["הגן", "1849011"])):
            image, line = page([FIRST, SECOND], [("48", 370, 96)])
            line.words[1] = OcrWord(read, [366.0, 96.0, 400.0 + WIDTH, 140.0], 80.0)
            note_marks.read(image, with_note(line, "48"), Scripted("48"), Scripted(again, lang="heb"))
            self.assertEqual([w.text for w in line.words], wanted)

    def test_a_number_the_page_read_already_is_not_put_twice(self):
        image, line = page([FIRST, SECOND], [("14", 370, 96)])
        line.words.append(OcrWord("14", [368.0, 96.0, 398.0, 122.0], 90.0))
        self.assertEqual(note_marks.read(image, with_note(line, "14"), Scripted("14"), Scripted("נפתח", lang="heb")), 0)
        self.assertEqual([w.text for w in line.words], ["הגן", "נפתח", "14"])

    def test_a_longer_number_the_page_read_is_not_cut(self):
        for found in ("3", "7"):
            image, line = page([FIRST, SECOND], [("37", 370, 96)])
            line.words.append(OcrWord("37", [368.0, 96.0, 398.0, 122.0], 90.0))
            with unittest.mock.patch.object(note_marks, "_agreed", lambda mark, readings, found=found: found):
                self.assertEqual(note_marks.read(image, with_note(line, found), Scripted("37"), Scripted("נפתח", lang="heb")), 0)
            self.assertEqual([w.text for w in line.words], ["הגן", "נפתח", "37"])

    def test_a_question_mark_in_a_latin_word_stays(self):
        image, line = page([("Matter?,", 400, "HHHHHH"), ("Does", 200, "HHHH")], [("2", 400 + WIDTH + 4, 96)])
        line.words[0].bbox[2] = 400.0 + WIDTH + 22
        note_marks.read(image, with_note(line, "2"), Scripted("2"), Scripted("Matter,"))
        self.assertEqual(line.words[0].text, "Matter?,")

    def test_vowel_points_are_not_added(self):
        image, line = page([FIRST, SECOND], [("14", 370, 96)])
        line.words[1].text = "נפתח.?"
        line.words[1].bbox[0] = 366.0
        note_marks.read(image, with_note(line, "14"), Scripted("14"), Scripted("נִפְתַּח.", lang="heb"))
        self.assertEqual(line.words[1].text, "נפתח.14")

    def test_the_second_read_cannot_move_points_to_another_letter(self):
        word = OcrWord("נִפתח", [400, 100, 550, 140], 92)
        self.assertIsNone(note_marks._reread(word, "נפִתח", True))


    def test_ink_that_was_a_letter_of_the_word_stays_a_letter(self):
        image, line = page([FIRST, SECOND], [("5", 383, 96)])
        line.words[1] = OcrWord("קרי,", [381.0, 96.0, 400.0 + WIDTH, 140.0], 80.0)
        note_marks.read(image, with_note(line, "5"), Scripted("5"), Scripted("קר,", lang="heb"))
        self.assertEqual(line.words[1].text, "קרי,")

    def test_a_word_with_no_stop_and_no_sure_reading_stays(self):
        image, line = page([FIRST, SECOND], [("14", 370, 96)])
        line.words[1] = OcrWord("נפתחג", [366.0, 96.0, 400.0 + WIDTH, 140.0], 80.0)
        note_marks.read(image, with_note(line, "14"), Scripted("14"), Scripted("", lang="heb"))
        self.assertEqual(line.words[1].text, "נפתחג")

    def test_two_words_over_the_mark_are_left_alone(self):
        image, line = page([FIRST, SECOND], [("14", 370, 96)])
        line.words[1] = OcrWord("1999", [340.0, 96.0, 400.0 + WIDTH, 140.0], 80.0)
        line.words.append(OcrWord("2014", [300.0, 96.0, 399.0, 140.0], 80.0))
        self.assertEqual(note_marks.read(image, with_note(line, "14"), Scripted("14"), Scripted("1999", lang="heb")), 0)
        self.assertEqual([w.text for w in line.words], ["הגן", "1999", "2014"])

    def test_signs_the_page_made_of_the_mark_are_not_left_before_a_stop(self):
        image, line = page([FIRST, SECOND], [("14", 370, 96)])
        line.words[1] = OcrWord("נפתח*,", [366.0, 96.0, 400.0 + WIDTH, 140.0], 80.0)
        note_marks.read(image, with_note(line, "14"), Scripted("14"), Scripted("נפ", lang="heb"))
        self.assertEqual(line.words[1].text, "נפתח*,")

    def test_a_number_after_a_number_is_a_word_of_its_own(self):
        words, _ = self.run_on([FIRST, ("ב-919/15", 400, "HHHHHH")], [("45", 370, 96)], ["45"], ["ב-919/15"])
        self.assertEqual(words, ["הגן", "ב-919/15", "45"])

    def test_a_raised_number_inside_a_word_is_a_formula(self):
        image, line = page([FIRST, ("PV", 400, "HHH"), ("SC", 520, "HHH")], [("2", 490, 96)])
        line.words[1:] = [OcrWord("PV*SC", [400.0, 96.0, 600.0, 140.0], 80.0)]
        note_marks.read(image, with_note(line, "2"), Scripted("2"), Scripted("PVSC", lang="heb"))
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
        tiny = lambda draw: draw.rectangle((388, 124, 389, 125), fill=30)  # two pixels, as in small print on a rough scan
        self.assertEqual(self.marks(("2", 383, 96), change=tiny), [])

    def test_a_quotation_mark_is_not_the_number_99(self):
        end = 400 + WIDTH
        for number, wanted in (("99", 'word"'), ("98", 'word98')):
            words, _ = self.run_on([("another", 100, "HHHHH"), ('word"', 400, "HHHHHH")], [(number, end + 4, 96)], [number], ["word"])
            self.assertEqual(words[1], wanted)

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

    def test_where_one_reading_differs_the_others_must_be_sure(self):
        mark = note_marks.Mark((0, 0, 14, 20), 1, 30.0, 0.2, 9.0, 236)
        for bracket in (None, (-9, 0, -3, 32)):
            mark.bracket = bracket
            self.assertEqual(note_marks._agreed(mark, [("5", 88.0), ("5", 62.0), ("s", 73.0)]), "")
            self.assertEqual(note_marks._agreed(mark, [("4", 97.0), ("4", 97.0), ("d", 7.0)]), "4")
            self.assertEqual(note_marks._agreed(mark, [("5", 88.0), ("5", 62.0), ("5", 73.0)]), "5")
            # The bracket after it shows that a number stands there: then two are enough, unless the third is another number.
            self.assertEqual(note_marks._agreed(mark, [("a", 72.0), ("7", 70.0), ("7", 93.0)]), "7" if bracket else "")
            self.assertEqual(note_marks._agreed(mark, [("8", 80.0), ("8", 51.0), ("5", 45.0)]), "")


class ClosedNumberTest(unittest.TestCase):
    """"¹⁴)": a raised number with a closing bracket as high as the letters, as old Hebrew books set it."""

    def line(self, over=(), first=FIRST, mark=("14", 366, 96), bracket=346, shade=30, words=(FIRST, SECOND)):
        """The line, with ``over`` = (text, left, right) for what the page's recognizer made of the ink at the number."""
        image, line = page(words)
        draw = ImageDraw.Draw(image)
        draw.text(mark[1:], mark[0], font=SMALL, fill=shade)
        if bracket:
            draw.text((bracket, 98), "(", font=LETTERS, fill=30)
        for text, left, right in over:
            line.words.append(OcrWord(text, [float(left), 96.0, float(right), 146.0], 60.0))
        return image, line

    def read(self, image, line, number="14", again="נפתח", sure=97.0):
        count = note_marks.read(image, with_note(line, number), Scripted(number, sure=sure), Scripted(again, lang="heb"))
        return count, [w.text for w in line.words]

    def test_a_broken_digit_needs_three_matching_readings_of_the_original(self):
        for third in ("5", "S"):
            image, line = self.line([("*)", 345, 390)], mark=("5", 366, 96))
            ImageDraw.Draw(image).rectangle((366, 109, 382, 110), fill=236)
            found = note_marks.look(image, with_note(line, "5"), Scripted("5", "5", third), Scripted("נפתח", lang="heb"))
            if third == "S":
                self.assertFalse(found)
                continue
            mark, = found[0]
            text = "הגן נפתח )"
            edited = note_marks.carry(text, mark)
            self.assertEqual(edited, "הגן נפתח 5)")
            self.assertTrue(note_marks._only_number(text, edited, mark))
            self.assertEqual(line.words[-1].text, "*)")

    def test_the_bracket_is_seen_and_a_straight_letter_is_not_one(self):
        for text, wanted in (("(", True), ("l", False), (")", False)):
            image = Image.new("L", (80, 80), 236)
            ImageDraw.Draw(image).text((30, 20), text, font=LETTERS, fill=30)
            import numpy as np

            from heocr.ocr.pieces import _components

            (ink,) = _components(np.asarray(image) < 130)
            self.assertIs(bool(note_marks._bracket(*ink)), wanted, text)

    def test_signs_read_in_its_place_become_the_number_and_its_bracket(self):
        for seen, wanted in (("*)", "14)"), ("י').", "14)."), ("33),", "14),")):
            self.assertEqual(self.read(*self.line([(seen, 344, 394)])), (1, ["הגן", "נפתח", wanted]))

    def test_it_is_put_in_where_the_page_passed_over_it(self):
        self.assertEqual(self.read(*self.line()), (1, ["הגן", "נפתח", "14)"]))

    def test_it_goes_after_the_word_whose_reading_holds_it(self):
        image, line = self.line()
        line.words[1] = OcrWord("נפתח״).", [344.0, 96.0, 400.0 + WIDTH, 140.0], 80.0)
        self.assertEqual(self.read(image, line), (1, ["הגן", "נפתח", "14)."]))

    def test_a_yod_that_was_the_number_goes_and_a_yod_of_the_word_stays(self):
        for again, wanted in (("נפתח)", ["הגן", "נפתח", "14)"]), ("גל", ["הגן", "נפתחי)"]), ("נפתע", ["הגן", "נפתחי)"])):
            image, line = self.line()
            line.words[1] = OcrWord("נפתחי)", [344.0, 96.0, 400.0 + WIDTH, 140.0], 80.0)
            self.assertEqual(self.read(image, line, again=again)[1], wanted)

    def test_a_bracket_read_with_the_next_word_leaves_it(self):
        image, line = self.line(words=(FIRST, SECOND, (")ראה", 200, "HHH")))
        line.words[2].bbox[2] = 360.0
        self.assertEqual(self.read(image, line), (1, ["הגן", "נפתח", "14)", "ראה"]))

    def test_thin_grey_digits_are_found_when_the_bracket_is_there(self):
        for bracket, count in ((346, 1), (None, 0)):
            self.assertEqual(self.read(*self.line(shade=165, bracket=bracket))[0], count)

    def test_a_reading_that_is_not_sure_is_left(self):
        self.assertEqual(self.read(*self.line(), sure=70.0)[0], 0)

    def test_a_yod_before_a_bracket_in_the_next_column_is_no_number(self):
        image, line = self.line(mark=("5", 345, 96), bracket=325)
        self.assertEqual(self.read(image, line, number="5")[0], 1)
        ImageDraw.Draw(image).text((360, 100), "H", font=LETTERS, fill=30)  # the letter before it, which this line does not have
        self.assertEqual(self.read(image, page((FIRST, SECOND))[1], number="5"), (0, ["הגן", "נפתח"]))

    def test_a_number_nearer_to_the_next_column_is_not_this_lines(self):
        right = 700 + round(LETTERS.getlength("HHHHH"))
        for bracket, letter, count in ((right + 12, None, 1), (right + 60, right + 102, 0)):
            image, line = self.line(mark=("5", bracket + 20, 96), bracket=bracket)
            if letter:
                ImageDraw.Draw(image).text((letter, 100), "H", font=LETTERS, fill=30)
            image, lines = below(*page([FIRST, SECOND], [("5", 383, 96)]), image, line)
            found = note_marks.look(image, lines, Scripted("5"), Scripted("הגן", lang="heb"))
            self.assertEqual(len(found.get(1, [])), count)

    def test_the_second_look_counts_where_the_first_reads_nothing(self):
        image, line = self.line()
        with mock.patch.object(note_marks, "_agreed", side_effect=lambda mark, readings: "14" if mark.soft else ""):
            self.assertEqual(self.read(image, line), (1, ["הגן", "נפתח", "14)"]))

    def test_a_thin_1_read_as_a_stroke(self):
        for box, texts, wanted in (((0, 0, 5, 20), ("1", "i", "]"), "1"), ((0, 0, 5, 20), ("i", "i", "]"), ""), ((0, 0, 12, 20), ("1", "i", "]"), "")):
            mark = note_marks.Mark(box, 1, 30.0, 0.2, 0.5, 236, bracket=(-9, 0, -3, 32))
            self.assertEqual(note_marks._agreed(mark, [(text, 90.0) for text in texts]), wanted)
        open_ended = note_marks.Mark((0, 0, 5, 20), 1, 30.0, 0.2, 0.5, 236)
        self.assertEqual(note_marks._agreed(open_ended, [("1", 90.0), ("i", 90.0), ("i", 90.0)]), "")

    def test_a_number_the_page_read_already_stays_as_it_is(self):
        self.assertEqual(self.read(*self.line([("14)", 344, 394)])), (0, ["הגן", "נפתח", "14)"]))

    def test_a_digit_beside_raised_ink_that_was_not_seen_whole_is_not_taken(self):
        for quoted, right, wanted in ((True, 0.16, ""), (True, 0.5, "1"), (False, 0.16, "1")):
            mark = note_marks.Mark((0, 0, 9, 20), 1, 30.0, 0.2, right, 236, bracket=(-9, 0, -3, 32), quoted=quoted)
            self.assertEqual(note_marks._agreed(mark, [("1", 96.0)] * 3), wanted)

    def test_two_readings_of_the_same_ink(self):
        for texts, wanted in ((("12", "127"), "127"), (("27", ""), "27"), (("47", "17"), None), (("", ""), None)):
            marks = [note_marks.Mark((0, 0, 9, 20), 1, 30.0, 0.2, 0.5, 236, text) for text in texts]
            self.assertEqual(getattr(note_marks._settled(marks), "text", None), wanted)


class PlaceTest(unittest.TestCase):
    def test_a_sign_before_a_word_within_the_line_is_no_number(self):
        image, line = page([(FIRST[0], 670, FIRST[2]), SECOND])
        ImageDraw.Draw(image).text((400 + WIDTH + 3, 96), "14", font=SMALL, fill=30)
        self.assertEqual(note_marks.read(image, with_note(line, "14"), Scripted("14"), Scripted("נפתח", lang="heb")), 0)

    def test_the_ink_of_another_column_is_no_number(self):
        image, line = page([FIRST, SECOND])
        draw = ImageDraw.Draw(image)
        draw.text((345, 100), "H", font=LETTERS, fill=30)
        draw.text((328, 96), "5", font=SMALL, fill=30)
        self.assertEqual(note_marks.read(image, with_note(line, "5"), Scripted("5"), Scripted("נפתח", lang="heb")), 0)

    def test_the_stop_read_with_the_number_stays_behind_it(self):
        image, line = page([FIRST, SECOND], [("14", 370, 96)])
        ImageDraw.Draw(image).text((356, 100), ".", font=LETTERS, fill=30)
        line.words.append(OcrWord("'\".", [354.0, 96.0, 398.0, 142.0], 50.0))
        note_marks.read(image, with_note(line, "14"), Scripted("14"), Scripted("נפתח", lang="heb"))
        self.assertEqual([w.text for w in line.words], ["הגן", "נפתח14."])



class CarryTest(unittest.TestCase):
    """The number, seen in Tesseract's reading, put in a line model's reading of the same line."""

    def carry(self, text, put, before="הגן נפתח", after="ראה"):
        plain = [part.replace(" ", "") for part in (before, after)]
        return note_marks.carry(text, note_marks.Raised(*plain, put))

    def test_it_takes_the_place_of_what_the_reader_made_of_it(self):
        for text, put, wanted in (
                ("הגן נפתח) ראה", " 4)", "הגן נפתח 4) ראה"), ("הגן נפתח'). ראה", "4).", "הגן נפתח4). ראה"), ("הגן נפתח 1), ראה", " 14),", "הגן נפתח 14), ראה"),
                ("הגן נפתחי) ראה", " 4)", "הגן נפתח 4) ראה"), ("הגן נפתח) *) ראה", ") 4)", "הגן נפתח) 4) ראה"), ("הגן נפתח), ראה", ") 4)", "הגן נפתח 4), ראה"),
                ("הגן נפתח* ראה", "4", "הגן נפתח4 ראה"), ("הגן נפתח, ראה", "4,", "הגן נפתח4, ראה"), ("הגן נפתח. ראה", ".4", "הגן נפתח.4 ראה"),
                ("הגן נפתח ראה", "4", "הגן נפתח4 ראה"), ('הגן נפתח"). ראה', '" 4).', 'הגן נפתח" 4). ראה'), ("הגן נפתחֹ ראה", "4", "הגן נפתחֹ4 ראה")):
            self.assertEqual(self.carry(text, put), wanted, (text, put))

    def test_at_the_ends_of_the_line(self):
        self.assertEqual(self.carry("הגן נפתח)...", " 4)", after=""), "הגן נפתח 4)...")
        self.assertEqual(self.carry("הגן נפתח?", "!) 4)", after=""), "הגן נפתח 4)?")
        self.assertEqual(self.carry("הגן נפתח", " 4.", after=""), "הגן נפתח 4.")
        self.assertEqual(self.carry(") ראה הגן", "4)", before="", after="ראה הגן".replace(" ", "")), "4) ראה הגן")
        self.assertEqual(self.carry("ראה הגן", "4)", before="", after="ראההגן"), "4) ראה הגן")

    def test_a_number_run_into_the_year_before_it_comes_out(self):
        self.assertEqual(self.carry("הגן 301945.", " 30.", before="הגן 1945", after=""), "הגן 1945 30.")
        self.assertEqual(self.carry("הגן 1945 ראה", "30", before="הגן 1945"), "הגן 1945 30 ראה")

    def test_a_note_already_in_the_neighboring_digits_is_not_repeated(self):
        for figure in ("71993", "19937", "771993", "199377"):
            number = "7" * (len(figure) - 4)
            self.assertIsNone(self.carry(f"הגן {figure} ראה", " " + number, before="הגן " + figure))
        self.assertEqual(self.carry("הגן 2001 ראה", " 1", before="הגן 2001"), "הגן 2001 1 ראה")

    def test_an_adjacent_number_can_share_a_digit_with_a_separate_mark(self):
        for figure in ("37", "73", "777", "12347", "72345"):
            with self.subTest(figure=figure):
                image, line = page([FIRST, (figure, 400, figure)], [("7", 381, 96)])
                mark, = note_marks.look(image, with_note(line, "7"), Scripted("7"), Scripted(figure, lang="heb"))[0]
                self.assertEqual(note_marks.carry(line.text, mark), line.text + " 7")
                self.assertIsNone(note_marks.carry(line.text, mark._replace(separate=())))
                self.assertIsNone(note_marks.carry(line.text + " 7", mark))

    def test_only_a_confirmed_year_split_can_pass_the_page_guard(self):
        image, line = page([FIRST, ("21993", 400, "1993")], [("2", 380, 96)])
        line.words[1].bbox[0] = 378.0
        mark, = note_marks.look(image, with_note(line, "2"), Scripted("2"), Scripted("1993", lang="heb"))[0]
        old, new = "הגן 21993.", "הגן 1993 2."
        self.assertEqual(note_marks.carry(old, mark), new)
        self.assertTrue(note_marks._only_number(old, new, mark))
        for other in (mark._replace(sure=False), mark._replace(beside_four=False), mark._replace(opening=True),
                      mark._replace(before="הגן1992")):
            self.assertFalse(note_marks._only_number(old, new, other))
        for changed in ("הגן 1993 2", "הגן 1994 2.", "הגן 1993 2 2.", "גן 1993 2."):
            self.assertFalse(note_marks._only_number(old, changed, mark))
        for prefix, suffix in (("1", ""), ("3.", ""), ("", "%"), ("", ".50")):
            self.assertFalse(note_marks._only_number(f"הגן {prefix}21993{suffix}", f"הגן {prefix}1993 2{suffix}", mark))

    def test_a_short_or_distant_group_is_not_a_four_digit_year(self):
        for ink, x in (("199", 400), ("1993", 460)):
            image, line = page([FIRST, ("1993", x, ink)], [("2", 380, 96)])
            marks = note_marks.find(image, line)
            self.assertTrue(marks)
            self.assertFalse(marks[0].beside_four)

    def test_a_number_already_separated_or_at_the_other_edge_stays_once(self):
        self.assertIsNone(self.carry("הגן 1993 7 ראה", " 7", before="הגן 1993"))
        self.assertIsNone(self.carry("הגן 19937 ראה", " 7", before="הגן 1993"))
        self.assertIsNone(self.carry("הגן נפתח 71993", " 7", after="71993"))
        self.assertEqual(self.carry("71993 הגן נפתח ראה", " 7", before="71993 הגן נפתח"), "71993 הגן נפתח 7 ראה")

    def test_an_apostrophe_before_a_separate_number_stays_with_the_word(self):
        self.assertEqual(self.carry("הגן נפתח' ראה", " 1)"), "הגן נפתח' 1) ראה")

    def test_a_last_letter_read_differently_does_not_hide_the_place(self):
        self.assertEqual(self.carry("הגן נפתה ראה", "4"), "הגן נפתה4 ראה")
        self.assertEqual(self.carry("הגן נפתח דאה", "4"), "הגן נפתח4 דאה")

    def test_no_place_where_the_letters_around_it_are_missing(self):
        self.assertIsNone(self.carry("הגן הלך", "4", before="הגן נפתח", after="ראה הלך"))
        # The last letter of the line is gone, so there is nothing for the number to stand behind.
        self.assertIsNone(self.carry("הגן נפת", "4", before="הגן נפתח", after=""))

    def test_a_line_that_has_it_or_whose_letters_differ_there_stays(self):
        for text in ("הגן נפתח4 ראה", "הגן נפתח גם ראה", "הגן נפתחראה", "אחר לגמרי"):
            self.assertIsNone(self.carry(text, "4"), text)

    def test_a_number_the_reader_read_otherwise_goes_only_for_a_sure_one(self):
        for sure, wanted in ((True, "הגן נפתח4 ראה"), (False, None)):
            self.assertEqual(note_marks.carry("הגן נפתח5 ראה", note_marks.Raised("הגןנפתח", "ראה", "4", sure=sure)), wanted)
        # The same for one with a digit more: that can be the bracket after the number.
        for sure, wanted in ((True, "הגן נפתח47 ראה"), (False, None)):
            self.assertEqual(note_marks.carry("הגן נפתח4 ראה", note_marks.Raised("הגןנפתח", "ראה", "47", sure=sure)), wanted)

    def test_an_opening_number_can_be_completed_but_not_contradicted(self):
        for original in ("5 ראה הגן", "5) ראה הגן", "15) ראה הגן"):
            self.assertIsNone(self.carry(original, "4)", before="", after="ראה הגן"))
        self.assertEqual(self.carry("4) ראה הגן", "14)", before="", after="ראה הגן"), "14) ראה הגן")

    def test_a_digit_of_the_number_is_not_taken_for_a_letter_before_it(self):
        # The page's recognizer saw a letter more before the number than the reader did: it is there already.
        self.assertIsNone(self.carry('הגן הנפ"ח17, ראה', "17,", before="הגן הנפיחי"))
        self.assertIsNone(self.carry("17 ראה הגן", "17", before="י", after="ראההגן"))

    def test_a_number_read_before_the_figure_it_follows_is_not_put_twice(self):
        self.assertIsNone(self.carry("הגן נפתח ב-45.919/15", " 45", before="הגן נפתח ב91915", after=""))
        self.assertEqual(self.carry("הגן נפתח ב-919/15.", ". 45", before="הגן נפתח ב91915", after=""), "הגן נפתח ב-919/15. 45")

    def test_the_lines_that_were_looked_at_stay_as_they_were(self):
        image, line = page([FIRST, SECOND], [("14", 370, 96)])
        before = [word.text for word in line.words]
        found = note_marks.look(image, with_note(line, "14"), Scripted("14"), Scripted("נפתח", lang="heb"))
        self.assertEqual([word.text for word in line.words], before)
        self.assertEqual([(one.before, one.after, one.text) for one in found[0]], [("הגןנפתח", "", "14")])
        self.assertTrue(found[0][0].sure)
        found = note_marks.look(image, with_note(line, "14"), Scripted("14", sure=70.0), Scripted("נפתח", lang="heb"))
        self.assertEqual((found[0][0].text, found[0][0].sure), ("14", False))


class PageOrderTest(unittest.TestCase):
    def book(self):
        from heocr.contract import Block, Document, Line, Page

        def block(text, y, *marks):
            box = [80, y, 450, y + 15]
            return Block("text", text, source="ocr", page=0, bbox=box, ocr={"status": "unverified"}, lines=[Line(text, box, _raised=marks)])

        page = Page(0, 600, 1000, "T5", "ocr", coverage={"chars_ocr": 60})
        blocks = [block("הגן נפתח", 300, note_marks.Raised("הגןנפתח", "", "7")),
                  block("והשביל נסגר", 330),
                  block("ראו בספר", 870, note_marks.Raised("", "ראובספר", "7", opening=True)),
                  block("על עצי הגן", 890),
                  block("ועל השבילים.", 910)]
        return Document("0" * 64, 1, "pdf", "test", pages=[page], blocks=blocks)

    def test_a_year_split_and_a_broken_bracket_keep_the_other_lines_in_place(self):
        doc = self.book()
        first, second = doc.blocks[:2]
        first.text = first.lines[0].text = "הגן 21993."
        first.lines[0]._raised = (note_marks.Raised("הגן1993", "", " 2", beside_four=True),)
        image, line = ClosedNumberTest().line([("*)", 345, 390)], mark=("5", 366, 96))
        ImageDraw.Draw(image).rectangle((366, 109, 382, 110), fill=236)
        second.text = second.lines[0].text = "הגן נפתח )"
        second.lines[0]._raised = tuple(note_marks.look(image, with_note(line, "5"), Scripted("5"), Scripted("נפתח", lang="heb"))[0])
        doc.blocks[2].lines[0]._raised = ()
        note_marks.apply(doc)
        self.assertEqual([b.text for b in doc.blocks], ["הגן 1993 2.", "הגן נפתח 5)", "ראו בספר", "על עצי הגן", "ועל השבילים."])
        self.assertEqual(doc.pages[0].signals["ocr_note_marks_read"], 2)
        self.assertEqual(doc.pages[0].coverage["chars_ocr"], 61)  # the separating space adds no ink

    def test_the_last_line_of_a_note_does_not_come_before_its_opening(self):
        from io import BytesIO

        import heocr
        from heocr import paragraphs

        image = BytesIO()
        Image.new("L", (600, 1000), 255).save(image, format="PNG")

        def read(body, doc):
            book = self.book()
            doc.pages, doc.blocks = book.pages, book.blocks

        with mock.patch("heocr.api._readers", return_value={"png": read}):
            doc = heocr.extract(image.getvalue())
        lines = paragraphs._page_lines(doc.blocks, {id(b): i for i, b in enumerate(doc.blocks)}, None)
        self.assertEqual((lines[2].text, lines[2].shown), ("ראו בספר", "7 ראו בספר"))
        self.assertEqual([b.text for b in doc.blocks], ["הגן נפתח7", "והשביל נסגר", "7 ראו בספר", "על עצי הגן", "ועל השבילים."])
        self.assertEqual(doc.pages[0].signals["ocr_note_marks_read"], 2)
        self.assertEqual(doc.pages[0].coverage["chars_ocr"], 62)
        self.assertEqual([b.lines[0].text for b in doc.blocks], [b.text for b in doc.blocks])

    def assert_only_body_call(self, doc, unchanged):
        self.assertEqual(doc.blocks[0].text, "הגן נפתח7")
        self.assertEqual([b.text for b in doc.blocks[1:]], unchanged)
        self.assertEqual(doc.pages[0].signals["ocr_note_marks_read"], 1)

    def test_an_unrelated_restart_does_not_veto_a_note(self):
        for next_column in (True, False):
            doc = self.book()
            last = doc.blocks[-1]
            last.text = last.lines[0].text = "1) הפרק הבא"
            if next_column:
                last.lines[0].bbox = [10, 910, 150, 925]
            else:
                near = doc.blocks[3]
                near.text = near.lines[0].text = "8) על עצי הגן"
            note_marks.apply(doc)
            self.assertEqual(doc.blocks[2].text, "7 ראו בספר")
            self.assertEqual(doc.pages[0].signals["ocr_note_marks_read"], 2)

    def test_a_list_or_a_number_in_a_continuation_keeps_the_call(self):
        for index, text in ((1, "10. פריט"), (3, "2 שנים אחר כך")):
            doc = self.book()
            line = doc.blocks[index].lines[0]
            doc.blocks[index].text = line.text = text
            line.bbox = [80, 650 + 80 * index, 450, 665 + 80 * index]
            before = [b.text for b in doc.blocks[1:]]
            note_marks.apply(doc)
            self.assert_only_body_call(doc, before)

    def test_a_confirmed_preceding_label_separates_notes_from_distant_lists(self):
        for suffix in ("", ":", ")"):
            doc = self.book()
            for index, text, top in ((1, "2. סעיף", 620), (2, "1 ראו בספר", 870),
                                     (3, suffix + " על עצי הגן", 890), (4, "2 המדור", 980)):
                block = doc.blocks[index]
                line = block.lines[0]
                block.text = line.text = text
                line.bbox = [80, top, 450, top + 15]
            doc.blocks[2].lines[0]._raised = (note_marks.Raised("", "ראובספר", "1", opening=True),)
            doc.blocks[3].lines[0]._raised = (note_marks.Raised("", "עלעציהגן", "2", opening=True),)
            note_marks.apply(doc)
            self.assertEqual(doc.blocks[3].text, "2" + suffix + " על עצי הגן")
            self.assertEqual(doc.blocks[1].text, "2. סעיף")
            self.assertEqual(doc.blocks[4].text, "2 המדור")

    def test_conflicting_openings_do_not_erase_a_body_call(self):
        for number in ("7", "6", "8"):
            with self.subTest(number=number):
                doc = self.book()
                doc.blocks[3].lines[0]._raised = (note_marks.Raised("", "עלעציהגן", number, opening=True),)
                before = [b.text for b in doc.blocks[1:]]
                note_marks.apply(doc)
                if number == "8":
                    self.assertEqual(doc.blocks[3].text, "8 על עצי הגן")
                    self.assertEqual(doc.pages[0].signals["ocr_note_marks_read"], 3)
                else:
                    self.assert_only_body_call(doc, before)

    def test_an_existing_label_counts_even_without_a_raised_candidate(self):
        for label in ("7)", "[7]", "7", "(6)", "5) מראה מקום. 7)", "8) ראו גם. 7)", "\u200f7)"):
            with self.subTest(label=label):
                doc = self.book()
                last = doc.blocks[-1]
                last.lines[0].text = last.text = label + " ועל השבילים."
                before = [b.text for b in doc.blocks[1:]]
                note_marks.apply(doc)
                self.assert_only_body_call(doc, before)

    def test_a_label_between_existing_notes_and_a_body_call_can_agree(self):
        doc = self.book()
        for index, text in ((2, "6) ראו בספר"), (4, "8) ועל השבילים.")):
            block = doc.blocks[index]
            block.lines[0].text = block.text = text
            block.lines[0]._raised = ()
        doc.blocks[3].lines[0]._raised = (note_marks.Raised("", "עלעציהגן", "7", opening=True),)
        note_marks.apply(doc)
        self.assertEqual([b.text for b in doc.blocks[2:]], ["6) ראו בספר", "7 על עצי הגן", "8) ועל השבילים."])
        self.assertEqual(doc.blocks[0].text, "הגן נפתח7")

    def test_a_citation_and_a_bare_folio_in_another_margin_are_not_openings(self):
        doc = self.book()
        note = doc.blocks[2]
        note.text = note.lines[0].text = "ראו בספר (עמוד 7)"
        note.lines[0]._raised = (note_marks.Raised("", "ראובספרעמוד7", "7", opening=True),)
        last = doc.blocks[-1]
        last.text = last.lines[0].text = "3 המדור"
        last.lines[0].bbox = [10, 960, 50, 971]
        note_marks.apply(doc)
        self.assertEqual(doc.blocks[2].text, "7 ראו בספר (עמוד 7)")
        self.assertEqual(doc.pages[0].signals["ocr_note_marks_read"], 2)

    def test_existing_bare_label_across_columns_still_vetoes_a_duplicate(self):
        doc = self.book()
        last = doc.blocks[-1]
        last.text = last.lines[0].text = "7 הערה נוספת"
        last.lines[0].bbox = [10, 910, 150, 925]
        before = [b.text for b in doc.blocks[1:]]
        note_marks.apply(doc)
        self.assert_only_body_call(doc, before)

    def test_a_second_note_in_the_same_line_counts_too(self):
        doc = self.book()
        note = doc.blocks[2]
        note.lines[0].text = note.text = "6) ראו בספר. 7) ראו גם"
        note.lines[0]._raised = ()
        doc.blocks[3].lines[0]._raised = (note_marks.Raised("", "עלעציהגן", "7", opening=True),)
        before = [b.text for b in doc.blocks[1:]]
        note_marks.apply(doc)
        self.assert_only_body_call(doc, before)

    def test_a_label_after_the_first_word_cancels_the_whole_page(self):
        for opening in (True, False):
            doc = self.book()
            line = doc.blocks[2].lines[0]
            doc.blocks[2].text = line.text = "3) ראו בספר"
            mark = note_marks.Raised("3ראו", "בספר", "7", opening=opening)
            line._raised = (mark,)
            self.assertEqual(note_marks.carry(line.text, mark), "3) ראו7 בספר")
            before = doc.to_dict()
            note_marks.apply(doc)
            self.assertEqual(doc.to_dict(), before)

    def test_a_changed_letter_or_punctuation_cancels_every_edit(self):
        for text in ("ראו במקום", "ראו בספר!", "ראו  בספר"):
            doc = self.book()
            before = doc.to_dict()
            with mock.patch.object(note_marks, "carry", side_effect=["הגן נפתח7", "7 " + text]):
                note_marks.apply(doc)
            self.assertEqual(doc.to_dict(), before)

    def test_a_reorder_or_collateral_edit_in_the_staged_page_is_discarded(self):
        from heocr.ocr import crnn

        write = crnn._set_line_texts
        for fault in ("order", "text"):
            doc = self.book()
            note = doc.blocks[2]
            note.lines.extend(block.lines[0] for block in doc.blocks[3:])
            note.text = "\n".join(line.text for line in note.lines)
            del doc.blocks[3:]
            before = doc.to_dict()

            def disturb(changes):
                delta = write(changes)
                block = changes[-1][0]
                if fault == "order":
                    block.lines.reverse()
                else:
                    block.lines[1].text += "!"
                block.text = "\n".join(line.text for line in block.lines)
                return delta

            with mock.patch.object(crnn, "_set_line_texts", side_effect=disturb):
                note_marks.apply(doc)
            self.assertEqual(doc.to_dict(), before)

    def test_separate_plain_order_is_preserved_and_a_missing_line_vetoes_edits(self):
        doc = self.book()
        doc._plain_blocks = tuple(reversed(doc.blocks))
        note_marks.apply(doc)
        self.assertEqual([b.text for b in doc._plain_blocks], [b.text for b in reversed(doc.blocks)])
        self.assertIn("7 ראו בספר", doc.text)
        doc = self.book()
        doc._plain_blocks = tuple(doc.blocks[1:])
        before = doc.to_dict()
        note_marks.apply(doc)
        self.assertEqual(doc.to_dict(), before)

    def test_a_number_at_the_right_margin_of_a_latin_citation_may_open_the_note(self):
        doc = self.book()
        line = doc.blocks[2].lines[0]
        doc.blocks[2].text = line.text = "A. Green, Gardens of"
        mark = note_marks.Raised("AGreenGardensof", "", " 7")
        line._raised = (mark,)
        self.assertEqual(note_marks.carry(line.text, mark), "A. Green, Gardens of 7")
        before = doc.to_dict(), doc.text
        note_marks.apply(doc)
        self.assertEqual((doc.to_dict(), doc.text), before)
        self.assertTrue(note_marks._only_number("הגן נפתח", "הגן נפתח 7", mark))
        self.assertTrue(note_marks._only_number("Gardens of", "7 Gardens of", note_marks.Raised("", "Gardensof", "7", opening=True)))

    def test_only_the_digit_run_can_be_replaced(self):
        mark = note_marks.Raised("הגןנפתח", "", "7")
        self.assertTrue(note_marks._only_number("הגן נפתח4", "הגן נפתח7", mark))
        self.assertFalse(note_marks._only_number("הגן נפתח?", "הגן נפתח7", mark))
        self.assertFalse(note_marks._only_number("הגן נפתח", "הגן נפתח7)", mark))


if __name__ == "__main__":
    unittest.main()
