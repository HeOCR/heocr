import os
import re
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

import heocr
from heocr.contract import Block, Line
from heocr.ocr.bidi import logical_left_to_right, logical_with_order, logical_with_plain_quotes
from heocr.ocr.orientation import page_stands
from heocr.ocr.pieces import Piece
from heocr.ocr.tesseract import OcrLine, OcrWord
from tests.test_crnn_cells import many_from_one
from heocr.ocr.crnn import _lone_quote, CrnnReader, LineReading, comparison_lost, ctc_characters, figures, figures_differ, input_width, line_box, mark_blocks, ordered_as, read_page_lines, read_pieces, reread_lines, samekh_in_words, settle_look_alikes, settle_unsure_words, unwritable
from tests.synth.pdf import PdfPage, lines_block, make_pdf


class CrnnTest(unittest.TestCase):
    def test_slash_mistaken_for_final_nun_requires_matching_words_and_confidence(self):
        for seen, first in (
            ("בדיקהן מדגם", "בדיקה / מדגם"),
            ("בדיקה ןמדגם", "בדיקה /מדגם"),
            ("בדיקהןמדגם", "בדיקה/מדגם"),
        ):
            with self.subTest(first=first):
                words = [(word, 95) for word in first.split()]
                self.assertEqual(ordered_as(LineReading(seen), first, words).text, first)
                self.assertEqual(ordered_as(LineReading(seen), first, [(word, 40) for word, _ in words]).text, seen)
                self.assertEqual(ordered_as(LineReading(seen), first, words, restore_slashes=False).text, seen)
        self.assertEqual(
            ordered_as(LineReading("בדיקהן מסמך"), "בדיקה / מדגם", [("/", 95)]).text,
            "בדיקהן מסמך",
        )
        self.assertEqual(ordered_as(LineReading("שעון כבד"), "שעון כבד", [("שעון", 95)]).text, "שעון כבד")

    def test_crop_and_ctc_alignment(self):
        self.assertEqual(line_box(Image.new("L", (100, 75)), [-0.5, 3.1, 105, 9.6], 2), (0, 6, 100, 20))
        self.assertEqual([input_width(w, h) for w, h in [(1, 400), (13, 8), (900, 1)]], [4, 52, 2048])
        self.assertEqual(ctc_characters([0, 1, 1, 0, 1, 2, 2, 0], ("ב", "א")), ("בבא", [1.0, 1.0, 1.0]))
        self.assertEqual(ctc_characters([1, 1, 0, 2], ("ב", "א"), [0.5, 0.75, 1.0, 0.25]), ("בא", [0.75, 0.25]))

    def test_a_wide_gap_between_characters_is_a_space(self):
        alphabet = ("ב", "א", " ")
        self.assertEqual(ctc_characters([1, 0, 0, 0, 2], alphabet, wide=4)[0], "ב א")
        self.assertEqual(ctc_characters([1, 1, 0, 0, 2], alphabet, wide=4)[0], "בא")   # from the character's last frame
        self.assertEqual(ctc_characters([0, 0, 0, 0, 1, 0, 3, 0, 0, 0, 0, 2], alphabet, wide=4)[0], "ב א")   # one is enough

    def test_a_zero_inside_a_word_is_a_samekh(self):
        self.assertEqual(samekh_in_words("מ0פר 10 ב-0 פנ0יה"), "מספר 10 ב-0 פנסיה")
        self.assertEqual(samekh_in_words("10שקל 0א ב0 2026/0841"), "10שקל 0א ב0 2026/0841")

    def test_a_doubled_quote_mark_is_one(self):
        for read, right in (('קב""ט', 'קב"ט'), ("קב\"'ט", 'קב"ט'), ("קב'\"ט", 'קב"ט'), ("קב״״ט", "קב״ט"), ("קב׳״ט", "קב״ט"),
                            ('אמר ""כן" ויצא', 'אמר "כן" ויצא'), ('אמר "כן"" ויצא', 'אמר "כן" ויצא'), ("אמר ״״כן״", "אמר ״כן״")):
            with self.subTest(read):
                self.assertEqual(samekh_in_words(read), right)
        for kept in ('ראה "עמ\'" שם', 'קב"ט', "קב'", 'אמר "" ויצא', 'say ""yes""', "ב-0"):  # a geresh before a closing quote, Latin, an empty pair
            with self.subTest(kept):
                self.assertEqual(samekh_in_words(kept), kept)

    def test_print_the_model_cannot_write(self):
        alphabet = tuple("אבגדהוזחטיכלםמנסעפצקרשת 0123456789.,")
        self.assertTrue(unwritable("שָׁלוֹם", alphabet))
        self.assertTrue(unwritable("café", alphabet))
        self.assertFalse(unwritable("שלוֹם 12\u200f \u200e3 © ■", alphabet))  # a speck, controls and marks are no reason

    def test_look_alikes_are_settled_by_tesseract(self):
        self.assertEqual(settle_look_alikes("פריטים ltem-o1 לפי 2oo9/125/EC", "פריטים Item-01 לפי 2009/125/EC"), "פריטים Item-01 לפי 2009/125/EC")
        self.assertEqual(settle_look_alikes("m.bar3l www.ofek.co.il", "m.bar31 www.ofek.c0.il"), "m.bar3l www.ofek.co.il")
        self.assertEqual(settle_look_alikes("O2 ל-5O", "O2 ל-50"), "O2 ל-50")
        self.assertEqual(settle_look_alikes("local l5", "Local 15"), "local l5")
        self.assertEqual(ordered_as(LineReading("ltem-o1 פריט", (), "פריט ltem-o1"), "פריט Item-01").text, "פריט Item-01")

    def test_a_lost_comparison_sign(self):
        self.assertTrue(comparison_lost("with T<49.1 in both", "with T449.1 in both"))
        self.assertTrue(comparison_lost("גיל ≥ 18", "גיל > 18"))
        self.assertFalse(comparison_lost("with p < 0.05", "wiih p < 0.05"))
        self.assertFalse(comparison_lost("תפריט > קובץ", "תפריט קובץ"))  # beside no number: often a speck
        self.assertFalse(comparison_lost("12 שקל", "12 שקל"))

    def test_a_number_in_brackets_after_a_latin_word(self):
        for seen, text in (("תולעמ pH (19) רדחב", "בחדר pH (19) מעלות"), ("לודג (12) תיב", "בית (12) גדול"),
                           ("קהבומ (p<0.05) לדבהה", "ההבדל (p<0.05) מובהק"), ("שדח (OECD) קוח", "חוק (OECD) חדש"),
                           ("וליק 50 > לקשמ", "משקל < 50 קילו")):
            self.assertEqual(CrnnReader._logical(seen)[0], text)

    def test_quoted_english_names_keep_their_places(self):
        def reading(visual):
            return LineReading(logical_with_order(visual)[0], quoted=logical_with_plain_quotes(visual))

        names = reading("שדח Dell״ (Latitude) ונינק")  # the closing quotation mark, read as a gershayim
        self.assertEqual(names.text, "קנינו (Latitude) ״Dell חדש")
        self.assertEqual(ordered_as(names, 'קנינו Dell" (Latitude) חדש').text, "קנינו Dell״ (Latitude) חדש")
        self.assertEqual(ordered_as(names, 'קנינו (Latitude) "Dell חדש').text, names.text)  # Tesseract saw the other order
        self.assertEqual(ordered_as(names, "").text, names.text)
        numbered = reading("שדח Dell״ (Latitude) [7] ונינק")
        self.assertEqual(ordered_as(numbered, 'קנינו Dell" (Latitude) [7] חדש').text, "קנינו Dell״ (Latitude) [7] חדש")
        lost = reading("שדח Dell״ (Latitude) [7]ב םישמתשמ")  # and the opening one was not read
        self.assertEqual(ordered_as(lost, 'משתמשים ב[7] Dell" (Latitude) חדש').text, lost.quoted)
        typed = reading("שדח ״Lenovo״ Dell ונינק")  # typed as gershayim, as Hebrew keyboards do: both have their partner
        self.assertEqual(typed.text, "קנינו Dell ״Lenovo״ חדש")
        self.assertEqual(ordered_as(typed, 'קנינו "Lenovo" Dell חדש').text, typed.text)  # Tesseract can't tell a typed gershayim
        sequence = LineReading("קוד: ATA-ACC-CGG")  # Tesseract's own order is not taken over
        self.assertEqual(ordered_as(sequence, "קוד: CGG-ACC-ATA").text, "קוד: ATA-ACC-CGG")

    def test_figures_after_an_item_number_in_a_column(self):
        for left, text in (("4321/2019 .1", "1. 4321/2019"), ("3.5.2019 .2", "2. 3.5.2019"), ("3.5.2019 2", "2 3.5.2019"),
                           ("9.8.2020 - 3.5.2019 .8", "8. 3.5.2019 - 9.8.2020")):
            with self.subTest(left):
                reading = LineReading(text, (), left)
                self.assertEqual(ordered_as(reading, left, in_column=True).text, text)
                self.assertEqual(ordered_as(reading, left).text, left)  # elsewhere Tesseract's order stands
                self.assertEqual(ordered_as(reading, left, in_column=True, english_above=lambda: True).text, left)
        for left, text in (("12 34", "34 12"), ("1 234 567", "567 234 1")):
            self.assertEqual(ordered_as(LineReading(text, (), left), left, in_column=True).text, left)

    def test_quotation_marks_without_a_partner(self):
        for text in ("קנינו (Latitude) ״Dell חדש", "Dell״ (Latitude)", '"(Latitude) ״Dell', "'Dell", "ר׳ יהודה (Dell) ״Lenovo"):
            with self.subTest(text=text):
                self.assertTrue(_lone_quote(text))
        for text in ("קנינו Dell ״Lenovo״ חדש", "“Dell” (Latitude)", "צה״ל וארה״ב", 'בע"מ (Dell)', "", "Dell's (Latitude)", "(״Dell״)", "עמ׳ 5, Dell ״Lenovo״", "ס' 7 'שלום'"):
            with self.subTest(text=text):
                self.assertFalse(_lone_quote(text))

    def test_an_english_line_keeps_its_order(self):
        reading = LineReading("גינת הנחל Our partner group", (), "Our partner group גינת הנחל")
        self.assertEqual(ordered_as(reading, "Our partner qroup גינת הנחל").text, "Our partner group גינת הנחל")
        self.assertEqual(ordered_as(reading, "גינת הנחל Our partner qroup").text, "גינת הנחל Our partner group")
        self.assertEqual(ordered_as(reading, "").text, reading.text)
        self.assertEqual(ordered_as(LineReading(".inJune", (), "inJune."), "in June.").text, "inJune.")
        self.assertEqual(ordered_as(LineReading("א 1"), "1 א").text, "א 1")  # one order only

    def test_a_list_of_numbers_that_starts_at_the_right(self):
        def read(visual, first):
            return ordered_as(LineReading(logical_with_order(visual)[0], (), logical_left_to_right(visual)), first).text

        for visual, first, text in (
            ("3 ,8 ,17 ,40", "3 ,8 ,17 ,40", "40, 17, 8, 3"), ("3 ,8 ,17 ,40", "3, 8, 17, 40", "40, 17, 8, 3"),
            ("201 ,305 ,412", "201,305,412", "412, 305, 201"), ("6 ,14", "6 ,14", "14, 6"),
            ("3 ,8 2 51046", "3 ,8 2 51046", "51046 2 8, 3"),  # a row of a table
            ("3, 8, 17, 40", "3, 8, 17, 40", "3, 8, 17, 40"),  # starts at the left
            ("12 ,500", "12,500", "12 ,500"), ("12 ,500 7", "12,500 7", "12 ,500 7"),  # an amount
            ("1,250 3,400", "1,250 3,400", "1,250 3,400"), ("5 ,7 Item", "5 ,7 Item", "5 ,7 Item"),
        ):
            with self.subTest(visual=visual, first=first):
                self.assertEqual(read(visual, first), text)

    def test_a_list_of_numbers_that_goes_on_from_an_english_line(self):
        reader = Mock(alphabet=tuple("0123456789 ,."), convention_aware=False)
        reader.read_many.side_effect = lambda crops, **options: [
            LineReading(logical_with_order(text)[0], (), logical_left_to_right(text), confidence=0.99) for text in self.seen]
        doc = SimpleNamespace(_crnn=reader, _deadline=None)

        def last(*lines, cells=None, gap=6):
            self.seen = lines
            found = [OcrLine(text, [20.0, 10.0 + k * (20 + gap), 300.0, 30.0 + k * (20 + gap)], words=[OcrWord(w, [20.0, 10.0, 40.0, 30.0], 90.0) for w in text.split()])
                     for k, text in enumerate(lines)]
            return reread_lines(doc, Image.new("L", (400, 400), 255), found, cells=cells)[-1].text

        english, numbers = "as set out in sections", "3 ,8 ,17 ,40"
        self.assertEqual(last(numbers), "40, 17, 8, 3")
        self.assertEqual(last(english, numbers), numbers)
        self.assertEqual(last(english, "1 ,2 ,5", numbers), numbers)  # numbers all the way up to the English line
        self.assertEqual(last("לפי סעיפים", numbers), "40, 17, 8, 3")
        self.assertEqual(last("לפי Act", numbers), "40, 17, 8, 3")
        self.assertEqual(last(english, "לפי סעיפים", numbers), "40, 17, 8, 3")
        self.assertEqual(last(english, numbers, cells=[1, 2]), "40, 17, 8, 3")  # another cell
        self.assertEqual(last(english, numbers, gap=60), "40, 17, 8, 3")  # far above

    def test_figures_are_compared_as_a_set(self):
        self.assertTrue(figures_differ("סעיף 9197", "סעיף 919"))
        self.assertTrue(figures_differ("סעיף", "סעיף 5"))
        self.assertFalse(figures_differ("2 מתוך 40, 15%", "15% מתוך 40 2"))

    def read_lines(self, pairs, inserted=(), sure=80.0, checks=None, flags=(), image=None, column=False):
        """A block of OCR lines, each Tesseract's reading with the line model's, after ``read_page_lines``."""
        lines = [Line(text, [10, 20 * i, 90, 20 * i + 12], _words=tuple((word, sure + i) for word in text.split()),
                      _inserted=i in inserted) for i, (text, _) in enumerate(pairs)]
        block = Block("text", "\n".join(line.text for line in lines), page=3, bbox=[10, 0, 90, 200], lines=lines, source="ocr",
                      ocr={"engine": "tesseract", "words": 7, "mean_confidence": 91.0}, checks=checks, flags=list(flags))
        reader = Mock(sha256="0" * 64, version="test", alphabet=tuple("אבגדהוזחטיךכלםמןנסעףפץצקרשת0123456789.,:/-% "))
        reader.read_many.return_value = [reading if reading is None else LineReading(reading, tuple((f, 0.97) for f in figures(reading)))
                                         for _, reading in pairs]
        doc = SimpleNamespace(_crnn=reader, _deadline=None, unread=[], options={}, _reading_columns=column)
        read_page_lines(doc, [block], image or Image.new("L", (100, 220), 255), 1.0)
        return block, doc

    def test_tesseracts_own_figures_after_an_item_number(self):
        for column, text in ((True, "7. 3.5.2019"), (False, "3.5.2019 .7")):
            block, _ = self.read_lines([("3.5.2019 .7", None)], column=column)
            self.assertEqual((block.text, block.lines[0].text), (text, text))
        self.assertEqual(self.read_lines([("3.5.2019 .7", None), ("פריט", "פריט")], column=True)[0].text, "7. 3.5.2019\nפריט")

    def test_a_dialogue_dash_needs_a_stroke_and_the_same_opening_word(self):
        image = Image.new("L", (100, 220), 255)
        for y in (0, 20, 60, 80):
            image.paste(0, (81, y + 5, 90, y + 7))
        image.paste(0, (86, 41, 88, 46))  # a real quote
        image.paste(0, (89, 41, 91, 46))
        block, _ = self.read_lines([("– שלום רב", '"שָלום לך'), ("—מתי נשוב", " מתי נשוב"),
                                    ("– שלום רב", '"שלום רב'), ("– מה קרה", "לא קרה"),
                                    ("-12 מעלות", "12 מעלות")], image=image)
        self.assertEqual(block.text, '– שָלום לך\n—מתי נשוב\n"שלום רב\nלא קרה\n-12 מעלות')

    def test_ellipses_stay_at_matching_hebrew_word_boundaries(self):
        block, _ = self.read_lines([("רגע... עוד… מעט !...", "רֶגע. עוד מעט!.."),
                                    ("אמרו לנו…", "אמרו לנו.."), ("ספר... חדש", "ספר. אחר"),
                                    ("היה... היה היה", "היה. היה היה"), ("מרחק 1...3", "מרחק 1.3"),
                                    ("מחר...", "מחר"), ("חכו...", "חכו…")])
        self.assertEqual(block.text, "רֶגע... עוד… מעט!...\nאמרו לנו…\nספר. אחר\nהיה. היה היה\nמרחק 1.3\nמחר\nחכו…")

    def test_lines_whose_figures_differ_keep_both_readings(self):
        block, doc = self.read_lines([("סעיף 9197 ועוד 12", "סעיף 919 ועוד 12"), ("שורה 5", "שורה 5"), ("רק מילים", "רק 3 מילים")])
        self.assertEqual([line.text for line in block.lines], ["סעיף 919 ועוד 12", "שורה 5", "רק 3 מילים"])
        self.assertIn("number_readers_differ", block.flags)
        self.assertEqual(doc.unread, [])
        self.assertEqual(block.checks["number_readings"], [
            {"first": "9197", "second": "919", "first_confidence": 80.0, "second_confidence": 97.0, "second_model": "crnn",
             "bbox": [10, 0, 90, 12], "used": True},
            {"first": "", "second": "3", "first_confidence": None, "second_confidence": 97.0, "second_model": "crnn",
             "bbox": [10, 40, 90, 52], "used": True}])

    def test_an_unsure_word_gives_way_to_tesseracts(self):
        words = (("הפעילות", 91.0), ("מתקיימת", 92.0), ("בשעות", 93.0), ("בבוקר.", 90.0))
        read = "הפעילית מתקיימת בשעות הביקר."
        self.assertEqual(settle_unsure_words(read, {"הפעילית", "הביקר"}, words), "הפעילות מתקיימת בשעות בבוקר.")
        self.assertEqual(settle_unsure_words(read, {"הביקר"}, words), "הפעילית מתקיימת בשעות בבוקר.")   # the model is sure of the rest
        self.assertEqual(settle_unsure_words(read, {"הפעילית"}, (("הפעילות", 60.0),) + words[1:]), read)  # Tesseract is not
        self.assertEqual(settle_unsure_words("שלום לכם", {"שלום"}, (("חשבון", 95.0), ("לכם", 95.0))), "שלום לכם")  # another word
        self.assertEqual(settle_unsure_words("שָׁלוֹם הביקר", {"הביקר"}, (("שלום", 95.0), ("הבוקר", 95.0))), "שָׁלוֹם הביקר")  # niqqud
        self.assertEqual(settle_unsure_words("מכתב רחב", {"רחב"}, (("מכתב", 95.0),)), "מכתב רחב")  # nothing stands there

    def test_a_mostly_latin_line_stays_tesseracts_and_its_figures_are_recorded(self):
        for more, engine in (([("שורה ראשונה", "שורה ראשונה")], "crnn"), ([], "tesseract")):
            with self.subTest(engine):
                block, _ = self.read_lines([*more, ("Flat on floor", "Flat 17 on floor"), ("Blood type B+", "Blood type B-")])
                self.assertEqual([line.text for line in block.lines[len(more):]], ["Flat on floor", "Blood type B+"])
                self.assertEqual([(entry["first"], entry["second"], entry["used"]) for entry in block.checks["number_readings"]], [("", "17", False)])
                self.assertEqual(block.flags.count("number_readers_differ"), 1)
                self.assertEqual(block.ocr["engine"], engine)
                self.assertNotIn("crnn_low_confidence_lines", block.flags)
        with patch("heocr.ocr.crnn.unwritable", return_value=False):  # the test's alphabet has no Latin letters
            block, _ = self.read_lines([("Part K7-OO46 here", "Part K7-0046 here")])
        self.assertEqual(block.text, "Part K7-0046 here")
        self.assertEqual(block.flags, ["number_readers_differ"])

    def test_the_number_check_of_a_kept_line_stays(self):
        kept, gone = ({"first": first, "second": second, "first_confidence": 96.0, "second_confidence": 45.0, "model": "eng"}
                      for first, second in (("4", "17%"), ("8", "88")))
        block, _ = self.read_lines([("17% x 4 0", None), ("שורה 88", "שורה 8")], checks={"number_readings": [kept, gone]},
                                   flags=["numbers_from_second_reading"])
        self.assertEqual([line.text for line in block.lines], ["17% x 4 0", "שורה 8"])
        self.assertEqual(block.checks["number_readings"][0], kept)
        self.assertEqual([entry["second"] for entry in block.checks["number_readings"]], ["17%", "8"])
        self.assertEqual(block.flags, ["numbers_from_second_reading", "crnn_low_confidence_lines", "number_readers_differ"])

    def test_a_line_the_model_cannot_write_keeps_tesseracts_text(self):
        block, doc = self.read_lines([("שָׁלוֹם 12", "שלום 18"), ("שורה", "שורת")])
        self.assertEqual(block.text, "שָׁלוֹם 12\nשורת")
        self.assertIn("crnn_characters_missing", block.flags)
        self.assertNotIn("crnn_low_confidence_lines", block.flags)
        self.assertEqual(doc.unread, [])
        self.assertEqual(block.ocr["engine"], "crnn")
        block, _ = self.read_lines([("שָׁלוֹם", "שלום")])
        self.assertEqual((block.ocr["engine"], block.flags), ("tesseract", ["crnn_characters_missing"]))

    def test_a_line_whose_comparison_sign_the_model_lost_keeps_tesseracts_text(self):
        block, _ = self.read_lines([("טווח T<49.1", "טווח T449.1"), ("שורה", "שורת")])
        self.assertEqual(block.text, "טווח T<49.1\nשורת")
        self.assertIn("crnn_characters_missing", block.flags)
        self.assertIsNone(block.checks)

    def test_an_empty_reading_erases_no_line(self):
        block, _ = self.read_lines([("שורה 12", ""), ("שורה", "שורת")])
        self.assertEqual(block.text, "שורה 12\nשורת")
        self.assertIn("crnn_empty_line", block.flags)
        self.assertIsNone(block.checks)
        block, _ = self.read_lines([("שורה 12", " ")])
        self.assertEqual((block.text, block.ocr["engine"], block.flags), ("שורה 12", "tesseract", ["crnn_empty_line"]))

    def test_dirt_goes_where_the_model_sees_nothing(self):
        block, _ = self.read_lines([("-- יי. 0", ""), ("שורה", "שורת")], sure=41.0)
        self.assertEqual([line.text for line in block.lines], ["", "שורת"])
        self.assertIn("crnn_empty_line", block.flags)

    def test_the_cells_of_an_unruled_table_are_read(self):
        from heocr.pdf.ocrrows import Piece as CellPiece, TableRows
        from heocr.pdf.reader import _ocr_row_tables

        def piece(text, x, y, sure=80.0):
            words = [OcrWord(word, [x + 30 * k, y, x + 30 * k + 25, y + 14], sure) for k, word in enumerate(text.split())]
            return CellPiece(OcrLine(text, [x, y, x + 100, y + 14], [sure] * len(words), words=words), words)

        rows = [[[piece("תפוח", 200, 10)], [piece("9197", 20, 10)]], [[piece("אגס ירוק", 200, 40)], [piece("12", 20, 40)]], [[piece("תות", 200, 70)], []]]
        table = TableRows(rows, [cell[0].line for row in rows for cell in row if cell])
        reader = Mock(sha256="0" * 64, version="test", alphabet=tuple("אבגדהוזחטיךכלםמןנסעףפץצקרשת0123456789.,:/-% "))
        texts = ["תפוח", "919", "אגס ירוק", "", None]
        reader.read_many.return_value = [None if text is None else LineReading(text, tuple((f, 0.97) for f in figures(text)), None, 0.9) for text in texts]
        doc = SimpleNamespace(_crnn=reader, _deadline=None, _rtl=True, _photo=False, options={})
        engine = Mock(lang="heb", psm=3, version="t", route=None)
        blocks, count = _ocr_row_tables(doc, 0, engine, [table], 2.0, Image.new("L", (320, 100), 255))
        block, = blocks
        self.assertEqual([[cell.text for cell in row] for row in block.cells], [["תפוח", "919"], ["אגס ירוק", "12"], ["תות", ""]])
        self.assertEqual([["crnn_cell_read" in cell.flags for cell in row] for row in block.cells], [[True, True], [True, False], [False, False]])
        self.assertIn("number_readers_differ", block.flags)
        entry, = block.checks["number_readings"]
        self.assertEqual((entry["first"], entry["second"], entry["row"], entry["column"], entry["bbox"]), ("9197", "919", 0, 1, [10.0, 5.0, 22.5, 12.0]))
        self.assertEqual(count, sum(len(cell.text.replace(" ", "")) for row in block.cells for cell in row))
        doc._crnn = None
        plain, _ = _ocr_row_tables(doc, 0, engine, [table], 2.0, Image.new("L", (320, 100), 255))
        self.assertEqual([[cell.text for cell in row] for row in plain[0].cells], [["תפוח", "9197"], ["אגס ירוק", "12"], ["תות", ""]])

    def test_a_mostly_latin_cell_of_an_unruled_table_stays_tesseracts_and_its_figures_are_recorded(self):
        from heocr.pdf.ocrrows import Piece as CellPiece, TableRows
        from heocr.pdf.reader import _ocr_row_tables

        def piece(text, x, y):
            words = [OcrWord(word, [x + 30 * k, y, x + 30 * k + 25, y + 14], 80.0) for k, word in enumerate(text.split())]
            return CellPiece(OcrLine(text, [x, y, x + 100, y + 14], [80.0] * len(words), words=words), words)

        rows = [[[piece("Flat 12 unit", 200, 10)], [piece("5", 20, 10)]], [[piece("Total +17 NIS", 200, 40)], [piece("6", 20, 40)]], [[piece("Same 8", 200, 70)], [piece("7", 20, 70)]]]
        table = TableRows(rows, [cell[0].line for row in rows for cell in row])
        reader = Mock(sha256="0" * 64, version="test", alphabet=tuple("אבג0123456789+- FlatuniTolNISsme"))
        for others in ("read", "kept"):
            texts = ["Flat 17 unit", "5", "Total -17 NIS", "6", "Same 8", "7"]
            reader.read_many.return_value = [None if others == "kept" and len(text) == 1 else LineReading(text, tuple((f, 0.97) for f in figures(text)), None, 0.9) for text in texts]
            doc = SimpleNamespace(_crnn=reader, _deadline=None, _rtl=True, _photo=False, options={})
            with self.subTest(others):
                block = _ocr_row_tables(doc, 0, Mock(lang="heb", psm=3, version="t", route=None), [table], 2.0, Image.new("L", (320, 100), 255))[0][0]
                self.assertEqual([row[0].text for row in block.cells], ["Flat 12 unit", "Total +17 NIS", "Same 8"])
                self.assertEqual([(e["first"], e["second"], e["used"], e["row"]) for e in block.checks["number_readings"]], [("12", "17", False, 0), ("+17", "-17", False, 1)])
                self.assertEqual([row[0].flags for row in block.cells], [["number_readers_differ"], ["number_readers_differ"], []])
                self.assertIn("number_readers_differ", block.flags)

    def test_an_earlier_reading_of_a_number_goes_where_the_model_overwrote_it(self):
        from heocr.pdf.ocrrows import Piece as CellPiece, TableRows
        from heocr.pdf.reader import UNCONFIRMED, _ocr_row_tables

        def cell(text, x, y, **more):
            words = [OcrWord(text, [x, y, x + 40, y + 14], 80.0, **more)]
            return [CellPiece(OcrLine(text, [x, y, x + 40, y + 14], [80.0], words=words), words)]

        old = {"first": "3", "first_confidence": 50.0, "second_confidence": 95.0, "model": "eng"}
        rows = [[cell("תפוח", 200, 10), cell("8", 20, 10, unconfirmed=True)], [cell("אגס", 200, 40), cell("12", 20, 40, unconfirmed=True)]]
        for row, number in zip(rows, ("8", "12")):
            row[1][0].line.number_readings, row[1][0].line.numbers_replaced = [{**old, "second": number}], 1
        table = TableRows(rows, [c[0].line for row in rows for c in row])
        reader = Mock(sha256="0" * 64, version="test", alphabet=tuple("אבגדהוזחטיךכלםמןנסעףפץצקרשת0123456789 "))
        doc = SimpleNamespace(_crnn=reader, _deadline=None, _rtl=True, _photo=False, options={})
        engine = Mock(lang="heb", psm=3, version="t", route=None)

        def read(texts):
            reader.read_many.return_value = [None if text is None else LineReading(text, tuple((f, 0.97) for f in figures(text)), None, 0.9) for text in texts]
            return _ocr_row_tables(doc, 0, engine, [table], 2.0, Image.new("L", (320, 100), 255))[0][0]

        block = read(["תפוח", "6", "אגס", None])  # the model reads another figure in the first row and leaves the second to Tesseract
        self.assertEqual([row[1].text for row in block.cells], ["6", "12"])
        self.assertEqual([UNCONFIRMED in row[1].flags for row in block.cells], [False, True])
        self.assertEqual([(r["first"], r["second"], r.get("second_model")) for r in block.checks["number_readings"]], [("3", "12", None), ("8", "6", "crnn")])
        self.assertIn("numbers_from_second_reading", block.flags)
        self.assertEqual(block.ocr["number_words_replaced"], 1)
        block = read(["תפוח", "6", "אגס", "12"])
        self.assertEqual([r["second"] for r in block.checks["number_readings"]], ["6"])
        self.assertNotIn("numbers_from_second_reading", block.flags)
        self.assertNotIn("number_words_replaced", block.ocr)
        self.assertEqual([UNCONFIRMED in row[1].flags for row in block.cells], [False, True])  # the same figure: still borne out by nothing else
        doc._crnn = None
        self.assertEqual(_ocr_row_tables(doc, 0, engine, [table], 2.0)[0][0].ocr["number_words_replaced"], 2)

    def test_a_photo_is_read_piece_by_piece(self):
        def line(i, words, sure=80.0, **more):
            made = [OcrWord(word, [10 * k, 40 * i, 10 * k + 8, 40 * i + 20], sure, **more) for k, word in enumerate(words)]
            return OcrLine(" ".join(words), [0, 40 * i, 100, 40 * i + 20], [sure] * len(made), (str(i), "0"), made), i

        pieces = [Piece((50.0, 40.0 * i + 10), 100.0, 20.0, 0.0) for i in range(6)]
        read = [line(0, ["סעיף", "9197"]), line(1, ["שלום", "עולם"]), line(2, ["☐", "כן"], inserted=True), line(3, ["T<49.1"]), line(4, ["נשאר"])]
        texts = ["סעיף 919", "שלום לך עולם", "כן", "T449.1", None, "חדש"]
        reader = Mock(sha256="0" * 64, version="test", alphabet=tuple("אבגדהוזחטיךכלםמןנסעףפץצקרשת0123456789.,:/-%<T "))
        reader.read_many.return_value = [text and LineReading(text, tuple((f, 0.97) for f in figures(text)), None, 0.9) for text in texts]
        doc = SimpleNamespace(_crnn=reader, _deadline=None)
        out = read_pieces(doc, Image.new("RGB", (120, 260), "white"), pieces, read, 2.0)
        self.assertEqual([(line.text, i) for line, i in out],
                         [("סעיף 919", 0), ("שלום לך עולם", 1), ("☐ כן", 2), ("T<49.1", 3), ("נשאר", 4), ("חדש", 5)])
        self.assertEqual([word.bbox for word in out[0][0].words], [word.bbox for word in read[0][0].words])  # as many words as before
        self.assertEqual([word.text for word in sorted(out[1][0].words, key=lambda word: -word.bbox[0])], ["שלום", "לך", "עולם"])
        self.assertEqual([line.confidences[0] for line, _ in out], [80.0, 80.0, 80.0, 80.0, 80.0, 90.0])
        entry, = out[0][0].number_readings
        self.assertEqual((entry["first"], entry["second"], entry["second_model"], entry["bbox"]), ("9197", "919", "crnn", [0.0, 0.0, 50.0, 10.0]))
        block = Block("text", "א", ocr={"engine": "tesseract", "words": 7, "mean_confidence": 91.0, "dpi": 300.0, "status": "unverified"})
        mark_blocks(doc, [block])
        self.assertEqual(block.ocr, {"engine": "crnn", "layout_engine": "tesseract", "model_sha256": "0" * 64, "layout_words": 7,
                                     "layout_confidence": 91.0, "dpi": 300.0, "status": "unverified"})

    def test_the_pointed_reader_gets_room_for_the_vowel_marks_of_a_photo(self):
        from unittest.mock import patch

        from heocr.ocr import crnn
        from heocr.ocr.pieces import POINTED_BELOW

        pieces = [Piece((50.0, 80.0 * i + 30), 100.0, 40.0, 0.0) for i in range(4)]
        texts = ["נִחָם", "נִחָם", "נחם", None]  # marks read again, frames that do not carry the letters, no marks, nothing read
        marks = lambda text, frames, alphabet: crnn.MarkDecoding("נְחָם", 0.0, 2, True) if frames == "good" else crnn.MarkDecoding(text)  # noqa: E731
        as_read = texts[:3]
        for room, aware, prior, expected in ((True, True, None, ["נְחָם", "נִחָם", "נחם"]), (True, True, object(), as_read), (True, False, None, as_read),
                                             (None, True, None, as_read)):  # None: the default, off
            reader = Mock(sha256="0" * 64, version="test", alphabet=tuple("נחם\u05b0\u05b4\u05b8 "), convention_aware=aware, pointing_prior=prior)
            reader.read_many.return_value = [text and LineReading(text, (), None, 0.9) for text in texts]
            reader.frames_many.return_value = ["good", "bad", "good", "good"]
            doc = SimpleNamespace(_crnn=reader, _deadline=None, options={} if room is None else {"crnn": {"pointed_room": room}})
            with self.subTest(room=room, aware=aware, prior=prior), patch.object(crnn, "constrained_marks", marks):
                out = read_pieces(doc, Image.new("RGB", (120, 340), "white"), pieces, [], 1.0)
                self.assertEqual([line.text for line, _ in out], expected)
                self.assertEqual({crop.height for crop in reader.read_many.call_args.args[0]}, {48})  # the letters: as before
                self.assertEqual(reader.frames_many.called, bool(room and aware and prior is None))
                if reader.frames_many.called:
                    self.assertEqual({crop.height for crop in reader.frames_many.call_args.args[0]}, {48 + round(40 * POINTED_BELOW)})

    def test_the_pointed_reader_reads_again_only_the_lines_that_are_cut_through(self):
        from unittest.mock import patch

        from heocr.ocr import crnn
        from heocr.ocr.pieces import POINTED_BELOW

        pieces = [Piece((50.0, 80.0 * i + 30), 100.0, 40.0, 0.0) for i in range(3)]
        for bar, expected in (((40, 120, 44, 140), ["נִחָם", "נְחָם", "נִחָם"]), (None, ["נִחָם"] * 3)):
            image = Image.new("RGB", (120, 260), "white")
            if bar:
                image.paste("black", bar)  # goes on past the lower edge of the second line's cut
            reader = Mock(sha256="0" * 64, version="test", alphabet=tuple("נחם\u05b0\u05b4\u05b8 "), convention_aware=True, pointing_prior=None)
            reader.read_many.return_value = [LineReading("נִחָם", (), None, 0.9)] * 3
            reader.frames_many.return_value = ["good"]
            doc = SimpleNamespace(_crnn=reader, _deadline=None, options={"crnn": {"pointed_room": "cut"}})
            with self.subTest(bar=bar), patch.object(crnn, "constrained_marks", lambda *a: crnn.MarkDecoding("נְחָם", 0.0, 2, True)):
                out = read_pieces(doc, image, pieces, [], 1.0)
                self.assertEqual([line.text for line, _ in out], expected)
                self.assertEqual(reader.frames_many.called, bar is not None)
                if bar:
                    self.assertEqual([crop.height for crop in reader.frames_many.call_args.args[0]], [48 + round(40 * POINTED_BELOW)])

    def test_a_line_with_a_word_another_step_put_in_keeps_its_text(self):
        block, doc = self.read_lines([("☐ כן ☑ לא", "כן לא"), ("שורה", "שורת")], inserted=(0,))
        self.assertEqual(block.text, "☐ כן ☑ לא\nשורת")
        self.assertIn("crnn_characters_missing", block.flags)

    def test_whether_a_page_stands_is_still_judged_by_tesseracts_reading(self):
        block, _ = self.read_lines([("שורה אחת כאן", "שורה אחת כאן")])
        for words, confidence, stands in ((90, 95.0, True), (90, 20.0, False)):
            block.ocr |= {"layout_words": words, "layout_confidence": confidence}
            self.assertEqual(page_stands([block], mostly_unread=True), stands)

    def test_model_checksum_precedes_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "reader.onnx"
            model.write_bytes(b"placeholder")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                CrnnReader(model, "0" * 64)
            with self.assertRaisesRegex(ValueError, "supply both"):
                heocr.extract(b"x", crnn_model=model)
            with self.assertRaisesRegex(ValueError, "needs a CRNN model"):
                heocr.extract(b"x", crnn_word_confidence=True)
            with self.assertRaisesRegex(ValueError, "needs Hebrew OCR"):
                heocr.extract(b"x", ocr=False, crnn_model=model, crnn_sha256="0" * 64)

    def test_extract_preserves_layout_and_repair_switch(self):
        fake = [sys.executable, str(Path(__file__).parent / "synth" / "fake_tesseract.py")]
        scan = PdfPage(images=[(0, 0, 595, 842)], image_gray=0xFF)
        digital = PdfPage(lines=lines_block(["בגינה צומחים פרחים", "החלון פונה מערבה"]))
        pdf = make_pdf([scan, digital])
        options = {"tesseract": fake, "ocr_model": "heb", "check_numbers": False}
        raw = "המחברת נפתחה ,וירד גשם"
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"FAKE_TESSDATA": directory}):
            os.environ.pop("TESSDATA_PREFIX", None)
            (Path(directory) / "heb.traineddata").write_bytes(b"fake heb model")
            baseline = heocr.extract(pdf, **options)
            with patch("heocr.ocr.crnn.CrnnReader") as constructor:
                reader = constructor.return_value
                many_from_one(reader)
                reader.recognize.return_value = raw
                reader.version = "onnxruntime test"
                reader.sha256 = "0" * 64
                backend = {"crnn_model": "local.onnx", "crnn_sha256": reader.sha256}
                direct = heocr.extract(pdf, **options, **backend, repairs=False)
                repaired = heocr.extract(pdf, **options, **backend)
                words = [
                    {"text": m[0], "start": m.start(), "end": m.end(), "confidence": 80.0,
                     "letter_confidences": [80.0] * len(m[0]), "letter_margins": [65.0] * len(m[0]),
                     "letter_blank_confidences": [5.0] * len(m[0])}
                    for m in re.finditer(r"\S+", raw)
                ]
                reader.read_many.side_effect = lambda crops, *, word_confidence: [
                    LineReading(raw, words=words, scored=raw) for _ in crops
                ]
                scored = heocr.extract(pdf, **options, **backend, crnn_word_confidence=True)


        for old, new in zip(baseline.blocks, direct.blocks, strict=True):
            self.assertEqual(old.bbox, new.bbox)
            self.assertEqual(old.page, new.page)
            self.assertEqual([line.bbox for line in old.lines or []], [line.bbox for line in new.lines or []])
            if old.source == "text_layer":
                self.assertEqual(old, new)
            else:
                self.assertEqual(new.ocr["engine"], "crnn")
                self.assertTrue(all(line.text == raw for line in new.lines))
                self.assertIsNone(new.checks)
        self.assertEqual(repaired.blocks[0].lines[0].text, "המחברת נפתחה, וירד גשם")
        self.assertNotIn("local.onnx", repaired.to_json())
        self.assertEqual(heocr.validate(repaired.to_dict()), [])
        unscored = repaired.to_dict()["blocks"][0]["lines"][0]
        serialized = scored.to_dict()
        self.assertEqual(heocr.validate(serialized), [])
        line = serialized["blocks"][0]["lines"][0]
        self.assertNotIn("words", unscored)
        self.assertEqual(line["text"], unscored["text"])
        self.assertEqual([w["text"] for w in line["words"]], ["המחברת", "גשם"])
        self.assertTrue(all(line["text"][w["start"]:w["end"]] == w["text"] for w in line["words"]))
        line["words"][0]["letter_margins"] = []
        self.assertTrue(heocr.validate(serialized))
