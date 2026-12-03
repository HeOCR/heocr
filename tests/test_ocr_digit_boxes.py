"""``ocr_digit_boxes``: a number written one digit to a box is read as one number, or reported, never guessed."""
from __future__ import annotations

import unittest
from io import BytesIO
from unittest import mock

from PIL import Image, ImageDraw

import heocr
from heocr.ocr.digitboxes import _check_digit_holds, find_rows, put_back, read_rows, without_rows
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord

WIDTH, HEIGHT, CELL, TALL = 1200, 400, 70, 76
LEFT, TOP = 200, 120


def digit(pen, x, y):
    pen.ellipse((x, y, x + 22, y + 34), outline=20, width=5)


def row(pen, cells=9, filled=None, left=LEFT, top=TOP):
    for k in range(cells):
        pen.rectangle((left + k * CELL, top, left + (k + 1) * CELL, top + TALL), outline=20, width=3)
        if filled is None or k in filled:
            digit(pen, left + k * CELL + 24, top + 20)


def sheet(draw, paper=245):
    image = Image.new("L", (WIDTH, HEIGHT), paper)
    draw(ImageDraw.Draw(image))
    return image


def engine(*texts):
    made = mock.Mock(lang="eng", psm=7, version="tesseract invented", route=None, failures=0)
    made.recognize.side_effect = [OcrResult([OcrLine(t, [0, 0, 9, 9], [90.0])]) for t in texts]
    return made


ID = "123456782"  # invented; its last digit checks the others


class FindTest(unittest.TestCase):
    def test_a_row_of_nine(self):
        (found,) = find_rows(sheet(row), 300)
        self.assertEqual(len(found.cells), 9)
        self.assertAlmostEqual(found.bbox[0], LEFT, delta=4)

    def test_a_tilted_row(self):
        self.assertEqual(len(find_rows(sheet(row).rotate(0.4, fillcolor=245), 300)), 1)

    def test_tables_few_boxes_and_wide_cells_stay(self):
        def table(pen):
            row(pen)
            row(pen, top=TOP + TALL)
        self.assertEqual(find_rows(sheet(table), 300), [])
        self.assertEqual(find_rows(sheet(lambda pen: row(pen, cells=4)), 300), [])

        def wide(pen):
            for k in range(5):
                pen.rectangle((100 + 180 * k, 100, 280 + 180 * k, 160), outline=20, width=3)
        self.assertEqual(find_rows(sheet(wide), 300), [])

    def test_a_row_whose_line_is_broken_is_not_read_in_part(self):
        def broken(pen):
            row(pen)
            x = LEFT + 6 * CELL
            pen.rectangle((x + 20, TOP - 4, x + 50, TOP + 5), fill=245)
            pen.rectangle((x + 20, TOP + TALL - 5, x + 50, TOP + TALL + 4), fill=245)
        self.assertEqual(find_rows(sheet(broken), 300), [])


def apart(pen, cells=7):
    for k in range(cells):
        x = LEFT + k * (CELL + 14)
        pen.rectangle((x, TOP, x + CELL, TOP + TALL), outline=20, width=3)
        digit(pen, x + 24, TOP + 20)


def comb(pen, cells=7, tilt=0):
    for k in range(cells + 1):
        x, y = LEFT + k * CELL, TOP + TALL - round(tilt * k * CELL)
        pen.rectangle((x, y - 26, x + 2, y), fill=20)
        if k < cells:
            digit(pen, x + 24, y - 54)
    pen.line((LEFT, TOP + TALL, LEFT + cells * CELL, TOP + TALL - round(tilt * cells * CELL)), fill=20, width=3)


class StylesTest(unittest.TestCase):
    def test_separate_boxes_and_combs(self):
        for style in (apart, comb, lambda pen: comb(pen, tilt=0.006)):
            (found,) = find_rows(sheet(style), 300)
            self.assertEqual(len(found.cells), 7)

    def test_a_stamps_edge_at_the_end_of_separate_boxes(self):
        def touched(pen):
            apart(pen)
            pen.arc((LEFT - 220, TOP - 190, LEFT + 20, TOP + 30), 0, 360, fill=20, width=6)
            letters = LEFT + 7 * (CELL + 14) + 20
            for k in range(4):
                pen.rectangle((letters + 30 * k, TOP + 24, letters + 30 * k + 5, TOP + 60), fill=20)
        (found,) = find_rows(sheet(touched), 300)
        self.assertEqual(len(found.cells), 7)

    def test_part_of_a_comb_or_of_separate_boxes_is_no_row(self):
        def broken_comb(pen):
            comb(pen, cells=11)
            pen.rectangle((LEFT + 6 * CELL + 12, TOP + TALL - 6, LEFT + 6 * CELL + 60, TOP + TALL + 6), fill=245)

        def broken_boxes(pen):
            apart(pen, cells=11)
            x = LEFT + 6 * (CELL + 14)
            pen.rectangle((x + 10, TOP - 4, x + 40, TOP + 5), fill=245)
        self.assertEqual([len(r.cells) for r in find_rows(sheet(broken_comb), 300) if len(r.cells) != 11], [])
        self.assertEqual([len(r.cells) for r in find_rows(sheet(broken_boxes), 300) if len(r.cells) != 11], [])

    def test_underlined_print_is_no_comb(self):
        def words(pen):
            for k in range(9):
                pen.rectangle((LEFT + 40 * k, TOP + 30, LEFT + 40 * k + 5, TOP + 66), fill=20)
            pen.line((LEFT, TOP + TALL, LEFT + 360, TOP + TALL), fill=20, width=3)
        self.assertEqual(find_rows(sheet(words), 300), [])


class MarksTest(unittest.TestCase):
    def line(self, draw):
        (found,) = find_rows(sheet(draw), 300)
        from heocr.ocr.digitboxes import _side_by_side
        return _side_by_side(sheet(draw), found, 300)

    def test_a_loose_foot_stays_with_its_digit(self):
        def feet(pen):
            row(pen)
            for k in range(9):
                pen.rectangle((LEFT + k * CELL + 24, TOP + 60, LEFT + k * CELL + 46, TOP + 63), fill=20)
        image, filled = self.line(feet)
        self.assertEqual(len(filled), 9)
        self.assertGreater(sum(image.crop((0, image.height // 2 + 8, image.width, image.height)).histogram()[:90]), 9 * 22 * 2)

    def test_a_mark_that_runs_into_the_line_makes_the_row_unsure(self):
        def tied(pen):
            row(pen)
            pen.rectangle((LEFT + 24, TOP + 50, LEFT + 46, TOP + TALL), fill=20)
        self.assertEqual(self.line(tied), (None, None))
        (found,) = read_rows(lambda: [engine(), engine()], sheet(tied), 300)
        self.assertIsNone(found.text)


class ReadTest(unittest.TestCase):
    def read(self, first, second, small, draw=row):
        return read_rows(lambda: [engine(first, small), engine(second)], sheet(draw), 300)[0]

    def test_two_of_three_readings_decide(self):
        self.assertEqual(self.read(ID, "923456782", ID).text, ID)
        self.assertEqual(self.read("12345678?", ID, ID).text, ID)
        self.assertIsNone(self.read(ID, "923456782", "").text)

    def test_every_filled_box_must_have_its_digit(self):
        self.assertIsNone(self.read("12345678", "12345678", "12345678").text)

    def test_letters_are_no_number(self):
        self.assertIsNone(self.read("12345678O", "12345678O", "12345678O").text)

    def test_the_check_digit_of_nine(self):
        self.assertTrue(_check_digit_holds(ID))
        self.assertFalse(_check_digit_holds("123456783"))
        self.assertTrue(_check_digit_holds("12052031"))  # a date has none
        wrong = self.read("123456783", "123456783", "123456783")
        self.assertEqual((wrong.text, wrong.check), ("123456783", False))
        self.assertIsNone(self.read("123456783", "123456782", "123456783").text)
        self.assertIsNone(self.read("12345", "12346", "12345", lambda pen: row(pen, cells=5)).text)  # no check digit: all three

    def test_an_empty_box_between_digits_is_a_space_and_empty_rows_are_left(self):
        part = lambda pen: row(pen, filled={0, 1, 3, 4, 5})
        self.assertEqual(self.read("12345", "12345", "12345", part).text, "12 345")
        self.assertEqual(read_rows(lambda: [engine(), engine()], sheet(lambda pen: row(pen, filled=set())), 300), [])

    def test_only_a_certain_row_is_painted_out(self):
        image = sheet(row)
        sure, unsure = self.read(ID, ID, ID), self.read("1", "2", "3")
        self.assertGreater(without_rows(image, [sure], 300).crop(sure.bbox).getextrema()[0], 235)
        self.assertIs(without_rows(image, [unsure], 300), image)

    def test_the_number_joins_its_label(self):
        word = OcrWord("מספר:", [860.0, 140.0, 960.0, 180.0], 91.0)
        out = put_back(OcrResult([OcrLine("מספר:", word.bbox, [91.0], words=[word])]), [self.read(ID, ID, ID)], 300)
        self.assertEqual([l.text for l in out.lines], [f"מספר: {ID}"])
        self.assertTrue(out.lines[0].words[1].inserted)  # a line model leaves such a line alone


class ReaderTest(unittest.TestCase):
    def extract(self, answer, **options):
        def recognize(image, dpi=None, psm=None, **_):
            if psm == 7:
                return OcrResult([OcrLine(answer, [0, 0, 9, 9], [90.0])])
            word = OcrWord("מספר:", [860.0, 140.0, 960.0, 180.0], 91.0)
            return OcrResult([OcrLine("מספר:", list(word.bbox), [91.0], words=[word])])
        made = mock.Mock(lang="heb", psm=3, version="tesseract invented", route=None, failures=0)
        made.recognize.side_effect = recognize
        body = BytesIO()
        sheet(row).save(body, "PNG", dpi=(300, 300))
        with mock.patch("heocr.pdf.reader.engine_for", return_value=made), \
             mock.patch("heocr.pdf.reader.number_engine_for", return_value=made):
            doc = heocr.extract(body.getvalue(), check_numbers=False, ocr_recover_lines=False, **options)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return doc, " ".join(b.text for b in doc.blocks if b.kind != "table")

    def test_on_by_default_and_turned_off(self):
        self.assertIn(f"מספר: {ID}", self.extract(ID)[1])
        doc, text = self.extract(ID, ocr_digit_boxes=False)
        self.assertNotIn(ID, text)
        self.assertNotIn("ocr_digit_boxes", doc.pages[0].signals)

    def test_a_photo_is_left_alone(self):
        with mock.patch("heocr.pdf.reader._taken_by_camera", return_value=True):
            doc, text = self.extract(ID, ocr_photo_pieces=False)
        self.assertNotIn(ID, text)

    def test_a_certain_number_is_text_and_an_uncertain_one_is_reported(self):
        doc, text = self.extract(ID, ocr_digit_boxes=True)
        self.assertIn(f"מספר: {ID}", text)
        self.assertEqual(doc.pages[0].signals["ocr_digit_boxes"], {"read": 1, "unsure": 0, "check_digit": []})
        doc, text = self.extract("123456783", ocr_digit_boxes=True)
        self.assertIn("123456783", text)
        self.assertTrue(any("digit_boxes_check_digit" in b.flags for b in doc.blocks))
        self.assertEqual(doc.unread, [])  # it was read: nothing is missing
        doc, text = self.extract("123", ocr_digit_boxes=True)
        self.assertIn("digit_boxes_unsure", [u.reason for u in doc.unread])

    def test_the_option_needs_ocr_and_a_fixed_profile_refuses_it(self):
        with self.assertRaisesRegex(ValueError, "needs OCR"):
            self.extract(ID, ocr=False, ocr_digit_boxes=True)
        with self.assertRaisesRegex(ValueError, "fixes"):
            self.extract(ID, profile="fast-mix-v3", ocr_capture_type="phone", ocr_digit_boxes=True)


if __name__ == "__main__":
    unittest.main()
