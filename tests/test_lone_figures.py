"""Figures that stand alone, looked at a second time (heocr.ocr.lone): drawn figures, invented text and a scripted reader; one
test with the installed Tesseract."""

import unittest
from io import BytesIO
from unittest import mock

from PIL import Image, ImageDraw, ImageFont

import heocr
from heocr.contract import Cell
from heocr.models import MODELS
from heocr.ocr import OcrUnavailable, lone
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
from heocr.pdf import reader
from tests.test_ocr_tables import tesseract_with_heb


def line_of(*words) -> OcrLine:
    """A line of (text, left, right, confidence) words, 30 pixels high, at the height ``top`` of the first."""
    made = [OcrWord(text, [left, 100, right, 130], confidence) for text, left, right, confidence in words]
    return OcrLine(" ".join(w.text for w in made), [min(w.bbox[0] for w in made), 100, max(w.bbox[2] for w in made), 130],
                   [w.confidence for w in made], ("1", "1"), made)


def drawn(*texts, size=(900, 260)) -> tuple[Image.Image, list]:
    """Grey paper with each (text, left) drawn 30 pixels high or so, and their boxes."""
    image = Image.new("L", size, 236)
    draw, font = ImageDraw.Draw(image), ImageFont.load_default(40)
    boxes = []
    for text, left in texts:
        draw.text((left, 95), text, font=font, fill=30)
        boxes.append(list(draw.textbbox((left, 95), text, font=font)))
    return image, boxes


class Again:
    """Stands in for Tesseract: answers each batch with its next list of (text, confidence), and the last one again."""

    lang, psm, version, route, failures, models, hebrew_page = "heb", 3, "tesseract made up", None, 0, {"heb": "0"}, None

    released = MODELS["heocr_modern_measured"]

    def __init__(self, *batches, page=None):
        self.batches, self.sizes, self.page = list(batches), [], page

    def recognize_batch(self, images, dpi, *, psm):
        assert psm in (7, 8)
        images = list(images)
        self.sizes.append([image.size for image in images])
        answers = self.batches.pop(0) if len(self.batches) > 1 else self.batches[0]
        if isinstance(answers, Exception):
            raise answers
        assert len(answers) == len(images)
        return [OcrResult([line_of((text, 0, 9, confidence))] if text else []) for text, confidence in answers]

    def recognize(self, image, *args, **kwargs):
        return self.page


class WhichWordsTest(unittest.TestCase):
    """Numbers read with some doubt (confidence 70) that stand alone; what is read surely is never looked at again."""

    def alone(self, *lines) -> list[str]:
        return [word.text for _, word, _ in lone.lone_words(lines)]

    def test_a_figure_after_a_wide_gap_stands_alone(self) -> None:
        self.assertEqual(self.alone(line_of(("תפוזים", 700, 800, 95), ("62", 100, 130, 70))), ["62"])
        self.assertEqual(self.alone(line_of(("תפוזים", 700, 800, 95), ("62", 100, 130, 96))), [])

    def test_numbers_in_running_text_do_not(self) -> None:
        self.assertEqual(self.alone(line_of(("בתוך", 700, 800, 95), ("62", 660, 690, 70), ("ימים", 560, 650, 95))), [])

    def test_a_piece_of_another_line_in_the_same_row_counts(self) -> None:
        self.assertEqual(self.alone(line_of(("62", 100, 130, 70)), line_of(("שקל", 140, 200, 95))), [])

    def test_a_price_stands_alone_with_its_currency(self) -> None:
        for sign in ("₪", 'ש"ח'):
            self.assertEqual(self.alone(line_of(("תפוזים", 700, 800, 95), ("62", 100, 130, 70), (sign, 70, 92, 95))), ["62"])
        self.assertEqual(self.alone(line_of(("שילם", 140, 200, 95), ("62", 100, 130, 70), ("₪", 70, 92, 95))), [])

    def test_a_number_stands_alone_with_its_unit(self) -> None:
        self.assertEqual(self.alone(line_of(("מרחק", 700, 800, 95), ("62", 400, 430, 70), ('ק"מ', 350, 390, 95))), ["62"])
        self.assertEqual(self.alone(line_of(("מרחק", 700, 800, 95), ("62", 400, 430, 70), ("km", 440, 480, 95))), ["62"])
        self.assertEqual(self.alone(line_of(("62", 400, 430, 70), ('ק"מ', 350, 390, 95), ("מכאן", 290, 340, 95))), [])  # a sentence goes on
        self.assertEqual(self.alone(line_of(("סעיף", 440, 500, 95), ("62", 400, 430, 70), ("קטן", 350, 390, 95))), [])
        self.assertEqual(self.alone(line_of(("סעיף", 440, 500, 95), ("62", 400, 430, 70))), [])  # the word before a number is no unit

    def test_leading_dots_are_no_text(self) -> None:
        self.assertEqual(self.alone(line_of(("תפוזים", 700, 800, 95), (".....", 140, 690, 40), ("62", 100, 130, 70))), ["62"])
        self.assertEqual(self.alone(line_of(("תפוזים", 700, 800, 95), ("•", 400, 410, 40))), [])  # nor is a bullet a number

    def test_a_short_word_read_badly_may_be_a_figure(self) -> None:
        self.assertEqual(self.alone(line_of(("בב", 100, 130, 20))), ["בב"])
        self.assertEqual(self.alone(line_of(("בב", 100, 130, 95))), [])


class CropTest(unittest.TestCase):
    def test_the_ink_decides_where_the_figure_ends(self) -> None:
        image, [box] = drawn(("58", 400))
        whole = lone.cut(image, box)
        half = lone.cut(image, [(box[0] + box[2]) / 2 + 2, box[1], box[2], box[3]])  # the box the reader gave holds "8" alone
        self.assertEqual(whole.size, half.size)
        self.assertGreater(whole.getpixel((2, 2)), 225)  # paper around it, not black or white

    def test_something_close_by_is_no_lone_figure(self) -> None:
        image, [box, _] = drawn(("58", 400), ("mmmm", 450))
        self.assertIsNone(lone.cut(image, box))

    def test_an_empty_box_gives_nothing(self) -> None:
        self.assertIsNone(lone.cut(Image.new("L", (300, 300), 240), [100, 100, 130, 130]))


class LookAgainTest(unittest.TestCase):
    def read(self, first, confidence, *batches):
        image, [box] = drawn(("58", 100))
        line = line_of(("תפוזים", 700, 800, 95.0), (first, box[0], box[2], confidence))
        engine = Again(*batches)
        lone.reread_lines(engine, image, [line])
        return line, engine

    def test_two_readings_that_agree_replace_the_first(self) -> None:
        line, engine = self.read("98", 60.0, [("58", 96.0)], [("58", 91.0)])
        self.assertEqual((line.text, line.words[1].text, line.numbers_replaced), ("תפוזים 58", "58", 1))
        self.assertEqual(line.number_readings, [{"first": "98", "second": "58", "first_confidence": 60.0, "second_confidence": 91.0,
                                                 "model": "heb", "lone": True}])
        [[large], [small]] = engine.sizes
        self.assertGreater(large[1], small[1])  # two sizes

    def test_a_figure_read_the_same_stays(self) -> None:
        line, engine = self.read("58", 60.0, [("58", 96.0)], [("58", 96.0)])
        self.assertEqual((line.text, line.number_readings, len(engine.sizes)), ("תפוזים 58", [], 2))

    def test_a_figure_read_surely_is_not_looked_at(self) -> None:
        self.assertEqual(self.read("58", 96.0, [("53", 96.0)])[1].sizes, [])

    def test_readings_that_do_not_agree_change_nothing(self) -> None:
        for sure, said in ((90.0, []), (60.0, [False])):  # the doubtful one is said so
            line, _ = self.read("98", sure, [("58", 96.0)], [("53", 91.0)])
            self.assertEqual((line.text, line.numbers_replaced), ("תפוזים 98", 0))
            self.assertEqual([r["used"] for r in line.number_readings], said)

    def test_only_a_figure_is_taken(self) -> None:
        line, _ = self.read("58", 60.0, [("סמ", 96.0)], [("סמ", 96.0)])
        self.assertEqual(line.text, "תפוזים 58")

    def test_unsure_readings_are_not_taken(self) -> None:
        line, _ = self.read("98", 90.0, [("58", 70.0)], [("58", 70.0)])
        self.assertEqual(line.text, "תפוזים 98")

    def test_a_word_without_a_digit_becomes_a_number_only_when_very_sure(self) -> None:
        for sure, text in ((96.0, "33"), (85.0, "בב")):
            line, _ = self.read("בב", 20.0, [("33", sure)], [("33", sure)])
            self.assertEqual(line.words[1].text, text)

    def settled(self, first, word, small, line, other) -> str:
        """A number read as ``first`` at 70, then as a word, a smaller word, a smaller line and by another reader."""
        image, [box] = drawn(("58", 100))
        row = line_of(("תפוזים", 700, 800, 95.0), (first, box[0], box[2], 70.0))
        reader = None if other is None else Again([other])
        lone.reread_lines(Again([word], [small], [line]), image, [row], lambda: reader)
        return row.words[1].text

    def test_a_number_with_a_mark_needs_another_reader(self) -> None:
        for first, text, other, kept in (("1,900", "1,400", "1,400", "1,400"), ("1,900", "1,400", "1,900", "1,900"), ("72", "7.2", "7.2", "7.2"),
                                         ("1,900", "1,400", None, "1,900"), ("6.570", "6570", "6570", "6.570"), ("21,395.4", "1,395.4", "1,395.4", "21,395.4")):
            with self.subTest(first=first, text=text, other=other):
                self.assertEqual(self.settled(first, (text, 96.0), (text, 96.0), (text, 96.0), other and (other, 90.0)), kept)

    def test_a_lost_point_is_found_by_one_size_and_another_reader(self) -> None:
        self.assertEqual(self.settled("364", ("364", 85.0), ("36.4", 96.0), ("36.4", 96.0), ("36.4", 92.0)), "36.4")
        self.assertEqual(self.settled("364", ("364", 93.0), ("36.4", 96.0), ("36.4", 96.0), ("36.4", 92.0)), "36.4")
        self.assertEqual(self.settled("364", ("364", 89.0), ("36.4", 85.0), ("364", 50.0), ("36.4", 92.0)), "364")  # surer without it
        self.assertEqual(self.settled("364", ("364", 85.0), ("36.4", 96.0), ("36.4", 96.0), None), "364")

    def test_a_digit_is_changed_by_one_size_only_when_the_other_does_not_repeat_it(self) -> None:
        self.assertEqual(self.settled("250", ("253", 92.0), ("258", 82.0), ("253", 90.0), ("253", 96.0)), "253")
        self.assertEqual(self.settled("250", ("250", 75.0), ("253", 92.0), ("253", 90.0), ("253", 96.0)), "250")
        self.assertEqual(self.settled("250", ("253", 92.0), ("258", 82.0), ("253", 90.0), None), "250")

    def test_a_reader_that_fails_changes_nothing(self) -> None:
        line, _ = self.read("98", 60.0, OcrUnavailable("made up"))
        self.assertEqual((line.text, line.number_readings), ("תפוזים 98", []))

    def test_a_cell_keeps_both_readings(self) -> None:
        image, [box] = drawn(("58", 100))
        cell = Cell("98")
        flags = lone.reread_cells(Again([("58", 96.0)], [("58", 91.0)]), [(cell, image, OcrResult([line_of(("98", box[0], box[2], 60.0))]))])
        self.assertEqual((cell.text, cell.flags, flags), ("58", ["number_read_again"], ["numbers_from_second_reading"]))
        self.assertEqual([r["text"] for r in cell.readings], ["98", "58"])

    def test_a_cell_keeps_the_unit_beside_its_number(self) -> None:
        image, [box] = drawn(("58", 200))
        cell = Cell('98 ק"מ')
        row = line_of(("98", box[0], box[2], 60.0), ('ק"מ', 120, 180, 95.0))
        lone.reread_cells(Again([("58", 96.0)], [("58", 91.0)]), [(cell, image, OcrResult([row]))])
        self.assertEqual((cell.text, [r["text"] for r in cell.readings]), ('58 ק"מ', ['98 ק"מ', '58 ק"מ']))

    def whole(self, first, confidence, others, own) -> tuple:
        """A cell read as ``first``, shown whole to another reader in two sizes; then the page's reader on its number."""
        image, [box] = drawn(("058", 100))
        cell, row = Cell(first), line_of((first, box[0], box[2], confidence))
        flags = lone.reread_cells(Again(*[[o] for o in own]), [(cell, image, OcrResult([row]))], lambda: Again(*[[o] for o in others]))
        return cell.text, flags, [r["text"] for r in cell.readings or []]

    def test_a_lone_zero_in_a_cell_can_be_a_six_or_a_nine(self) -> None:
        unsure, sure, changed = [("0", 64.0)], [("0", 95.0)], ["numbers_from_second_reading"]
        self.assertEqual(self.whole("0", 96.0, [("9", 96.0)], unsure), ("9", changed, ["0", "9"]))
        self.assertEqual(self.whole("0", 96.0, [("e", 70.0), ("6", 95.0)], unsure), ("6", changed, ["0", "6"]))
        for others, own in (([("9", 96.0)], sure), ([("0", 96.0)], unsure), ([("9", 80.0)], unsure), ([("4", 96.0)], unsure)):
            self.assertEqual(self.whole("0", 96.0, others, own), ("0", [], []))

    def test_a_long_number_in_a_cell_needs_both_readers(self) -> None:
        for first, text in (("386040937", "386040927"), ("12.7.1973", "12.7.1972"), ("726-43413", "726-43412")):
            self.assertEqual(self.whole(first, 80.0, [(text, 92.0)], [(text, 75.0)])[0], text)
            self.assertEqual(self.whole(first, 80.0, [(text, 92.0)], [(first, 75.0)])[0], first)
            self.assertEqual(self.whole(first, 80.0, [(text, 70.0)], [(text, 75.0)])[0], first)
            self.assertEqual(self.whole(first, 96.0, [(text, 92.0)], [(text, 75.0)])[0], first)  # read surely: not looked at

    def test_the_pieces_of_a_number_in_a_cell_become_one(self) -> None:
        image, [box] = drawn(("726-43412", 100))
        cell, row = Cell("726-434 12"), line_of(("726-434", box[0], box[2] - 60, 60.0), ("12", box[2] - 50, box[2], 60.0))
        lone.reread_cells(Again([("726-43412", 90.0)]), [(cell, image, OcrResult([row]))], lambda: Again([("726-43412", 92.0)]))
        self.assertEqual(cell.text, "726-43412")

    def test_a_cell_with_more_than_the_figure_is_left_alone(self) -> None:
        cell = Cell("98 יח'")
        self.assertEqual(lone.reread_cells(Again(), [(cell, drawn(("58", 100))[0], OcrResult([line_of(("98", 10, 40, 60.0), ("יח'", 50, 80, 60.0))]))]), [])


class ExtractTest(unittest.TestCase):
    def read(self, **options):
        image, [box, *_] = drawn(("58", 300), ("mmmmmm", 900), size=(1240, 1754))
        page = OcrResult([line_of(("תפוזים", 900, 1000, 95.0), ("98", box[0], box[2], 60.0))])
        engine, body = Again([("58", 96.0)], [("58", 91.0)], page=page), BytesIO()
        image.save(body, "PNG", dpi=(150, 150))
        with mock.patch.object(reader, "engine_for", return_value=engine), mock.patch.object(reader, "number_engine_for", return_value=None):
            return heocr.extract(body.getvalue(), ocr_try_turns=False, ocr_photo_pieces=False, ocr_recover_lines=False, **options), engine

    def test_it_is_on_by_default_and_off_with_the_number_checks(self) -> None:
        doc, _ = self.read()
        self.assertIn("58", doc.text)
        block = next(b for b in doc.blocks if "58" in b.text)
        self.assertIn("numbers_from_second_reading", block.flags)
        self.assertEqual(block.checks["number_readings"][0]["first"], "98")
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        self.assertNotIn("numbers_read_with_main_model", doc.flags)
        doc, engine = self.read(check_numbers=False)
        self.assertIn("98", doc.text)
        self.assertEqual(engine.sizes, [])


@unittest.skipUnless(tesseract_with_heb(), "needs Tesseract with heb installed")
class RealTesseractTest(unittest.TestCase):
    def test_a_wrong_figure_is_put_right(self) -> None:
        from heocr.ocr.tesseract import Tesseract

        image, [box] = drawn(("7", 100))
        line = line_of(("1", box[0], box[2], 60.0))
        lone.reread_lines(Tesseract.find(), image, [line])
        self.assertEqual(line.text, "7")


if __name__ == "__main__":
    unittest.main()
