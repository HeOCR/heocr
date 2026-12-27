"""Short pieces of text that no line covers (heocr.pdf.ocrspots). The pages are drawn here and say nothing real."""

from dataclasses import replace
import hashlib
from pathlib import Path
import unittest
from unittest import mock

from PIL import Image, ImageDraw, ImageFont

from heocr.ocr.tesseract import OcrLine, OcrResult, OcrUnavailable, OcrWord, Tesseract
from heocr.pdf import ocrspots
from heocr.pdf.ocrspots import Spot, find, into_rows, place, recover, sure_text
from tests.test_external_producer import TESSDATA_BEST_HEB
from tests.test_ocr_determinism import tesseract_with_heb

# For tests elsewhere that count the readings of a made-up page with text left out of it.
without_spots = mock.patch.object(ocrspots, "recover", lambda engine, numbers, gray, result, *args, **kwargs: ocrspots.Recovered(result))

WIDTH, HEIGHT = 1000, 1400


def mark(draw, x, y, w=16, h=26):
    """Something like a digit: open strokes, w by h."""
    draw.rectangle((x, y, x + w - 1, y + h - 1), outline=0, width=4)


def line(text, x0, y0, x1, y1=None, paragraph=("1", "1")):
    y1 = y0 + 26 if y1 is None else y1
    return OcrLine(text, [x0, y0, x1, y1], [95.0], paragraph, [OcrWord(text, [x0, y0, x1, y1], 95.0)])


def page(figures=(0, 1, 2, 3, 4, 5), read=(0, 1, 3, 4, 5)):
    """A list of things at the right and a column of figures at the left, of which Tesseract read ``read``."""
    image = Image.new("L", (WIDTH, HEIGHT), 250)
    draw = ImageDraw.Draw(image)
    things, column = [], []
    for row in range(6):
        y = 200 + 70 * row
        for x in range(700, 900, 24):
            mark(draw, x, y)
        things.append(line("דברים", 700, y, 892))
        if row in figures:
            mark(draw, 200, y)
            mark(draw, 222, y)
            if row in read:
                column.append(line(str(10 + row), 200, y, 238, paragraph=("2", "1")))
    return image, draw, OcrResult([*things, *column])


class Reader:
    """Answers every cut-out with the next of ``said``, over and over; ``numbers`` with one answer."""

    psm = 3

    def __init__(self, *said):
        self.said = said
        self.batches = []

    def recognize_batch(self, images, dpi, *, psm):
        self.batches.append((len(images), psm))
        out = []
        for i, image in enumerate(images):
            text, sure = self.said[i % len(self.said)]
            out.append(OcrResult([OcrLine(text, [0, 0, *image.size], [sure], ("1", "1"), [OcrWord(text, [0, 0, *image.size], sure)])] if text else []))
        return out


class FindTest(unittest.TestCase):
    def test_a_figure_without_a_line_is_a_spot(self) -> None:
        image, _, result = page()
        spot, = find(image, result).spots
        for found, drawn in zip(spot.bbox, (200, 340, 238, 366)):
            self.assertAlmostEqual(found, drawn, delta=3)
        self.assertEqual(spot.marks, 2)

    def test_the_height_of_the_words_can_be_given(self) -> None:
        image, _, result = page()
        spot, = find(image, result).spots
        given, = find(image, result, typical=spot.height + 3).spots
        self.assertEqual(given.height, spot.height + 3)
        with mock.patch("heocr.pdf.ocrspots.find", wraps=find) as looked:
            recover(Reader(("12", 96)), lambda: None, image, result, typical=spot.height + 3)
        self.assertEqual(looked.call_args.args[3], spot.height + 3)

    def test_a_page_read_whole_has_none(self) -> None:
        image, _, result = page(read=range(6))
        self.assertEqual(find(image, result).spots, [])

    def test_what_is_read_in_another_way_is_left_out(self) -> None:
        image, _, result = page()
        self.assertEqual(find(image, result, [(150, 300, 300, 400)]).spots, [])

    def test_other_marks_are_no_spots(self) -> None:
        for name, drawing in (
            ("specks", lambda d: [d.rectangle((300 + 40 * k, 800, 302 + 40 * k, 802), fill=0) for k in range(8)]),
            ("a rule", lambda d: d.line((100, 900, 800, 900), fill=0, width=3)),
            ("a block", lambda d: d.rectangle((300, 800, 326, 826), fill=0)),
            ("a large picture", lambda d: d.ellipse((300, 800, 500, 1000), outline=0, width=6)),
            ("a framed mark", lambda d: (d.rectangle((308, 803, 347, 852), outline=0, width=8), mark(d, 320, 815))),
            ("a mark on the rim", lambda d: mark(d, 2, 800)),
            ("a piece of a word that was read", lambda d: mark(d, 895, 200, 10)),
            ("leader dots", lambda d: [d.ellipse((300 + 12 * k, 220, 304 + 12 * k, 224), fill=0) for k in range(30)]),
        ):
            with self.subTest(name):
                image, draw, result = page(read=range(6))
                drawing(draw)
                self.assertEqual(find(image, result).spots, [])

    def test_grey_print_is_judged_by_its_own_ink(self) -> None:
        image, _, result = page()
        self.assertEqual(len(find(image.point(lambda v: 225 if v > 128 else 180), result).spots), 1)


class SureTextTest(unittest.TestCase):
    def say(self, main, numbers=(), solid=.4):
        return sure_text(Spot([0, 0, 20, 30], 100, 1, 26, solid), main, numbers)

    def test_a_figure_needs_the_number_model(self) -> None:
        self.assertIsNone(self.say([("7", 96), ("7", 96), ("7", 96)]))
        self.assertEqual(self.say([("7", 96), ("7", 96), ("7", 96)], [("7", 95), ("7", 95)]), "7")

    def test_two_sure_readings_of_the_page_s_model_do_not_outvote_it(self) -> None:
        self.assertIsNone(self.say([("0", 96), ("0", 96), ("0", 96)], [("6", 97), ("6", 97)]))
        self.assertEqual(self.say([("0", 96), ("0", 96), ("6", 90)], [("6", 97), ("6", 97)]), "6")

    def test_marks_around_a_figure_go(self) -> None:
        self.assertEqual(self.say([("14", 96), ("14", 96), ("14", 96)], [("14.", 95), ("14", 95)]), "14")
        self.assertEqual(self.say([("- 14 -", 96), ("- 14 -", 96), ("14", 96)], [("-14-", 95), ("- 14 -", 95)]), "14")
        self.assertEqual(self.say([("14 ₪", 96), ("14 ₪", 96), ("14", 96)], [("14", 95), ("14", 95)]), "14 ₪")
        self.assertEqual(self.say([("1,250.50", 96), ("1,250.50", 96), ("", -1)], [("1,250.50", 95), ("1,250.50", 95)]), "1,250.50")

    def test_a_minus_stays_or_the_figure_is_not_taken(self) -> None:
        self.assertEqual(self.say([("-5", 96), ("-5", 96), ("-5", 96)], [("-5", 95), ("-5", 95)]), "-5")
        self.assertIsNone(self.say([("-5", 96), ("-5", 96), ("-5", 96)], [("5", 95), ("5", 95)]))

    def test_letters_beside_a_figure_are_not_dropped(self) -> None:
        self.assertEqual(self.say([("A4", 96), ("A4", 96), ("A4", 96)], [("A4", 95), ("A4", 95)]), "A4")

    def test_a_figure_beside_a_word_needs_the_number_model_too(self) -> None:
        said = [("סך 6", 95), ("סך 6", 95), ("סך 6", 85)]
        self.assertIsNone(self.say(said, [("670", 73), ("670", 63)]))
        self.assertIsNone(self.say(said))
        self.assertEqual(self.say(said, [("70 6", 73), ("6 qo", 63)]), "סך 6")

    def test_an_upright_stroke_is_not_a_one(self) -> None:
        said = [("1", 96), ("1", 96), ("1", 96)], [("1", 95), ("1", 95)]
        self.assertEqual(self.say(*said), "1")
        self.assertIsNone(self.say(*said, solid=.9))

    def test_a_word_needs_two_sure_readings_that_agree(self) -> None:
        self.assertEqual(self.say([("כן", 95), ("כן", 95), ("", -1)]), "כן")
        self.assertIsNone(self.say([("כן", 95), ("בן", 95), ("כן", 95)]))
        self.assertIsNone(self.say([("כן", 95), ("כן", 60), ("כן", 95)]))

    def test_signs_and_stroke_shapes_are_not_taken(self) -> None:
        for text in ("₪", "ס", "ו", "'", ""):
            self.assertIsNone(self.say([(text, 97)] * 3), text)


class PlaceTest(unittest.TestCase):
    def order(self, lines, new):
        lines = list(lines)
        place(lines, new, 26)
        return [item.text for item in lines]

    def test_between_its_neighbours_of_a_column_read_by_itself(self) -> None:
        _, _, result = page()
        self.assertEqual(self.order(result.lines, line("12", 200, 340, 238))[6:], ["10", "11", "12", "13", "14", "15"])

    def test_at_the_head_of_a_column(self) -> None:
        _, _, result = page(read=(1, 2, 3, 4, 5))
        self.assertEqual(self.order(result.lines, line("10", 200, 200, 238))[6:8], ["10", "11"])

    def test_beside_its_row_when_the_page_was_read_row_by_row(self) -> None:
        rows = []
        for k in range(3):
            rows += [line(f"דבר{k}", 700, 200 + 70 * k, 892, paragraph=("1", str(k)))]
            rows += [line(str(k), 200, 200 + 70 * k, 238, paragraph=("1", str(k)))] if k != 1 else []
        self.assertEqual(self.order(rows, line("1", 200, 270, 238)), ["דבר0", "0", "דבר1", "1", "דבר2", "2"])

    def test_a_paragraph_s_number_goes_before_the_paragraph(self) -> None:
        lines = [line("סעיף", 100, 200, 700), line("פסקה", 100, 300, 700, 360)]  # the second at a slight angle
        self.assertEqual(self.order(lines, line("2.", 740, 310, 770)), ["סעיף", "2.", "פסקה"])

    def test_in_the_gap_of_a_line_not_at_the_end_of_the_column_before_it(self) -> None:
        right = line("טורימין", 600, 200, 900)
        left = OcrLine("מילה סוף", [100, 200, 500, 226], [95, 95], ("2", "1"),
                       [OcrWord("מילה", [420, 200, 500, 226], 95), OcrWord("סוף", [100, 200, 180, 226], 95)])
        rows, lines, new = [], [right, left], line("כאן", 300, 200, 350)
        rows.append((new, place(lines, new, 26)))
        self.assertEqual([item.text for item in into_rows(lines, rows)], ["טורימין", "מילה כאן סוף"])

    def test_alone_by_its_height(self) -> None:
        lines = [line("ראש", 700, 100, 800), line("שוליים", 700, 1200, 800), line("סוף", 700, 900, 800)]
        self.assertEqual(self.order(lines, line("3", 480, 500, 500)), ["ראש", "שוליים", "3", "סוף"])


class IntoRowsTest(unittest.TestCase):
    def join(self, lines, new, **options):
        lines, rows = list(lines), []
        for item in new:
            row = place(lines, item, 26)
            rows += [(item, row)] if row is not None else []
        return [item.text for item in into_rows(lines, rows, **options)]

    def test_a_value_joins_its_label(self) -> None:
        self.assertEqual(self.join([line("כמות:", 700, 200, 800), line("שם:", 700, 300, 800)], [line("8", 600, 200, 620)]), ["כמות: 8", "שם:"])

    def test_several_in_one_row_keep_their_order(self) -> None:
        label = line("כמות:", 700, 200, 800)
        for new in ([line("8", 600, 200, 620), line("31", 400, 200, 440)], [line("31", 400, 200, 440), line("8", 600, 200, 620)]):
            self.assertEqual(self.join([label], new), ["כמות: 8 31"])

    def test_between_the_words_of_a_line(self) -> None:
        words = [OcrWord("שולחן", [700, 200, 800, 226], 95), OcrWord("640", [300, 200, 360, 226], 95)]
        row = OcrLine("שולחן 640", [300, 200, 800, 226], [95, 95], ("1", "1"), words)
        self.assertEqual(self.join([row], [line("8", 500, 200, 520)]), ["שולחן 8 640"])

    def test_a_table_s_lines_stay_apart(self) -> None:
        label = line("כמות:", 700, 200, 800)
        self.assertEqual(self.join([label], [line("8", 600, 200, 620)], apart={id(label)}), ["כמות:", "8"])


class RecoverTest(unittest.TestCase):
    def test_a_box_that_holds_more_than_its_word_covers_nothing(self) -> None:
        """A label and a figure in a frame, all of it read as one doubtful letter."""
        image, draw, result = page(read=range(6))
        draw.rectangle((300, 890, 460, 936), outline=0, width=3)
        for x in (400, 420, 440):
            mark(draw, x, 900)
        junk = OcrLine("ל", [300, 890, 460, 936], [40.0], ("3", "1"), [OcrWord("ל", [300, 890, 460, 936], 40.0)])
        got = recover(Reader(("12", 96)), lambda: Reader(("12", 95)), image, OcrResult([*result.lines, junk]))
        self.assertEqual(got.added, ["12"])
        self.assertNotIn("ל", [item.text for item in got.result.lines])
        kept = recover(Reader(("12", 96)), lambda: Reader(("12", 95)), image, OcrResult([*result.lines, junk]), whole={id(junk)})
        self.assertIn("ל", [item.text for item in kept.result.lines])  # a line that a table holds stays as it is
        for change in ({"confidence": 95.0}, {"text": "לילך"}):  # a sure word, or one as long as what is in the box, stays
            word = replace(junk.words[0], **change)
            lines = [*result.lines, replace(junk, text=word.text, words=[word])]
            self.assertEqual(recover(Reader(("12", 96)), lambda: Reader(("12", 95)), image, OcrResult(lines)).added, [])

    def test_a_figure_that_touches_a_rule(self) -> None:
        image, draw, result = page()
        draw.line((100, 367, 400, 367), fill=0, width=3)
        draw.line((240, 150, 240, 600), fill=0, width=3)
        got = recover(Reader(("12", 96)), lambda: Reader(("12", 95)), image, result)
        self.assertEqual(got.added, ["12"])

    def test_the_figure_is_read_and_put_in_its_column(self) -> None:
        image, _, result = page()
        reader, numbers = Reader(("12", 96)), Reader(("12", 95))
        got = recover(reader, lambda: numbers, image, result)
        self.assertEqual((len(got.added), got.unread), (1, []))
        self.assertEqual([item.text for item in got.result.lines[6:]], ["10", "11", "12", "13", "14", "15"])
        self.assertEqual(got.result.lines[8].paragraph, ("2", "1"))
        self.assertEqual(len(result.lines), 11)  # the reading given is left as it was
        self.assertEqual(reader.batches, [(2, 7), (1, 8)])  # all spots together
        self.assertEqual(numbers.batches, [(2, 7)])

    def test_a_page_with_nothing_left_out_is_returned_as_it_is(self) -> None:
        image, _, result = page(read=range(6))
        reader = Reader(("12", 96))
        got = recover(reader, lambda: reader, image, result)
        self.assertIs(got.result, result)
        self.assertEqual((got.added, got.unread), ([], []))
        self.assertEqual(reader.batches, [])

    def test_text_that_is_not_read_surely_is_reported(self) -> None:
        image, _, result = page()
        got = recover(Reader(("12", 96)), lambda: Reader(("17", 95)), image, result)
        self.assertIs(got.result, result)
        self.assertEqual((len(got.added), len(got.unread)), (0, 1))

    def test_without_a_number_model_figures_are_reported(self) -> None:
        image, _, result = page()
        self.assertEqual(recover(Reader(("12", 96)), lambda: None, image, result).unread, [find(image, result).spots[0].bbox])

    def test_a_figure_s_place_in_a_column_is_reported_whatever_it_reads_as(self) -> None:
        image, _, result = page()
        self.assertEqual(recover(Reader(("", -1)), lambda: None, image, result).unread, [find(image, result).spots[0].bbox])

    def test_marks_that_do_not_look_like_text_are_not_reported(self) -> None:
        image, draw, result = page(read=range(6))
        mark(draw, 400, 900)
        self.assertEqual(recover(Reader(("", -1)), lambda: None, image, result).unread, [])

    def test_a_failing_tesseract_changes_nothing(self) -> None:
        class Broken:
            def recognize_batch(self, *args, **kwargs):
                raise OcrUnavailable("made up")

            recognize = recognize_batch

        image, _, result = page()
        got = recover(Broken(), lambda: None, image, result)
        self.assertIs(got.result, result)

    def test_a_piece_of_a_number_is_not_taken(self) -> None:
        image, draw, result = page()
        mark(draw, 265, 340)  # close by, and not settled
        got = recover(Reader(("12", 96), ("12", 96), ("3", 50), ("8", 50)), lambda: Reader(("12", 95), ("12", 95), ("", -1), ("", -1)), image, result)
        self.assertIs(got.result, result)
        self.assertEqual((len(got.added), len(got.unread)), (0, 2))

    def test_the_time_limit_is_kept(self) -> None:
        image, _, result = page()
        reader = Reader(("12", 96))
        self.assertIs(recover(reader, lambda: reader, image, result, stop=lambda: True).result, result)
        self.assertEqual(reader.batches, [])


@unittest.skipUnless(tesseract_with_heb(), "needs Tesseract with heb installed")
class RealTesseractTest(unittest.TestCase):
    def test_figures_the_layout_dropped_come_back(self) -> None:
        figures = ("24", "8", "53", "62", "14", "9", "37", "45")
        image = Image.new("L", (1240, 1754), 250)
        draw = ImageDraw.Draw(image)
        try:
            font = ImageFont.load_default(40)
        except (TypeError, OSError):
            self.skipTest("needs Pillow with FreeType")
        lines = []
        for row, figure in enumerate(figures):
            for x, text in ((900, "ITEM"), (200, figure)):
                draw.text((x, 300 + 90 * row), text, font=font, fill=20)
                box = draw.textbbox((x, 300 + 90 * row), text, font=font)
                if text == "ITEM" or row % 2:  # every second figure was dropped
                    lines.append(OcrLine(text, list(box), [95.0], ("1" if text == "ITEM" else "2", "1"), [OcrWord(text, list(box), 95.0)]))
        lines.sort(key=lambda item: item.paragraph)
        numbers = None
        try:
            numbers = Tesseract.find(lang="eng", psm=7)
        except OcrUnavailable:
            pass
        engine = Tesseract.find()
        got = recover(engine, lambda: numbers, image, OcrResult(lines))
        self.assertEqual(len(got.added) + len(got.unread), 4)  # read or reported, none gone in silence
        read = [item.text for item in got.result.lines[8:]]
        self.assertEqual(read, [figure for k, figure in enumerate(figures) if k % 2 or figure in read])
        heb = Path(engine.tessdata) / "heb.traineddata"
        # How many depends on the installed models: with tessdata_best's heb none is read surely, and all four are reported.
        if numbers is not None and hashlib.sha256(heb.read_bytes()).hexdigest() != TESSDATA_BEST_HEB:
            self.assertGreaterEqual(len(got.added), 1)


if __name__ == "__main__":
    unittest.main()
