"""A handwriting reading is kept only where the image can hold handwriting, and never for a printed form. All pictures are
drawn here and the readers are stand-ins."""
import random
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from heocr.contract import Block, Unread
from heocr.ocr import handwriting_lines, line_router, writing_ink
from tests.test_handwriting_lines import LineReading, StandIn, document, printed, second_agrees


def paper(width=900, height=90):
    image = Image.new("L", (width, height), 245)
    return image, ImageDraw.Draw(image)


def empty_boxes():
    image, draw = paper()
    for i in range(9):
        draw.rectangle((40 + 70 * i, 10, 110 + 70 * i, 80), outline=30, width=3)
    return image


def empty_table():
    image, draw = paper(height=150)
    for y in range(10, 150, 40):
        draw.line((0, y, 900, y), fill=30, width=2)
    for x in range(10, 900, 150):
        draw.line((x, 0, x, 150), fill=30, width=2)
    return image


def ruled_lines():
    image, draw = paper(height=120)
    for y in (40, 80):
        draw.line((0, y, 900, y), fill=90, width=2)
    return image


def dotted_line():
    image, draw = paper()
    for x in range(20, 880, 10):
        draw.ellipse((x, 60, x + 3, 63), fill=30)
    return image


def specks():
    image, draw = paper()
    dice = random.Random(1)
    for _ in range(60):
        x, y, r = dice.randrange(890), dice.randrange(80), dice.randint(1, 4)
        draw.ellipse((x, y, x + r, y + r), fill=30)
    return image


def bar_code():
    image, draw = paper()
    for x in range(40, 860, 12):
        draw.rectangle((x, 8, x + x % 5 + 2, 82), fill=20)
    return image


def pen_strokes():
    """Twelve open, bent strokes side by side, about as large as letters."""
    image, draw = paper()
    for i in range(12):
        x = 60 + 65 * i
        draw.line([(x, 25), (x + 28, 22), (x + 34, 45), (x + 20 + i % 3 * 6, 66)], fill=30, width=5, joint="curve")
    return image


def filled_ledger():
    """Three rows of strokes between dark rules that hold more ink than the rows."""
    image = Image.new("L", (900, 340), 255)
    draw = ImageDraw.Draw(image)
    for i in range(3):
        image.paste(pen_strokes().convert("L"), (0, 8 + 110 * i))
    for y in range(4, 340, 110):
        draw.line((0, y, 900, y), fill=20, width=5)
    return image


NOT_WRITING = (empty_boxes, empty_table, ruled_lines, dotted_line, specks, bar_code)


class LetterPlacesTest(TestCase):
    def test_boxes_rules_dots_specks_and_bars_leave_no_room_for_letters(self):
        for draw in NOT_WRITING:
            with self.subTest(picture=draw.__name__):
                self.assertLess(writing_ink.letter_places(draw()), writing_ink.MIN_LETTERS)
        self.assertEqual(writing_ink.letter_places(paper()[0]), 0)

    def test_pen_strokes_count_also_on_a_rule_and_joined(self):
        image = pen_strokes()
        self.assertGreaterEqual(writing_ink.letter_places(image), 10)
        ImageDraw.Draw(image).line((0, 72, 900, 72), fill=60, width=2)
        self.assertGreaterEqual(writing_ink.letter_places(image), 10)
        joined, draw = paper()
        draw.line([(60 + 20 * i, 25 if i % 2 else 65) for i in range(35)], fill=30, width=5)
        self.assertGreaterEqual(writing_ink.letter_places(joined), 10)

    def test_faint_and_thin_strokes_count(self):
        faint = pen_strokes().convert("L").point(lambda level: 245 - (245 - level) // 4)
        thin, draw = paper()
        for i in range(12):
            x = 60 + 65 * i
            draw.line([(x, 25), (x + 28, 22), (x + 34, 45), (x + 20 + i % 3 * 6, 66)], fill=185, width=1)
        for image in (faint, thin):
            self.assertGreaterEqual(writing_ink.letter_places(image), 10)
        for draw_empty in NOT_WRITING:  # the same kinds of empty pictures stay empty when they are faint
            with self.subTest(picture=draw_empty.__name__):
                pale = draw_empty().convert("L").point(lambda level: 245 - (245 - level) // 4)
                self.assertLess(writing_ink.letter_places(pale), writing_ink.MIN_LETTERS)

    def test_one_letter_place_is_enough_only_when_the_router_is_sure(self):
        word, draw = paper(120, 90)
        draw.line([(30, 25), (58, 22), (64, 45), (50, 66)], fill=30, width=5, joint="curve")
        self.assertEqual(writing_ink.letter_places(word), 1)
        for found, can in (((0.89, 0.0), False), ((0.9, 0.0), True), (None, False)):
            with self.subTest(found=found), patch.object(line_router, "scores", return_value=found):
                self.assertEqual(writing_ink.can_be_handwriting(word), can)

    def test_a_word_cut_close_gets_a_second_look_with_a_margin(self):
        for wider, can in (((0.8, 0.0), True), ((0.2, 0.0), False)):
            with self.subTest(wider=wider), patch.object(line_router, "scores", side_effect=[(0.3, 0.0), wider]):
                self.assertEqual(writing_ink.can_be_handwriting(pen_strokes()), can)

    def test_writing_on_a_grey_field_beside_white_paper_counts(self):
        for height in (150, 260):
            with self.subTest(height=height):
                image = Image.new("L", (1100, height), 255)
                image.paste(pen_strokes().convert("L").point(lambda level: min(level, 150)), (100, 30))
                self.assertGreaterEqual(writing_ink.letter_places(image), 10)

    def test_the_rows_of_a_ledger_are_found_not_its_rules(self):
        ledger = filled_ledger()
        rules = [(110 * i, 110 * i + 9) for i in range(4)]
        rows = handwriting_lines._between_rules(ledger, rules)
        self.assertEqual(len(rows), 3)
        for i, (top, bottom) in enumerate(rows):
            self.assertLess(top, 110 * i + 40)
            self.assertGreater(bottom, 110 * i + 80)
            self.assertGreaterEqual(writing_ink.letter_places(ledger.crop((0, top, ledger.width, bottom))), 10)
        self.assertIsNone(writing_ink.without_rules(pen_strokes()))

    def test_a_line_that_was_found_is_never_cut_in_two(self):
        # a rule through the foot of one line; one line whose own band is known; rows whose bands were cut too close
        line = pen_strokes().convert("L")
        ImageDraw.Draw(line).line((0, 58, 900, 58), fill=20, width=5)
        through = [(0, 4), (54, 63), (86, 90)]
        self.assertEqual(handwriting_lines._between_rules(line, through), through)
        with patch("heocr.ocr.line_crop.line_bands", return_value=[(0, 45), (45, 90)]):
            self.assertEqual(handwriting_lines._between_rules(line, [(15, 75), (86, 90)]), [(15, 75), (86, 90)])
        close = [(45, 65), (155, 175), (265, 285)]
        for found, row in zip(close, handwriting_lines._between_rules(filled_ledger(), close)):
            self.assertLess(row[0], found[0])
            self.assertGreater(row[1], found[1])

    def test_the_brightest_pixels_are_those_of_pillows_filter(self):
        noise = Image.effect_noise((90, 37), 60)
        for size in (5, 13, 41):
            with self.subTest(size=size):
                self.assertEqual(writing_ink._brightest(np.asarray(noise), size).tolist(),
                                 np.asarray(noise.filter(ImageFilter.MaxFilter(size))).tolist())

    def test_the_router_can_doubt_and_its_absence_leaves_the_ink(self):
        for found, can in (((0.49, 0.0), False), ((0.5, 0.0), True), (None, True)):
            with self.subTest(found=found), patch.object(line_router, "scores", return_value=found):
                self.assertEqual(writing_ink.can_be_handwriting(pen_strokes()), can)
                self.assertFalse(writing_ink.can_be_handwriting(empty_boxes()))


class RowsTest(TestCase):
    def test_a_doubted_row_is_judged_with_the_others(self):
        for scores, can in (((1.0, 0.01, 0.9), [True] * 3), ((1.0, 0.01), [True, False]), ((0.9, 0.1, 0.1), [True, False, False])):
            rows = [pen_strokes() for _ in scores]
            said = {id(row): (score, 0.0) for row, score in zip(rows, scores)}
            with self.subTest(scores=scores), patch.object(line_router, "scores", side_effect=lambda row: said[id(row)]), \
                    patch.object(writing_ink, "_with_margin", side_effect=lambda row: row):
                self.assertEqual(writing_ink.rows_can_be_handwriting(rows), can)
        with patch.object(line_router, "scores", return_value=(1.0, 0.0)):
            self.assertEqual(writing_ink.rows_can_be_handwriting([pen_strokes(), ruled_lines(), pen_strokes()]), [True, False, True])

    def test_rows_found_well_keep_their_edges(self):
        image, found = filled_ledger(), [(20, 100), (130, 210), (240, 320)]
        near, wide = [(14, 104), (124, 214), (234, 324)], [(6, 114), (116, 224), (226, 334)]
        for rows, router, taken in ((near, (1.0, 0.0), found), (wide, (1.0, 0.0), wide), (near, (0.0, 1.0), near)):
            with self.subTest(rows=rows, router=router), patch("heocr.ocr.line_crop.line_bands", return_value=rows), \
                    patch.object(line_router, "scores", return_value=router):
                self.assertEqual(handwriting_lines._between_rules(image, found), taken)


def number_boxes(shape, count=6):
    """An invented row of number boxes with a stroke in each: sharing their sides, apart, or open at the top."""
    image, draw = paper()
    step = 44 if shape == "apart" else 36
    for i in range(count):
        left = 20 + step * i
        if shape == "comb":
            draw.line((left, 40, left, 64), fill=40, width=2)
            draw.line((left, 64, left + 36, 64), fill=40, width=2)
            draw.line((left + 36, 40, left + 36, 64), fill=40, width=2)
        else:
            draw.rectangle((left, 26, left + 36, 64), outline=40, width=2)
        draw.line((left + 16, 44, left + 20, 56), fill=40, width=3)
    return image


class NumberBoxesTest(TestCase):
    def test_a_row_of_boxes_is_painted_over_and_the_rest_stays(self):
        for shape in ("joined", "apart", "comb"):
            with self.subTest(shape=shape):
                image = number_boxes(shape)
                ImageDraw.Draw(image).line((600, 30, 640, 60), fill=40, width=5)
                left = np.asarray(writing_ink.without_boxes(image))
                self.assertGreater(left[:, :320].min(), 180)
                self.assertTrue((left[:, 590:651] == np.asarray(image)[:, 590:651]).all())

    def test_other_pictures_have_no_row_of_boxes(self):
        for image in (pen_strokes(), ruled_lines(), dotted_line(), number_boxes("joined", count=2)):
            self.assertIsNone(writing_ink.without_boxes(image))

    def test_boxes_beside_the_writing_do_not_decide_against_it(self):
        image, empty = pen_strokes(), paper()[0]
        for alone, sure, judged in ((image, 0.9, writing_ink.YES), (image, 0.89, writing_ink.NO), (empty, 0.95, writing_ink.NO),
                                    (None, 0.95, writing_ink.NO)):
            with (self.subTest(alone=alone, sure=sure), patch.object(writing_ink, "without_boxes", return_value=alone),
                  patch.object(line_router, "scores", side_effect=[(0.7, 0.0), (sure, 0.0)])):
                self.assertEqual(writing_ink.judge(image, 0.8), judged)

    def test_a_poor_reading_needs_a_router_that_is_quite_sure(self):
        image = pen_strokes()
        for likely, confidence, alone, judged in ((0.94, 0.74, None, writing_ink.NO), (0.95, 0.74, None, writing_ink.YES),
                                                  (0.94, 0.75, None, writing_ink.YES), (0.94, 0.74, image, writing_ink.YES)):
            with (self.subTest(likely=likely, confidence=confidence, alone=alone is not None),
                  patch.object(writing_ink, "without_boxes", return_value=alone),
                  patch.object(line_router, "scores", side_effect=[(likely, 0.0), (0.9, 0.0)])):
                self.assertEqual(writing_ink.judge(image, confidence), judged)


class GuardTest(TestCase):
    def setUp(self):
        second_agrees(self)

    def test_a_reading_the_reader_is_not_sure_of_is_marked(self):
        for confidence, marks in ((0.74, ["handwriting_line_unsure"]), (0.75, [])):
            with self.subTest(confidence=confidence):
                doc = document()
                printed(doc, "", line_crop=False)
                self.reconsider(doc, pen_strokes(), reader=StandIn("שלום רב לכם", confidence))
                self.assertEqual([block.text for block in doc.blocks], ["שלום רב לכם"])
                self.assertEqual([entry.reason for entry in doc.unread], marks)

    def reconsider(self, doc, image, reader=None, print_line=None, router=(1.0, 0.0)):
        with patch.object(handwriting_lines, "_reader", return_value=reader or StandIn("שלום רב לכם", 0.79)), \
                patch.object(handwriting_lines, "_print_line", return_value=print_line), \
                patch.object(line_router, "scores", return_value=router):
            handwriting_lines.reconsider(doc, 0, image, 1.0, 0, 0, 0)

    def test_made_up_letters_never_become_the_text(self):
        for draw in NOT_WRITING:
            with self.subTest(picture=draw.__name__):
                doc = document()
                page = printed(doc, "", line_crop=False)
                self.reconsider(doc, draw(), router=(0.9, 0.0))
                self.assertEqual(doc.blocks, [])
                self.assertEqual([entry.reason for entry in doc.unread], ["ocr_found_no_text"])
                self.assertIn("ocr_found_no_text", page.flags)

    def test_writing_is_still_read(self):
        doc = document()
        page = printed(doc, "", line_crop=False)
        self.reconsider(doc, pen_strokes())
        self.assertEqual([block.text for block in doc.blocks], ["שלום רב לכם"])
        self.assertEqual(doc.unread, [])
        self.assertNotIn("veto", page.signals["handwriting_lines"])

    def test_a_form_keeps_its_print_reading_and_its_warning(self):
        for signals, kind, text in (({"ocr_digit_boxes": {"read": 0, "unsure": 1, "check_digit": []}}, "text", ""),
                                    ({}, "table", "ספר")):
            with self.subTest(kind=kind):
                doc = document()
                page = printed(doc, "", line_crop=False)
                page.signals.update(signals)
                doc.blocks.append(Block(kind=kind, source="ocr", tool="tesseract", page=0, text=text))
                doc.unread[:] = [Unread(scope="part_line", reason="digit_boxes_unsure", page=0)]
                self.reconsider(doc, pen_strokes(), print_line=(LineReading("ספר טוב", 0.6), "stand-in"))
                self.assertEqual([(block.kind, block.text) for block in doc.blocks], [(kind, text)])
                self.assertEqual([entry.reason for entry in doc.unread], ["digit_boxes_unsure", "ocr_line_unread"])
                self.assertEqual(page.coverage["status"], "partial")
                self.assertEqual(page.signals["handwriting_lines"]["veto"], "form")

    def test_a_refused_reading_leaves_a_warning_where_something_may_be_unread(self):
        # writing beside number boxes; specks that print read, but not surely; specks that print could not read
        boxes = {"ocr_digit_boxes": {"read": 9, "unsure": 0, "check_digit": []}}
        for draw, router, text, signals, warned in (
                (pen_strokes, (1.0, 0.0), "שלו", boxes, ["ocr_line_unread"]), (specks, (0.9, 0.0), "שלו", {}, ["ocr_line_unread"]),
                (specks, (0.9, 0.0), "", {}, ["ocr_line_unread"])):
            with self.subTest(picture=draw.__name__, router=router, text=text):
                doc = document()
                page = printed(doc, text, line_crop=False)
                page.signals.update(signals)
                doc.unread.clear()
                self.reconsider(doc, draw(), router=router)
                self.assertEqual(page.signals["handwriting_lines"]["veto"], "form" if signals else "no_writing")
                self.assertEqual([block.text for block in doc.blocks], [text] if text else [])
                self.assertEqual([entry.reason for entry in doc.unread], warned)

    def test_the_warning_stays_when_the_weaker_print_reading_takes_over(self):
        doc = document()
        printed(doc, "של", line_crop=False)
        doc.unread.clear()
        self.reconsider(doc, specks(), print_line=(LineReading("ספר טוב מאוד", 0.6), "stand-in"), router=(0.9, 0.0))
        self.assertNotIn("שלום רב לכם", [block.text for block in doc.blocks])
        self.assertEqual([entry.reason for entry in doc.unread], ["ocr_line_unread"])

    def test_print_that_stays_on_plain_handwriting_leaves_a_warning_unless_it_is_sure(self):
        sure, unsure = (LineReading("ספר", confidence) for confidence in (0.95, 0.7))
        for draw, router, print_line, warned in (
                (pen_strokes, (1.0, 0.0), unsure, ["ocr_line_unread"]),  # the print line reader is the surer of two unsure ones
                (pen_strokes, (1.0, 0.0), sure, []), (pen_strokes, (0.3, 0.0), unsure, []), (specks, (1.0, 0.0), unsure, [])):
            with self.subTest(picture=draw.__name__, router=router, print_confidence=print_line.confidence):
                doc = document()
                page = printed(doc, "ספר", line_crop=False)
                doc.unread.clear()
                self.reconsider(doc, draw(), reader=StandIn("שלום רב לכם", 0.6), print_line=(print_line, "stand-in"), router=router)
                self.assertEqual([block.text for block in doc.blocks], ["ספר"])
                self.assertFalse(page.signals["handwriting_lines"]["chosen"])
                self.assertNotIn("veto", page.signals["handwriting_lines"])
                self.assertEqual([entry.reason for entry in doc.unread], warned)

    def test_the_router_alone_never_refuses(self):
        doc = document()
        printed(doc, "", line_crop=False)
        self.reconsider(doc, pen_strokes(), reader=StandIn("שלום רב לכם", 0.9), router=(0.0, 0.0))
        self.assertEqual([block.text for block in doc.blocks], ["שלום רב לכם"])
        self.assertEqual([entry.reason for entry in doc.unread], ["handwriting_line_unsure"])

    def test_what_both_the_router_and_the_reader_doubt_stays_with_print(self):
        # a damaged printed line: the router takes it for print, and the handwriting reader is not sure of its text
        for text, print_line, warned in (("", None, ["ocr_found_no_text"]), ("ספר", None, ["ocr_line_unread"]),
                                         ("ספר", (LineReading("ספר", 0.95), "stand-in"), [])):
            with self.subTest(text=text, print_line=print_line):
                doc = document()
                page = printed(doc, text, line_crop=False)
                if text:
                    doc.unread.clear()
                self.reconsider(doc, pen_strokes(), reader=StandIn("שלום רב לכם", 0.89), print_line=print_line, router=(0.3, 0.0))
                self.assertEqual([block.text for block in doc.blocks], [text] if text else [])
                self.assertEqual([entry.reason for entry in doc.unread], warned)
                self.assertFalse(page.signals["handwriting_lines"]["chosen"])

    def test_a_fair_print_reading_gives_way_only_to_a_very_sure_one_when_the_router_doubts(self):
        for router, confidence, chosen in ((0.3, 0.96, False), (0.3, 0.97, True), (0.95, 0.87, True)):
            with self.subTest(router=router, confidence=confidence):
                doc = document()
                printed(doc, "ספר טוב", line_crop=True, score=0.6)
                self.reconsider(doc, pen_strokes(), reader=StandIn("שלום רב לכם היום", confidence), router=(router, 0.0))
                self.assertEqual(doc.blocks[0].text, "שלום רב לכם היום" if chosen else "ספר טוב")
                if not chosen:
                    self.assertEqual([entry.reason for entry in doc.unread], ["ocr_line_unread"])

    def test_a_refused_row_with_a_weak_print_reading_leaves_a_warning(self):
        doc = document()
        printed(doc, "", line_crop=False)
        with patch.object(writing_ink, "judge_rows", return_value=[writing_ink.NO] * 3):
            self.reconsider(doc, filled_ledger(), print_line=(LineReading("ספר", 0.6), "stand-in"))
        self.assertEqual([block.text for block in doc.blocks], ["ספר"] * 3)
        self.assertEqual([entry.reason for entry in doc.unread], ["ocr_line_unread"] * 3)

    def test_a_reading_in_doubt_is_kept_and_marked(self):
        # strokes the router wavers on; strokes too faint to measure that it is certain of; rows of such strokes
        faint = pen_strokes().convert("L").point(lambda level: 245 - (245 - level) // 40)
        self.assertEqual(writing_ink.letter_places(faint), 0)
        for image, router, rows in ((pen_strokes(), (0.3, 0.0), 1), (faint, (0.99, 0.0), 1), (filled_ledger(), (0.3, 0.0), 3)):
            with self.subTest(router=router, rows=rows):
                doc = document()
                page = printed(doc, "", line_crop=False)
                self.reconsider(doc, image, reader=StandIn("שלום רב לכם", 0.9), router=router)
                self.assertEqual([block.text for block in doc.blocks], ["שלום רב לכם"] * rows)
                self.assertEqual([entry.reason for entry in doc.unread], ["handwriting_line_unsure"] * rows)
                self.assertTrue(all("handwriting_line_unsure" in block.flags for block in doc.blocks))
                self.assertEqual(page.flags.count("handwriting_line_unsure"), 1)

    def test_the_image_is_judged_in_three_steps(self):
        no, maybe, yes = writing_ink.NO, writing_ink.MAYBE, writing_ink.YES
        for draw, router, judged in ((pen_strokes, 0.5, yes), (pen_strokes, 0.49, maybe), (pen_strokes, 0.0, maybe),
                                     (specks, 0.97, no), (specks, 0.98, maybe)):
            with self.subTest(picture=draw.__name__, router=router), patch.object(line_router, "scores", return_value=(router, 0.0)):
                self.assertEqual(writing_ink.judge(draw()), judged)
        # a sure reading of ink too small for letters stays when the picture looks like handwriting
        for router, confidence, judged in ((0.0, 0.89, no), (0.0, 0.9, maybe), (0.49, 0.9, maybe), (0.89, 0.89, no), (0.89, 0.9, yes),
                                           (0.9, 0.0, no), (0.95, 0.0, yes)):
            with (self.subTest(router=router, confidence=confidence, picture="pen strokes"),
                  patch.object(line_router, "scores", return_value=(router, 0.0))):
                self.assertEqual(writing_ink.judge(pen_strokes(), confidence), judged)
        for router, confidence, judged in ((0.0, 0.96, no), (0.49, 0.96, no), (0.49, 0.97, maybe), (0.5, 0.9, yes)):
            with (self.subTest(router=router, confidence=confidence, picture="pen strokes over print"),
                  patch.object(line_router, "scores", return_value=(router, 0.0))):
                self.assertEqual(writing_ink.judge(pen_strokes(), confidence, over_print=True), judged)
        for router, confidence, judged in ((0.5, 0.9, maybe), (0.5, 0.89, no), (0.9, 0.8, maybe), (0.9, 0.79, no), (0.49, 0.99, no)):
            with (self.subTest(router=router, confidence=confidence),
                  patch.object(line_router, "scores", return_value=(router, 0.0))):
                self.assertEqual(writing_ink.judge(specks(), confidence), judged)

    def test_writing_in_an_empty_grid_is_still_read(self):
        # a ledger or a form filled in by hand: print finds the grid and nothing in it
        doc = document()
        printed(doc, "", line_crop=False)
        doc.blocks.append(Block(kind="table", source="ocr", tool="tesseract", page=0, text=""))
        self.reconsider(doc, pen_strokes())
        self.assertEqual([(block.kind, block.text) for block in doc.blocks], [("text", "שלום רב לכם")])

    def test_the_rows_of_a_ledger_are_read_one_by_one(self):
        doc = document()
        printed(doc, "", line_crop=False)
        ledger = filled_ledger()
        self.reconsider(doc, ledger)
        self.assertEqual([block.text for block in doc.blocks], ["שלום רב לכם"] * 3)
        self.assertEqual([round(block.bbox[1] // 110) for block in doc.blocks], [0, 1, 2])

    def test_a_warning_the_new_reading_does_not_answer_survives_it(self):
        doc = document()
        printed(doc, "", line_crop=False)
        doc.unread.append(Unread(scope="part_line", reason="checkbox_state_unsure", page=0))
        self.reconsider(doc, pen_strokes())
        self.assertEqual([block.text for block in doc.blocks], ["שלום רב לכם"])
        self.assertEqual([entry.reason for entry in doc.unread], ["checkbox_state_unsure"])
