"""A page stored on its side is read by the handwriting route in the turn print read it in, or, when print chose none,
the turn the handwriting segmenter finds long lines in. Offline: invented ink, invented segmentations and readings."""

import os
import random
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

import heocr
from heocr import handwriting_page as hp
from heocr.contract import Block, Page
from heocr.handwriting_page import HandwritingPageConfig, HandwritingPageReader, TextLine
from heocr.models import ModelError
from heocr.ocr import orientation
from heocr.ocr.pieces import Piece
from heocr.pdf.reader import _hw_page_turn
from tests.test_handwriting_page import AUTO, FakeSegmenter, box_line, invented_page, png

WIDTH, HEIGHT = 440, 840  # stored portrait: the writing runs down the left half


def sideways_page():
    image = Image.new("L", (WIDTH, HEIGHT), 255)
    draw = ImageDraw.Draw(image)
    for x in range(20, 200, 30):
        for y in range(40, 780, 13):
            draw.line([(x + 8, y), (x, y + 5), (x + 12, y + 9)], fill=0, width=3)
    return image


class TurnSegmenter:
    """Finds six long lines in the top half of a landscape image, and short fragments otherwise."""
    name = "kraken-blla"
    sha256 = "a" * 64
    version = None

    def __init__(self):
        self.calls = 0

    def segment(self, image):
        self.calls += 1
        w, h = image.size
        if w > h:
            return [box_line(10, y, w - 10, y + 12) for y in range(8, h // 2 - 12, 16)][:6]
        return [box_line(10 + 20 * i, 10, 25 + 20 * i, 30) for i in range(8)]


class InkReader:
    """Reads a crop with ink confidently, a blank crop with little confidence."""

    def __init__(self):
        self.crops = []

    def read(self, image):
        self.crops.append(image)
        return ("שורה", 0.9) if image.getextrema()[0] < 128 else ("ש", 0.2)


def page_reader(segmenter, reader):
    return HandwritingPageReader(HandwritingPageConfig("kraken-blla"), segmenter=segmenter, reader=reader)


class SegmenterTurnTest(unittest.TestCase):
    def doc(self):
        return heocr.Document("", 0, "png", "invented")

    def test_a_page_whose_ink_runs_across_it_is_not_segmented(self):
        for upright in (LinesRunAcrossTest().page(), LinesRunAcrossTest().page(last=260)):
            segmenter = TurnSegmenter()
            self.assertEqual(hp.segmenter_turn(self.doc(), page_reader(segmenter, InkReader()), upright), 0)
            self.assertEqual(segmenter.calls, 0)

    def test_an_upright_page_the_ink_does_not_settle_stays_and_is_segmented_once(self):
        lines = [box_line(20, y, 380, y + 20) for y in range(10, 200, 30)]
        segmenter, page = FakeSegmenter(lines), invented_page(400, 220)
        unsettled = patch("heocr.ocr.orientation.lines_run_across", return_value=False)
        unsettled.start()
        self.addCleanup(unsettled.stop)
        counting = patch.object(FakeSegmenter, "segment", autospec=True, side_effect=lambda self, image: list(self.lines))
        reader = page_reader(segmenter, InkReader())
        with counting as segment:
            self.assertEqual(hp.segmenter_turn(self.doc(), reader, page), 0)
            reader.read(self.doc(), page)
        self.assertEqual(segment.call_count, 1)  # the reading reuses the segmentation the turn check made
        self.assertIsNone(reader.memo)

    def test_a_page_on_its_side_takes_the_turn_its_lines_read_in(self):
        reader = page_reader(TurnSegmenter(), InkReader())
        self.assertEqual(hp.segmenter_turn(self.doc(), reader, sideways_page()), 270)  # the left edge comes to the top
        mirrored = sideways_page().transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        self.assertEqual(hp.segmenter_turn(self.doc(), page_reader(TurnSegmenter(), InkReader()), mirrored), 90)

    def test_no_turn_without_far_more_long_lines(self):
        class Few(TurnSegmenter):
            def segment(self, image):
                return super().segment(image)[:3]
        self.assertEqual(hp.segmenter_turn(self.doc(), page_reader(Few(), InkReader()), sideways_page()), 0)


class FewLinesTest(unittest.TestCase):
    """A few written lines show the look at the ink too little. The word detector's pieces settle them before any segmentation."""

    def turn(self, found, image, error=None):
        segmenter = TurnSegmenter()
        with (patch("heocr.ocr.orientation.lines_run_across", return_value=False),
              patch("heocr.ocr.pieces.detector_for", return_value=Mock(find=Mock(return_value=found, side_effect=error)))):
            turn = hp.segmenter_turn(heocr.Document("", 0, "png", "invented"), page_reader(segmenter, InkReader()), image)
        return turn, segmenter.calls

    def test_words_that_run_across_the_page_settle_it(self):
        words = [Piece((100, y), 150, 20, 0.0) for y in (30, 70, 110)]
        self.assertEqual(self.turn(words, invented_page(400, 220)), (0, 0))
        self.assertEqual(self.turn([*words, Piece((300, 60), 20, 140, 0.0)], invented_page(400, 220)), (0, 0))

    def test_anything_less_clear_is_segmented(self):
        standing, level = Piece((50, 100), 20, 150, 0.0), Piece((200, 20), 300, 20, 0.0)
        scraps = [Piece((90, 200), 60, 30, 0.0), Piece((200, 500), 110, 50, 0.0)]  # all that dark ruled lines leave to be found
        short = [Piece((90, 200), 100, 20, 0.0)]  # one long piece, on less than half the width
        for found in ([standing] * 3, [standing, level], [Piece((50, 50), 30, 28, 0.0)], scraps, scraps * 4, short, []):
            self.assertEqual(self.turn(found, sideways_page())[0], 270)
        self.assertEqual(self.turn([], sideways_page(), RuntimeError)[0], 270)


def short_list(size=(1652, 2338), words=10):
    """An invented list in one narrow column at the right: a word of pen strokes to a line, a tenth of the page wide."""
    image, drawing = Image.new("L", size, 250), random.Random(5)
    draw = ImageDraw.Draw(image)
    for row in range(words):
        x, y = size[0] - 160 - drawing.randint(0, 20), 250 + 150 * row
        for _ in range(drawing.randint(3, 6)):
            draw.line([(x, y), (x - 12, y + drawing.randint(20, 44)), (x - 24, y + 4), (x - 28, y + 44)], fill=50, width=5)
            x -= 40
    return image


class SmallLookTest(unittest.TestCase):
    """A short list in a narrow column settles by a small look at the page on its side (heocr#841)."""

    def turn(self, image, **look):
        segmenter = TurnSegmenter()
        segmenter.lines_across = Mock(**look)
        with (patch("heocr.ocr.orientation.lines_run_across", return_value=False),
              patch("heocr.ocr.pieces.detector_for", return_value=None)):
            turn = hp.segmenter_turn(heocr.Document("", 0, "png", "invented"), page_reader(segmenter, InkReader()), image)
        return turn, segmenter

    def test_few_lines_on_its_side_settle_it_with_no_segmentation(self):
        for found in (0, hp.TURN_LOOK_LINES - 1):
            turn, segmenter = self.turn(short_list(), return_value=found)
            self.assertEqual((turn, segmenter.calls), (0, 0))
            (seen, share), _ = segmenter.lines_across.call_args
            self.assertEqual((seen.size, share), ((2338, 1652), hp.TURN_LOOK_SHARE))

    def test_lines_on_its_side_or_no_answer_leave_it_to_the_full_check(self):
        for look in ({"return_value": hp.TURN_LOOK_LINES}, {"return_value": None}, {"side_effect": RuntimeError}):
            turn, segmenter = self.turn(sideways_page(), **look)
            self.assertEqual((turn, segmenter.calls), (270, 3))

    def test_small_writing_is_not_left_to_the_look(self):
        """Lines of small letters are lost to it: a page of them on its side has to come to the full check."""
        page = Image.new("L", (1652, 2338), 250)
        draw = ImageDraw.Draw(page)
        for row in range(6):
            for k in range(70):
                x, y = 200 + 60 * row, 300 + 24 * k
                draw.line([(x, y), (x + 15, y + 5), (x + 2, y + 11)], fill=50, width=3)
        few = page.copy()
        ImageDraw.Draw(few).rectangle((0, 540, 1652, 2338), fill=250)  # what is left is too little ink for five long lines
        turn, segmenter = self.turn(page, return_value=0)
        segmenter.lines_across.assert_not_called()
        self.assertEqual(segmenter.calls, 3)
        turn, segmenter = self.turn(few, return_value=9)
        segmenter.lines_across.assert_not_called()
        self.assertEqual((turn, segmenter.calls), (0, 0))
        draw.line((0, 600, 1652, 600), fill=50, width=4)  # ruling joins the marks it crosses: their ink then says nothing
        self.assertEqual(self.turn(page, return_value=0)[1].calls, 3)

    def test_a_full_page_is_not_settled_by_the_look(self):
        page = Image.new("L", (1652, 2338), 250)
        draw = ImageDraw.Draw(page)
        for row in range(12):
            for k in range(40):
                x, y = 200 + 100 * row, 300 + 46 * k
                draw.line([(x, y), (x + 34, y + 8), (x + 4, y + 26)], fill=50, width=4)
        turn, segmenter = self.turn(page, return_value=0)
        self.assertEqual(segmenter.calls, 3)

    def test_the_look_asks_for_less_than_a_turn_does(self):
        self.assertLess(hp.TURN_LOOK_LINES, hp.TURN_MIN_LONG)
        self.assertLess(hp.TURN_LOOK_SHARE, hp.TURN_LONG_SHARE)

    def limit(self, segmenter, page):
        """The turn check of ``page`` against one segmentation of it, in processor time of one run."""
        hp._marks(page)  # the libraries it needs are loaded before anything is timed
        started = time.process_time()
        segmenter.segment(page)
        once, started = time.process_time() - started, time.process_time()
        with (patch("heocr.ocr.orientation.lines_run_across", return_value=False),
              patch("heocr.ocr.pieces.detector_for", return_value=None)):
            self.assertEqual(hp.segmenter_turn(heocr.Document("", 0, "png", "invented"), page_reader(segmenter, InkReader()), page), 0)
        self.assertLess(time.process_time() - started, .6 * once)  # three times one segmentation before

    def test_the_turn_check_costs_less_than_one_segmentation(self):
        """Counted, not timed: beside the real work on the page, a stand-in's time says how fast the machine is."""
        class Counted(TurnSegmenter):
            """Finds nothing, and adds up what it was asked for: one segmentation is 1, a small look the tenth the real one takes."""
            cost = 0.0

            def segment(self, image):
                self.cost += 1
                return []

            def lines_across(self, image, share):
                self.cost += .1
                return 0

        segmenter = Counted()
        with (patch("heocr.ocr.orientation.lines_run_across", return_value=False),
              patch("heocr.ocr.pieces.detector_for", return_value=None)):
            self.assertEqual(hp.segmenter_turn(heocr.Document("", 0, "png", "invented"), page_reader(segmenter, InkReader()), short_list()), 0)
        self.assertGreater(segmenter.cost, 0)
        self.assertLess(segmenter.cost, .6)  # three segmentations before

    @unittest.skipUnless(os.environ.get("HEOCR_TURN_SEGMENTER"), "HEOCR_TURN_SEGMENTER names no segmenter file")
    def test_the_turn_check_with_the_real_segmenter_costs_less_than_one_segmentation(self):
        from heocr.handwriting_seg_onnx import OnnxBllaSegmenter
        from heocr.models import HANDWRITING_SEGMENTER_ONNX

        self.limit(OnnxBllaSegmenter(Path(os.environ["HEOCR_TURN_SEGMENTER"]), HANDWRITING_SEGMENTER_ONNX.sha256), short_list())


class NarrowListTest(unittest.TestCase):
    """The lines of a list in narrow columns are never long. On its side its words stand on end, and small looks find fewer lines."""
    ON_END, LEVEL = Piece((50, 100), 20, 90, 0.0), Piece((200, 20), 90, 20, 0.0)

    def turn(self, *, found=(ON_END,) * 6, here=4, aside=9, sure=(.7, .9)):
        """The turn of a page, and how often it was segmented. The small looks find ``here`` lines on it as it stands and ``aside``
        turned; ``sure`` is the line reader's confidence in its words turned by 90 and by 270 degrees."""
        page = sideways_page()

        class Narrow(TurnSegmenter):
            def lines_across(self, image, share):
                count = here if image.size == page.size else aside
                return count if share == 0 or count is None else 0  # none of the lines is long

        segmenter = Narrow()
        with (patch("heocr.ocr.orientation.lines_run_across", return_value=False),
              patch("heocr.ocr.pieces.detector_for", return_value=Mock(find=Mock(return_value=list(found)))),
              patch("heocr.handwriting_page._marks", return_value=[.03] * 20),
              patch("heocr.handwriting_page._mean_confidence", side_effect=list(sure)) as read):
            doc = heocr.Document("", 0, "png", "invented")
            turn = hp.segmenter_turn(doc, page_reader(segmenter, InkReader()), page)
        self.assertEqual(doc._hw_turned_by_words, bool(turn) and not segmenter.calls)
        for call in read.call_args_list if not segmenter.calls else ():
            self.assertEqual({crop.size for crop in call.args[1]}, {(96, 26)})  # the words, lying level, with an edge
        return turn, segmenter.calls

    def test_a_list_on_its_side_takes_the_turn_its_words_read_best_in(self):
        self.assertEqual(self.turn(), (270, 0))  # and is not segmented to find it
        self.assertEqual(self.turn(sure=(.95, .9)), (90, 0))
        self.assertEqual(self.turn(found=[self.ON_END] * 3 + [self.LEVEL] * 6), (270, 0))  # many words are taken for level ones

    def test_an_upright_list_is_settled_by_the_small_look_as_before(self):
        self.assertEqual(self.turn(found=[self.LEVEL] * 6), (0, 0))
        self.assertEqual(self.turn(found=[self.LEVEL] * 20 + [self.ON_END]), (0, 0))

    def test_a_column_of_single_figures_stays(self):
        """Its figures stand on end too, but it does not show more lines turned."""
        self.assertEqual(self.turn(here=9), (0, 0))
        self.assertEqual(self.turn(here=8), (0, 0))  # one line more is not enough
        self.assertEqual(self.turn(here=0, aside=4), (0, 0))  # too few to tell

    def test_words_that_read_the_same_either_way_say_nothing(self):
        self.assertEqual(self.turn(sure=(.8, .8)), (0, 0))

    def test_without_small_looks_the_full_check_decides(self):
        self.assertGreater(self.turn(here=None, aside=None)[1], 0)


class TurnUncheckedTest(unittest.TestCase):
    """A turn that could not be checked shows in the output, once; one that needed no segmenter does not."""

    def flags(self, reader, image, *degrees):
        doc = heocr.Document("", 0, "png", "invented")
        check = hp.quarter_check if degrees else hp.segmenter_turn
        with (patch("heocr.handwriting_page.load_segmenter", side_effect=FileNotFoundError),
              patch("heocr.ocr.pieces.detector_for", return_value=None)):
            for _ in range(2):
                self.assertEqual(check(doc, reader, image, *degrees), degrees[0] if degrees else 0)
        return doc.flags

    def test_a_missing_or_failing_segmenter_is_reported(self):
        class Failing(TurnSegmenter):
            def segment(self, image):
                raise RuntimeError
        for degrees in ((), (90,)):
            for reader in (page_reader(None, None), page_reader(Failing(), InkReader())):
                self.assertEqual(self.flags(reader, sideways_page(), *degrees), ["hw_page_turn_unchecked"])

    def test_a_page_that_needs_no_check_reports_nothing(self):
        self.assertEqual(self.flags(page_reader(None, None), LinesRunAcrossTest().page()), [])
        self.assertEqual(self.flags(page_reader(None, None), sideways_page(), 180), [])


class LinesRunAcrossTest(unittest.TestCase):
    def page(self, tilt=0, columns=1, shade=False, last=1150, drawn=None):
        """An invented page of written-looking lines, 900 by 1200."""
        image = Image.new("L", (900, 1200), 255)
        draw = ImageDraw.Draw(image)
        for row, y in enumerate(range(90, last, 42)):
            for column in range(columns):
                left, right = 60 + column * 800 // columns, 20 + (column + 1) * 800 // columns
                # Letters of uneven width, words apart: strokes of real lines do not stand in columns.
                x, end, drawing = left + row * 13 % 19, right - (row % 3) * 60 // columns, random.Random(row * 7 + column)
                while x < end:
                    draw.line([(x, y + 14), (x + 6, y + (x + row) % 9), (x + 11, y + 17)], fill=30, width=3)
                    x += drawing.choice((12, 14, 17, 20, 34))
        for x in range(60, 880, 100) if drawn == "table" else range(30, 900, 38) if drawn in ("across", "squares") else ():
            draw.line([(x, 40), (x + 12, 1160)], fill=60, width=4)
        for y in range(40, 1200, 38) if drawn == "squares" else (60, 1155) if drawn == "table" else ():
            draw.line([(40, y), (860, y + 8)], fill=60, width=4)
        if drawn == "border":
            draw.rectangle([0, 0, 22, 1200], fill=0)
        image = image.rotate(tilt, fillcolor=255)
        if shade:  # one side of a photographed sheet lies in shadow
            image = Image.composite(image, image.point(lambda v: v // 2), Image.linear_gradient("L").rotate(90).resize(image.size))
        return image

    def test_upright_pages_pass_and_the_same_pages_on_their_side_do_not(self):
        for case in ({}, {"tilt": 6}, {"tilt": -6}, {"columns": 2}, {"shade": True}, {"last": 260},
                     {"drawn": "table"}, {"drawn": "across"}, {"drawn": "squares"}, {"drawn": "border"}):
            page = self.page(**case)
            if case not in ({"tilt": -6}, {"drawn": "across"}):  # these two are left to the full check, which costs only time
                self.assertTrue(orientation.lines_run_across(page), case)
            for degrees in (90, 270):
                self.assertFalse(orientation.lines_run_across(orientation.turned(page, degrees)), (case, degrees))

    def test_a_tight_list_of_short_words_on_its_side_does_not_pass(self):
        for columns in (1, 3):
            page = Image.new("L", (900, 1200), 255)
            draw = ImageDraw.Draw(page)
            for column in range(columns):
                for row, y in enumerate(range(80, 1120, 20)):  # lines close together, each one short word from the same edge
                    right = 860 - 280 * column
                    for x in range(right - 40 - row * 7 % 50, right, 12):
                        draw.rectangle([x, y, x + 8, y + 15], outline=30, width=3)
            for degrees in (90, 270):
                self.assertFalse(orientation.lines_run_across(orientation.turned(page, degrees)), (columns, degrees))

    def test_nothing_to_go_by_is_not_a_pass(self):
        for size in ((900, 1200), (3, 2), (1, 1)):
            self.assertFalse(orientation.lines_run_across(Image.new("L", size, 255)))
        dot = Image.new("L", (900, 1200), 255)
        dot.putpixel((450, 600), 0)
        self.assertFalse(orientation.lines_run_across(dot))

    def test_the_look_is_cheap(self):
        page = self.page().resize((2700, 3600))
        started = time.process_time()
        orientation.lines_run_across(page)
        self.assertLess(time.process_time() - started, 1.5)  # 0.1 to 0.3 s; one segmentation takes several


class TimeLimit:
    """The turn checks may add ``LIMIT`` to a page's processor time. Measured on real pages on which the checks run (the release
    gate's sets, kept off the repository). Both are timed in the same run, so other work on the computer matters little."""
    LIMIT: float
    FOLDER: str

    def setUp(self):
        if not os.environ.get(self.FOLDER):
            self.skipTest(f"{self.FOLDER} names no folder of pages")

    def test_the_turn_checks_stay_within_the_limit(self):
        from heocr.pdf import reader

        spent, over, ran = [0.0], [], 0
        real = reader._hw_page_turn

        def timed(*args):
            started = time.process_time()
            try:
                return real(*args)
            finally:
                spent[0] += time.process_time() - started

        photos = sorted(path for path in Path(os.environ[self.FOLDER]).iterdir()
                        if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".pdf", ".tif", ".tiff"))
        self.assertTrue(photos)
        with patch("heocr.pdf.reader._hw_page_turn", side_effect=timed):
            for photo in photos:
                spent[0], started = 0.0, time.process_time()
                with patch("heocr.handwriting_page.segmenter_turn", side_effect=hp.segmenter_turn) as checked:
                    heocr.extract(photo)
                rest = time.process_time() - started - spent[0]
                ran += checked.call_count
                if spent[0] > self.LIMIT * rest:
                    over.append(f"{photo.name}: {spent[0]:.1f} s on {rest:.1f} s")
        self.assertGreater(ran, 0, "the check ran on none of these pages, so they show nothing")
        self.assertEqual(over, [])


class PhotoTimeLimitTest(TimeLimit, unittest.TestCase):
    """Photos and scans of printed pages: in 0.4.23's candidate the checks took up to three times as long as all the rest."""
    LIMIT, FOLDER = .10, "HEOCR_TURN_PHOTOS"


class FewLinesTimeLimitTest(TimeLimit, unittest.TestCase):
    """Images of a few written lines, which take a few seconds to read, so that the two quick looks weigh more: the checks took
    up to three times as long as all the rest while only the look at the ink stood before them."""
    LIMIT, FOLDER = .25, "HEOCR_TURN_CROPS"


class QuarterCheckTest(unittest.TestCase):
    def doc(self):
        return heocr.Document("", 0, "png", "invented")

    def test_the_opposite_quarter_wins_when_its_lines_read_more_confidently(self):
        reader = page_reader(TurnSegmenter(), InkReader())
        self.assertEqual(hp.quarter_check(self.doc(), reader, sideways_page(), 90), 270)
        self.assertIsNotNone(reader.memo)  # the reading reuses the chosen turn's segmentation

    def test_print_quarter_kept_when_it_reads_as_well(self):
        self.assertEqual(hp.quarter_check(self.doc(), page_reader(TurnSegmenter(), InkReader()), sideways_page(), 270), 270)

    def test_half_turns_and_upright_pages_are_not_checked(self):
        segmenter = TurnSegmenter()
        for degrees in (0, 180):
            self.assertEqual(hp.quarter_check(self.doc(), page_reader(segmenter, InkReader()), sideways_page(), degrees), degrees)
        self.assertEqual(segmenter.calls, 0)


class ForcedPageTurnTest(unittest.TestCase):
    def test_force_reads_a_sideways_page_turned_and_boxes_come_back_to_the_page(self):
        segmenter, reader = TurnSegmenter(), InkReader()
        with (patch("heocr.handwriting_page.load_segmenter", return_value=segmenter),
              patch("heocr.handwriting_page.load_line_reader", return_value=reader),
              patch("heocr.pdf.reader.engine_for", side_effect=AssertionError("no page OCR"))):
            doc = heocr.extract(png(sideways_page()), handwriting=HandwritingPageConfig("kraken-blla"))
        (page,) = doc.pages
        self.assertIn("hw_page_turned", page.flags)
        self.assertEqual(page.signals["hw_page_turn_degrees"], 270)
        self.assertEqual(page.signals["handwriting_page"]["lines_detected"], 6)
        self.assertTrue(doc.blocks)
        for block in doc.blocks:
            for line in block.lines:
                x0, y0, x1, y1 = line.bbox
                self.assertTrue(0 <= x0 < x1 <= page.width + 1e-6 and 0 <= y0 < y1 <= page.height + 1e-6, line.bbox)
                self.assertGreater(y1 - y0, x1 - x0)  # a written line runs down the stored page
                self.assertLess(x1, page.width / 2 + 1e-6)  # in its left half, where the ink is
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_lines_past_the_short_side_of_a_page_read_on_its_side_keep_their_boxes(self):
        class Halves(TurnSegmenter):
            def segment(self, image):
                w, h = image.size
                if w < h:
                    return super().segment(image)
                return [box_line(x, y, x + w // 2 - 20, y + 12) for y in range(8, h // 2 - 12, 16) for x in (10, w // 2 + 10)]

        for degrees, page in ((270, sideways_page()), (90, sideways_page().transpose(Image.Transpose.FLIP_LEFT_RIGHT))):
            with patch("heocr.handwriting_page.load_segmenter", return_value=Halves()), \
                    patch("heocr.handwriting_page.load_line_reader", return_value=InkReader()):
                doc = heocr.extract(png(page), handwriting=HandwritingPageConfig("kraken-blla"))
            self.assertEqual(doc.pages[0].signals["hw_page_turn_degrees"], degrees)
            sheet = doc.pages[0]
            boxes = [block.bbox for block in doc.blocks if block.source == "ocr"]
            self.assertGreater(len(boxes), 12)
            for x0, y0, x1, y1 in boxes:
                self.assertTrue(0 <= x0 < x1 <= sheet.width and 0 <= y0 < y1 <= sheet.height, (x0, y0, x1, y1))
                self.assertGreater((y1 - y0) / sheet.height, .4)  # each line runs along half of the long side
            self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_without_the_photo_detector_a_written_page_is_not_called_a_photo(self):
        with (patch("heocr.handwriting_page.load_segmenter", return_value=TurnSegmenter()),
              patch("heocr.handwriting_page.load_line_reader", return_value=InkReader()),
              patch("heocr.models.locate", side_effect=ModelError("not installed"))):
            doc = heocr.extract(png(sideways_page()), handwriting=HandwritingPageConfig("kraken-blla"))
        self.assertIn("hw_page_turned", doc.pages[0].flags)
        self.assertNotIn("photo_detector_unavailable", doc.flags)

    def test_force_on_an_upright_page_is_unchanged(self):
        from tests.test_handwriting_page import FakeReader

        with (patch("heocr.handwriting_page.load_segmenter", return_value=FakeSegmenter()),
              patch("heocr.handwriting_page.load_line_reader", return_value=FakeReader()),
              patch("heocr.pdf.reader.engine_for", side_effect=AssertionError("no page OCR"))):
            doc = heocr.extract(png(invented_page()), handwriting=HandwritingPageConfig("kraken-blla"))
        (page,) = doc.pages
        self.assertNotIn("hw_page_turned", page.flags)
        self.assertNotIn("hw_page_turn_degrees", page.signals)
        self.assertEqual(doc.blocks[0].bbox, [25.0, 17.0, 185.5, 29.5])


class AutoPageTurnTest(unittest.TestCase):
    def run_auto(self, flags, signals, returned, segmenter_turn=0, checked=None):
        seen = {"gate": [], "reconsider": []}
        checked = checked or {}

        def gate(doc, image, sig):
            seen["gate"].append(image.size)
            sig["hw_page_auto"] = {"gate": 3.0, "threshold": 2.0, "handwritten": True, "routed": False}
            return True

        def printed(doc, index, page, w, h, kind, sig, text, fl, *args, **kwargs):
            doc.pages.append(Page(index, w, h, kind, "ocr", {**sig, **signals}, {"status": "ocr"}, fl + flags))
            return returned

        def reconsider(doc, image, scale, first, before, chars, **kwargs):
            seen["reconsider"].append((image.size, kwargs))

        with (patch("heocr.handwriting_page.gate", side_effect=gate),
              patch("heocr.handwriting_page.reconsider", side_effect=reconsider),
              patch("heocr.handwriting_page.segmenter_turn", return_value=segmenter_turn) as chooser,
              patch("heocr.handwriting_page.quarter_check", side_effect=lambda doc, reader, gray, d: checked.get(d, d)),
              patch("heocr.pdf.reader._ocr_page_print", side_effect=printed)):
            doc = heocr.extract(png(sideways_page()), handwriting=AUTO, check_numbers=False)
        return doc, seen, chooser

    def test_print_turned_the_page_so_the_handwriting_route_judges_and_reads_it_turned(self):
        doc, seen, chooser = self.run_auto(["ocr_page_turned"], {"ocr_page_turn_degrees": 270}, 270)
        chooser.assert_not_called()
        self.assertEqual(seen["gate"], [(WIDTH, HEIGHT), (HEIGHT, WIDTH)])  # as stored, then in print's turn
        self.assertEqual(seen["reconsider"], [((HEIGHT, WIDTH), {"turned": 270})])
        self.assertEqual(doc.pages[0].signals["hw_page_turn_degrees"], 270)

    def test_print_quarter_turn_that_leaves_the_writing_upside_down_is_corrected(self):
        doc, seen, chooser = self.run_auto(["ocr_page_turned"], {"ocr_page_turn_degrees": 90}, 90, checked={90: 270})
        chooser.assert_not_called()
        self.assertEqual(seen["reconsider"], [((HEIGHT, WIDTH), {"turned": 270})])
        self.assertEqual(doc.pages[0].signals["hw_page_turn_degrees"], 270)

    def test_when_print_abstains_the_segmenter_turn_is_used(self):
        doc, seen, chooser = self.run_auto([], {}, 0, segmenter_turn=90)
        chooser.assert_called_once()
        self.assertEqual(seen["reconsider"], [((HEIGHT, WIDTH), {"turned": 90})])

    def test_an_upright_page_is_reconsidered_exactly_as_before(self):
        for returned in (None, 0):  # turns not tried, or tried and none better while the segmenter keeps the page
            doc, seen, chooser = self.run_auto([], {}, returned)
            self.assertEqual(seen["gate"], [(WIDTH, HEIGHT)])
            self.assertEqual(seen["reconsider"], [((WIDTH, HEIGHT), {})])
            self.assertNotIn("hw_page_turn_degrees", doc.pages[0].signals)
            self.assertEqual(chooser.call_count, int(returned == 0))


class PrintInTurnTest(unittest.TestCase):
    """Print reads a page again in the turn the segmenter found, when no handwriting route takes the page (heocr#927)."""

    def extract(self, first, again, *, abstained=0, turn=270, by_words=True, routed=False, says="קריאה במצב ישר"):
        """The document, and the turns print read the page in. ``first`` and ``again`` are its confidence in the two readings."""
        turns = []

        def block(text, confidence):
            return Block("text", text, page=0, bbox=[0, 0, 10, 10], ocr={"status": "unverified", "words": 3, "mean_confidence": confidence})

        def printed(doc, index, page, w, h, kind, signals, text, flags, *args, **kwargs):
            doc.pages.append(Page(index, w, h, kind, "ocr", signals, {"status": "ocr"}, list(flags)))
            doc.blocks.append(block("קריאה על הצד", first))
            return abstained

        def kept(doc, index, page, w, h, kind, signals, text, flags, rendered=None, *, turn=None, **options):
            turns.append(turn[0])
            self.assertEqual(turn[1].size, (HEIGHT, WIDTH))
            doc.pages.append(Page(index, w, h, kind, "ocr", {**signals, "ocr_page_turn_degrees": turn[0]}, {"status": "ocr"},
                                  flags + ["ocr_page_turned"]))
            doc.blocks.append(block(says, again))

        def gate(doc, image, signals):
            signals["hw_page_auto"] = {"handwritten": True, "routed": False}
            return True

        def reconsider(doc, image, scale, first, before, chars, **kwargs):
            doc.pages[-1].signals["hw_page_auto"] = {"handwritten": True, "routed": routed}

        def segmenter_turn(doc, reader, gray):
            doc._hw_turned_by_words = by_words
            return turn

        with (patch("heocr.handwriting_page.gate", side_effect=gate),
              patch("heocr.handwriting_page.reconsider", side_effect=reconsider),
              patch("heocr.handwriting_page.print_settles", return_value=False),
              patch("heocr.handwriting_page.segmenter_turn", side_effect=segmenter_turn),
              patch("heocr.pdf.reader._ocr_page_kept", side_effect=kept),
              patch("heocr.pdf.reader._ocr_page_print", side_effect=printed)):
            doc = heocr.extract(png(sideways_page()), handwriting=AUTO, check_numbers=False)
        return doc, turns

    def test_a_page_the_handwriting_routes_leave_is_read_again_in_the_turn(self):
        doc, turns = self.extract(60.0, 85.0)
        self.assertEqual((turns, [block.text for block in doc.blocks], len(doc.pages)), ([270], ["קריאה במצב ישר"], 1))
        self.assertIn("ocr_page_turned", doc.pages[0].flags)
        self.assertEqual(doc.pages[0].signals["hw_page_turn_degrees"], 270)
        self.assertFalse(doc.pages[0].signals["hw_page_auto"]["routed"])

    def test_a_doubtful_second_reading_does_not_replace_the_first(self):
        """A page of mostly wrong words is worse than a few scraps, however many letters it has."""
        for first, again in ((40.0, 74.0), (85.0, 40.0), (0.0, 59.0)):
            with self.subTest(first=first, again=again):
                doc, turns = self.extract(first, again, says="קריאה במצב ישר עם הרבה מילים")
                self.assertEqual((turns, [block.text for block in doc.blocks], len(doc.pages)), ([270], ["קריאה על הצד"], 1))
                self.assertNotIn("ocr_page_turned", doc.pages[0].flags)

    def test_a_turn_the_full_check_found_is_not_read_again(self):
        doc, turns = self.extract(60.0, 85.0, by_words=False)
        self.assertEqual((turns, [block.text for block in doc.blocks]), ([], ["קריאה על הצד"]))

    def test_the_first_reading_comes_back_when_the_second_says_less(self):
        doc, turns = self.extract(80.0, 85.0, says="קריאה")
        self.assertEqual((turns, [block.text for block in doc.blocks], len(doc.pages)), ([270], ["קריאה על הצד"], 1))
        self.assertNotIn("ocr_page_turned", doc.pages[0].flags)

    def test_no_second_reading_without_a_turn_or_once_a_handwriting_route_has_the_page(self):
        self.assertEqual(self.extract(60.0, 85.0, turn=0)[1], [])
        self.assertEqual(self.extract(60.0, 85.0, abstained=None)[1], [])
        self.assertEqual(self.extract(60.0, 85.0, routed=True)[1], [])


def guarded(segmenter, reader):
    return HandwritingPageReader(HandwritingPageConfig("kraken-own", mode="guarded", segmenter_model="/local/own.safetensors",
                                                       segmenter_sha256="c" * 64), segmenter=segmenter, reader=reader)


@patch("heocr.handwriting_page.can_be_handwriting", new=lambda crop: True)  # the strokes are placeholders
class PrintSettlesTest(unittest.TestCase):
    """A page is segmented to find its turn only when its print reading leaves a handwriting route open."""

    def turn(self, confidence, flags, abstained, *, competing=True):
        doc = heocr.Document("", 0, "png", "invented")
        segmenter = TurnSegmenter()
        doc.pages.append(Page(0, WIDTH, HEIGHT, "T5", "ocr", {"ocr_page_turn_degrees": 90} if flags else {}, {"status": "ocr"},
                              list(flags)))
        doc.blocks.append(Block("paragraph", "שורה מודפסת לדוגמה", page=0, ocr={"mean_confidence": confidence}))
        if competing:
            self.ruled = TurnSegmenter()
            doc._hw_page_auto = HandwritingPageReader(HandwritingPageConfig("ruled", mode="competing", rectify=True),
                                                      segmenter=self.ruled, reader=InkReader())
        degrees = _hw_page_turn(doc, (0, 0, 0), sideways_page(), abstained, competing, guarded(segmenter, InkReader()))
        return degrees, segmenter.calls

    def test_the_segmenter_is_not_called_when_print_rules_out_both_routes(self):
        for competing in (True, False):
            self.assertEqual(self.turn(92.0, ["ocr_page_turned"], False, competing=competing), (90, 0))  # print's turn stands
            self.assertEqual(self.turn(92.0, [], True, competing=competing), (0, 0))

    def test_a_weak_print_reading_is_still_checked(self):
        self.assertEqual(self.turn(20.0, ["ocr_page_turned"], False), (270, 2))
        self.assertEqual(self.turn(20.0, [], True), (270, 3))

    def test_a_page_one_route_may_still_take_is_checked(self):
        # Too sure for the manuscript route, not sure enough to keep the ruled one out.
        self.assertEqual(self.turn(60.0, [], True), (270, 3))
        self.assertEqual(self.turn(60.0, [], True, competing=False), (0, 0))
        self.assertEqual(self.turn(60.0, ["ocr_page_turned"], False), (270, 0))  # the ruled route checks print's turn itself,
        self.assertEqual(self.ruled.calls, 2)  # without the manuscript route's far slower segmenter
        self.assertEqual(self.turn(60.0, ["ocr_page_turned"], False, competing=False), (90, 0))

    def test_a_sideways_handwritten_page_is_still_turned_and_read(self):
        def printed(doc, index, page, w, h, kind, sig, text, fl, *args, **kwargs):
            doc.pages.append(Page(index, w, h, kind, "ocr", {**sig, "ocr_page_turn_degrees": 90}, {"status": "ocr"},
                                  fl + ["ocr_page_turned"]))
            doc.blocks.append(Block("paragraph", "קשקוש", page=index, ocr={"mean_confidence": 20.0}))
            return 90

        segmenter, reader = TurnSegmenter(), InkReader()
        with (patch("heocr.handwriting_page.load_segmenter", return_value=segmenter),
              patch("heocr.handwriting_page.load_line_reader", return_value=reader),
              patch("heocr.handwriting_page._gate_score", return_value=(3.0, 2.0)),
              patch("heocr.handwriting_page._contains_code", return_value=False),
              patch("heocr.pdf.reader._ocr_page_print", side_effect=printed)):
            doc = heocr.extract(png(sideways_page()), handwriting=guarded(None, None).config, check_numbers=False)
        (page,) = doc.pages
        self.assertTrue(page.signals["hw_page_auto"]["routed"])
        self.assertIn("hw_page_turned", page.flags)
        self.assertEqual(page.signals["hw_page_turn_degrees"], 270)  # print's turn left it upside down


@patch("heocr.handwriting_page.can_be_handwriting", new=lambda crop: True)  # the strokes are placeholders
class RuledRouteTurnTest(unittest.TestCase):
    """The default route for ruled answers, on a worksheet print turned."""

    def read(self, confidence):
        def printed(doc, index, page, w, h, kind, sig, text, fl, *args, **kwargs):
            doc.pages.append(Page(index, w, h, kind, "ocr", {**sig, "ocr_page_turn_degrees": 180}, {"status": "ocr"},
                                  fl + ["ocr_page_turned"]))
            doc.blocks.append(Block("paragraph", "הטקסט הרגיל", page=index, bbox=[20, 20, 200, 40], ocr={"mean_confidence": confidence}))
            return 180

        def read(crop, *, observe_ctc):
            observe_ctc(np.log([[.99, .01], [.01, .99]]))
            return "מילים בכתב יד", .97

        lines = [box_line(45, y, 375, y + 25) for y in (15, 55, 95, 135, 175)]
        with (patch("heocr.api.manuscript_config", return_value=None),
              patch("heocr.handwriting_page._contains_code", return_value=False),
              patch("heocr.handwriting_page.load_segmenter", return_value=FakeSegmenter(lines)),
              patch("heocr.handwriting_page.load_line_reader", return_value=Mock(read=read)),
              patch("heocr.pdf.reader._ocr_page_print", side_effect=printed)):
            return heocr.extract(png(orientation.turned(invented_page(), 180)), check_numbers=False,
                                 handwriting=HandwritingPageConfig("ruled", mode="competing"))

    def test_a_worksheet_print_turned_is_read_as_handwriting_and_its_boxes_are_the_stored_page_s(self):
        doc = self.read(40)
        (page,) = doc.pages
        self.assertTrue(page.signals["hw_page_auto"]["routed"], page.signals)
        self.assertIn("hw_page_turned", page.flags)
        self.assertEqual(doc.text.count("מילים בכתב יד"), 5)
        first = next(b for b in doc.blocks if b.lines).lines[0].bbox
        self.assertGreater(first[1], page.height / 2)  # the first line stands at the foot of the page as stored
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_printed_page_print_turned_stays_print(self):
        doc = self.read(92)
        self.assertEqual(doc.text.strip(), "הטקסט הרגיל")
        self.assertEqual(doc.pages[0].signals["hw_page_auto"]["veto"], "print")


class GuardedVetoTest(unittest.TestCase):
    def test_a_turned_print_reading_vetoes_only_a_reading_of_the_page_as_stored(self):
        for turned, veto in ((0, "print"), (270, None)):
            doc = heocr.Document("", 0, "png", "invented")
            doc.pages.append(Page(0, 100, 100, "T5", "ocr", {"hw_page_auto": {"gate": 3.0}}, {"status": "ocr"},
                                  ["ocr_page_turned"]))
            reader = HandwritingPageReader(HandwritingPageConfig("kraken-own", mode="guarded", segmenter_model="/local/own.safetensors", segmenter_sha256="c" * 64))
            reader.read = lambda doc, gray: ("hw_page_no_lines", [])
            doc._hw_page_auto = reader
            with (patch("heocr.handwriting_page.print_weak", return_value=(True, 40.0)),
                  patch("heocr.handwriting_page._guarded_print", return_value=False)):
                hp.reconsider(doc, Image.new("L", (100, 100), 255), 1.0, (0, 0, 0), ({}, []), 0,
                              **({"turned": turned} if turned else {}))
            self.assertEqual(doc.pages[0].signals["hw_page_auto"].get("veto"), veto)


if __name__ == "__main__":
    unittest.main()
