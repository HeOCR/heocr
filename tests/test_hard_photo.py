"""Pieces of a photo made straight and ready (heocr.ocr.hardphoto): drawn lines and a scripted reader; no Tesseract."""

import math
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

from heocr.ocr import hardphoto, pieces
from heocr.ocr.pieces import Piece
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrUnavailable, OcrWord


def line_of_letters(middle, lean=0.0, size=(1400, 300)):
    """A line of letter-like shapes 32 pixels high whose middle is ``middle(x)``: a bar on top, legs of its own, some with a foot."""
    page = Image.new("L", size, 240)
    draw = ImageDraw.Draw(page)
    for k, x in enumerate(range(110, size[0] - 130, 30)):
        y = middle(x + 10)
        at = lambda dx, dy: (x + dx - lean * dy, y + dy)  # noqa: E731
        draw.line([at(0, -16), at(20, -16)], fill=30, width=5)
        draw.line([at(18, -16), at(18, 16)], fill=30, width=4)
        if k % 3:
            draw.line([at(2, -16), at(2, 16)], fill=30, width=4)
        if k % 4 == 0:
            draw.line([at(0, 16), at(20, 16)], fill=30, width=4)
    return page


def spread(image):
    """How far up and down the top edge of the ink goes along a cut, in pixels."""
    dark = np.asarray(image) < 130
    columns = dark.any(0)
    return float(np.ptp(np.percentile(dark.argmax(0)[columns], [10, 90])))


class StraightTest(unittest.TestCase):
    PIECE = Piece((700, 150), 1220, 44, 0.0)

    def test_a_folded_line_is_made_level(self):
        page = line_of_letters(lambda x: 150 + 14 * abs((x - 100) % 600 - 300) / 300 - 7)
        cut, _ = pieces.cut(page, self.PIECE)
        level, back = hardphoto.straightened(page, self.PIECE)
        self.assertEqual(level.size, cut.size)
        self.assertGreater(spread(cut), 8)
        self.assertLess(spread(level), 4)
        x, y = back(level.width / 2, level.height / 2)  # the place on the page is the line's own middle there
        self.assertAlmostEqual(x, 700, delta=2)
        self.assertAlmostEqual(y, 150 + 14 * abs(600 % 600 - 300) / 300 - 7, delta=4)

    def test_a_level_line_and_a_short_piece_stay_as_they_were_cut(self):
        page = line_of_letters(lambda x: 150)
        for piece in (self.PIECE, Piece((700, 150), 120, 44, 0.0)):
            self.assertEqual(hardphoto.straightened(page, piece)[0].tobytes(), pieces.cut(page, piece)[0].tobytes())

    def test_a_piece_under_a_pixel_high_does_not_crash(self):
        page = Image.new("L", (31, 20), 200)
        for lean in (0.0, 0.3):
            level, _ = hardphoto.straightened(page, Piece((7.0, 13.4), 1.19, 0.2155, 0.0), lean=lean)
            self.assertGreaterEqual(min(level.size), 1)

    def test_an_empty_piece_is_no_trouble(self):
        blank = Image.new("L", (1400, 300), 240)
        self.assertEqual(hardphoto.straightened(blank, self.PIECE)[0].getextrema(), (240, 240))
        self.assertEqual(hardphoto.leans(blank, [self.PIECE] * 6), [0.0] * 6)
        for way in (hardphoto.sharp, hardphoto.softer, hardphoto.plain):
            self.assertEqual(way(blank, self.PIECE).size, blank.size)

    def test_leaning_letters_are_measured_and_stood_up(self):
        for lean in (-0.3, 0.0, 0.3):
            with self.subTest(lean=lean):
                page = Image.new("L", (1400, 1800), 240)
                for row in range(6):
                    page.paste(line_of_letters(lambda x: 150, lean), (0, 300 * row))
                found = [Piece((700, 150 + 300 * row), 1220, 44, 0.0) for row in range(6)]
                leans = hardphoto.leans(page, found)
                for got in leans:
                    self.assertAlmostEqual(got, lean, delta=0.06)
                stood = np.asarray(hardphoto.straightened(page, found[2], lean=leans[2])[0], float).mean(0)
                as_cut = np.asarray(pieces.cut(page, found[2])[0], float).mean(0)
                if lean:  # strokes that stand give sharper columns
                    self.assertGreater(np.abs(np.diff(stood)).sum(), 1.2 * np.abs(np.diff(as_cut)).sum())


class ReadyTest(unittest.TestCase):
    def test_a_shadow_over_the_piece_is_taken_out(self):
        page = np.asarray(line_of_letters(lambda x: 150), float).copy()
        page[:, 700:] *= 0.3
        cut, _ = pieces.cut(Image.fromarray(page.astype(np.uint8)), StraightTest.PIECE)
        for way in (hardphoto.sharp, hardphoto.softer, hardphoto.plain):
            with self.subTest(way=way.__name__):
                ready = np.asarray(way(cut, StraightTest.PIECE), float)
                left, right = ready[:, 100:500], ready[:, 800:1200]
                self.assertAlmostEqual(np.percentile(left, 85), np.percentile(right, 85), delta=25)
                self.assertLess(np.percentile(right, 3), 90)


class Scripted:
    """Reads every piece as its width says, as surely as ``sure(call, piece number)`` says; may fail from a call on."""

    def __init__(self, sure, fails_from=None):
        self.sure, self.fails_from, self.calls = sure, fails_from, []

    def recognize_batch(self, images, dpi, *, psm):
        if self.fails_from is not None and len(self.calls) >= self.fails_from:
            raise OcrUnavailable("made up")
        call = len(self.calls)
        self.calls.append(len(images))
        out = []
        for image in images:
            number = round((image.width - 300) / 100)
            sure = self.sure(call, number)
            text = f"קריאה{call}"
            out.append(OcrResult([OcrLine(text, [0, 0, *image.size], [sure], ("1", "1"), [OcrWord(text, [0, 0, *image.size], sure)])]))
        return out


class ReadTest(unittest.TestCase):
    FOUND = [Piece((700, 100 + 80 * k), 300 + 100 * k, 30, math.radians(0.0)) for k in range(5)]
    PAGE = Image.new("L", (1400, 600), 230)

    def read(self, engine, **options):
        return [(line.text, i) for line, i in hardphoto.read(engine, self.PAGE, self.FOUND, 300, **options)]

    def test_a_photo_that_reads_well_is_read_once(self):
        engine = Scripted(lambda call, number: 95.0)
        self.assertEqual(self.read(engine), [("קריאה0", i) for i in range(5)])
        self.assertEqual(engine.calls, [5])

    def test_a_doubtful_piece_is_read_again_and_the_surer_reading_stays(self):
        engine = Scripted(lambda call, number: {0: {1: 65.0, 3: 75.0}.get(number, 99.0), 1: {1: 90.0, 3: 50.0}.get(number, 0.0)}[call])
        self.assertEqual([text for text, _ in self.read(engine)], ["קריאה0", "קריאה1", "קריאה0", "קריאה0", "קריאה0"])
        self.assertEqual(engine.calls, [5, 2])

    def test_the_second_reading_leaves_the_letters_leaning_as_they_are(self):
        cuts = []

        def straightened(gray, piece, near=False, paper=255, rounds=2, lean=0.0):
            cuts.append(lean)
            return pieces.cut(gray, piece, near, paper)

        engine = Scripted(lambda call, number: 60.0 if call == 0 and number == 1 else 99.0)
        with mock.patch.object(hardphoto, "leans", return_value=[0.3] * 5), mock.patch.object(hardphoto, "straightened", straightened):
            lines = self.read(engine)
        self.assertEqual(cuts, [0.3] * 5 + [0.0])
        self.assertEqual([text for text, _ in lines], ["קריאה0", "קריאה1", "קריאה0", "קריאה0", "קריאה0"])

    def test_a_photo_that_reads_badly_takes_the_preparation_that_suits_it(self):
        engine = Scripted(lambda call, number: {0: 50.0, 1: 60.0, 2: 88.0, 3: 55.0}[call])
        self.assertEqual([text for text, _ in self.read(engine)], ["קריאה2"] * 5)
        self.assertEqual(engine.calls, [5, 5, 5, 5])

    def test_the_soft_trial_already_read_the_level_lines(self):
        # One soft reading wins for its line, though the page keeps the sharp preparation.
        engine = Scripted(lambda call, i: (60, 90 if i == 2 else 40, 30, 35, 95)[call])
        with mock.patch.object(hardphoto, "leans", return_value=[0, 0, 0, 0.2, 0]):
            self.assertEqual([text for text, _ in self.read(engine)], ["קריאה0", "קריאה0", "קריאה1", "קריאה4", "קריאה0"])
        self.assertEqual(engine.calls, [5, 5, 5, 5, 1])

    def test_a_new_page_preparation_reuses_the_original_sharp_readings(self):
        engine = Scripted(lambda call, i: (75 if i == 2 else 45, 55, 70, 60, 90)[call])
        self.assertEqual([text for text, _ in self.read(engine)], ["קריאה2", "קריאה2", "קריאה0", "קריאה2", "קריאה2"])
        self.assertEqual(engine.calls, [5, 5, 5, 5])

    def test_an_absent_soft_reading_is_retried_even_without_lean(self):
        engine = Scripted(lambda call, i: (60, 40, 35, 30, 95)[call])
        original = pieces.read

        def missing(*args, **kwargs):
            lines = original(*args, **kwargs)
            return lines[:-1] if len(engine.calls) == 2 else lines  # the shortest piece comes last in the trial

        with mock.patch.object(pieces, "read", missing):
            self.assertEqual([text for text, _ in self.read(engine)], ["קריאה4"] + ["קריאה0"] * 4)
        self.assertEqual(engine.calls, [5, 5, 5, 5, 1])

    def test_the_first_reading_stands_without_time_or_when_another_fails(self):
        engine = Scripted(lambda call, number: 50.0)
        self.assertEqual(self.read(engine, more=lambda: False), [("קריאה0", i) for i in range(5)])
        self.assertEqual(engine.calls, [5])
        self.assertEqual(self.read(Scripted(lambda call, number: 50.0, fails_from=1)), [("קריאה0", i) for i in range(5)])
        with self.assertRaises(OcrUnavailable):  # the caller then reads the page the ordinary way
            self.read(Scripted(lambda call, number: 50.0, fails_from=0))


if __name__ == "__main__":
    unittest.main()
