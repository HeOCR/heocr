"""A photographed page read piece by piece (heocr.ocr.pieces): made-up probability maps, drawn pages and a scripted reader; no
detector file, no Tesseract, invented text only."""

import hashlib
import math
import random
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

import heocr
from heocr import models
from heocr.contract import Block
from heocr.ocr import flatsheet, pieces, wayup
from heocr.ocr.crnn import LineReading
from heocr.ocr.pieces import Piece
from heocr.ocr.regions import is_photo
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrUnavailable, OcrWord
from heocr.pdf import reader


def shadow(image: Image.Image) -> Image.Image:
    """The page as a camera sees it: lighter on one side."""
    return Image.composite(image, Image.new("L", image.size, 60), Image.linear_gradient("L").resize(image.size).point(lambda v: 130 + v // 2))


class FindTest(unittest.TestCase):
    def test_level_and_tilted_bars_come_back_with_their_place_and_angle(self):
        found = np.zeros((400, 600), np.float32)
        found[50:58, 100:400] = 0.9
        rows, columns = np.mgrid[:400, :600]
        tilt = math.radians(4)
        found[(np.abs((rows - 200) * math.cos(tilt) - (columns - 300) * math.sin(tilt)) <= 4) & (np.abs(columns - 300) < 150)] = 0.9
        found[300:340, 20:22] = 0.9  # thinner than any text
        found[350:358, 100:200] = 0.4  # text by its pixels, not by their average
        level, tilted = sorted(pieces.pieces_in(found, (2.0, 2.0)), key=lambda p: p.centre[1])
        self.assertAlmostEqual(level.centre[0], 499, delta=3)
        self.assertAlmostEqual(level.centre[1], 107, delta=3)
        self.assertAlmostEqual(level.angle, 0, delta=0.005)
        self.assertGreater(level.height, 24)  # grown from the 16 pixels of the bar
        self.assertLess(level.height, 44)
        self.assertAlmostEqual(tilted.angle, tilt, delta=0.01)

    def test_an_empty_map_has_no_pieces(self):
        self.assertEqual(pieces.pieces_in(np.zeros((64, 64), np.float32)), [])

    def test_text_on_its_side_is_not_upright(self):
        self.assertTrue(pieces.upright([Piece((0, 0), 300, 20, 0.0)]))
        self.assertFalse(pieces.upright([Piece((0, 0), 20, 300, 0.0), Piece((50, 0), 20, 300, 0.0), Piece((90, 0), 100, 20, 0.0)]))

    def test_a_table_of_single_digits_stands(self):
        """A digit alone in its cell is taller than wide, and there can be more of them than words."""
        page = [(40, 88), (38, 90), (44, 86), (42, 91)] * 6 + [(130, 94), (105, 90), (140, 92), (118, 95)] * 4 + [(450, 100), (172, 93)]
        self.assertTrue(pieces.upright([Piece((0, 0), w, h, 0.0) for w, h in page]))
        self.assertFalse(pieces.clearly_level([Piece((0, 0), w, h, 0.0) for w, h in page], 1000))  # only its sizes tell
        self.assertFalse(pieces.upright([Piece((0, 0), h, w, 0.0) for w, h in page]))


class CutTest(unittest.TestCase):
    def test_a_bent_line_is_cut_out_straight_and_alone(self):
        page = Image.new("L", (900, 300), 255)
        draw = ImageDraw.Draw(page)
        found = np.zeros((300, 900), np.float32)
        for x in range(100, 800):
            middle = 150 + 25 * ((x - 450) / 350) ** 2
            for shift in (0, 40):  # a second line 40 pixels below, which a straight rectangle over the first would take in
                draw.line((x, middle + shift - 8, x, middle + shift + 8), fill=0)
            found[int(middle) - 4:int(middle) + 5, x] = 0.9
        (piece,) = pieces.pieces_in(found)
        self.assertLess(piece.height, 36)
        image, back = pieces.cut(page, piece)
        dark = np.asarray(image) < 128
        inked = dark[:, 40:-40]
        self.assertGreater(inked[image.height // 2].mean(), 0.99)  # the line runs along the middle
        self.assertLess(inked[[0, -1]].mean(), 0.05)  # its neighbour is not in the picture
        x, y = back(image.width / 2, image.height / 2)
        self.assertAlmostEqual(x, 450, delta=4)
        self.assertAlmostEqual(y, 150, delta=3)

    def test_outside_the_page_is_paper(self):
        image, _ = pieces.cut(Image.new("L", (100, 100), 10), Piece((5, 5), 60, 20, 0.0), paper=200)
        self.assertEqual(image.getpixel((0, 0)), 200)

    def test_room_below_shows_what_hangs_under_the_letters(self):
        page = Image.new("L", (400, 200), 255)
        ImageDraw.Draw(page).rectangle((150, 116, 250, 119), fill=0)  # vowel marks under a line whose box ends at 110
        for name, piece in (("level", Piece((200, 90), 200, 40, 0.0)), ("bent", Piece((200, 90), 200, 40, 0.0, (0.0, 0.0, 0.0)))):
            with self.subTest(name):
                plain, back = pieces.cut(page, piece)
                roomy, back_roomy = pieces.cut(page, piece, below=0.3)
                self.assertEqual(roomy.size, (plain.width, plain.height + 12))
                self.assertEqual(roomy.crop((0, 0, *plain.size)).tobytes(), plain.tobytes())  # the rest stays as it was
                self.assertEqual(back(5, 7), back_roomy(5, 7))
                self.assertGreater(np.asarray(plain).min(), 128)
                self.assertLess(np.asarray(roomy).min(), 128)

    def test_an_edge_that_goes_through_ink_is_told_from_one_beside_it(self):
        piece = Piece((200, 90), 200, 40, 0.0)  # its own cut ends at 114
        for name, (top, bottom), through in (("a mark that goes on", (106, 120), True), ("one that ends at the edge", (106, 113), False),
                                             ("one wholly below", (117, 122), False), ("nothing", (0, 0), False)):
            page = Image.new("L", (400, 200), 255)
            ImageDraw.Draw(page).rectangle((120, 75, 280, 100), fill=0)
            if bottom:
                ImageDraw.Draw(page).rectangle((150, top, 154, bottom), fill=0)
            with self.subTest(name):
                own, roomy = pieces.cut(page, piece)[0], pieces.cut(page, piece, below=pieces.POINTED_BELOW)[0]
                self.assertIs(pieces.cut_through(roomy, own.height, piece), through)


def boxes(*rows):
    return [[x0, y, x1, y + 20, name] for y, row in rows for x0, x1, name in row]


class CutApartTest(unittest.TestCase):
    """Two columns that stand close, where the detector joined a line of the one to the line beside it in the other."""

    def page(self, joined=(), rule=True, wide=()):
        image, found = Image.new("L", (1400, 1400), 240), []
        pen = ImageDraw.Draw(image)
        for row in range(20):
            y = 100 + 50 * row
            for x0, x1 in ((720, 1300), (100, 680)):
                for x in range(x0, x1 - 20, 60):
                    pen.rectangle((x, y - 12, x + 44, y + 12), fill=30)
            if row in wide:  # a line of its own over both columns
                pen.rectangle((100, y - 12, 1300, y + 12), fill=30)
            found += ([Piece((700, y), 1220, 34, 0.0)] if row in (*joined, *wide) else
                      [Piece((1010, y), 600, 34, 0.0), Piece((390, y), 600, 34, 0.0)])
        if rule:
            pen.line((700, 80, 700, 1080), fill=30, width=3)
        return image, found

    def test_a_joined_line_is_cut_where_the_columns_meet(self):
        for rule in (True, False):
            with self.subTest(rule=rule):
                image, found = self.page(joined=(4, 9, 10), rule=rule)
                cut = pieces.cut_apart(image, found)
                self.assertEqual(len(cut), 40)
                for piece in cut:
                    x0, _, x1, _ = piece.bbox()
                    self.assertTrue(x1 < 725 or x0 > 675, (x0, x1))

    def test_a_line_over_both_columns_stays_whole(self):
        image, found = self.page(wide=(6,))
        self.assertIs(next(p for p in pieces.cut_apart(image, found) if p.width > 1000), found[12])

    def test_a_page_in_one_column_is_left_alone(self):
        image = Image.new("L", (1400, 1400), 240)
        found = [Piece((700, 100 + 50 * row), 1200, 34, 0.0) for row in range(24)]
        self.assertEqual(pieces.cut_apart(image, found), found)


class CurledSheetTest(unittest.TestCase):
    """A table on a sheet that curls: its rows rise steeply at one side of the page only."""

    @staticmethod
    def rise(x, y):
        """How far down the page a place has moved, and the slope of a row there."""
        across, strength = (x - 100) / 1200, 1.0 - 0.5 * y / 1500
        return -260 * strength * across ** 4, -260 * strength * 4 * across ** 3 / 1200

    def table(self, rows=26, rise=None):
        found, rise = [], rise or self.rise
        for row in range(rows):
            for x, width in ((1200, 170), (900, 150), (600, 150), (250, 200)):
                y = 420 + 40 * row
                moved, slope = rise(x, y)
                found.append(Piece((x, y + moved), width, 26, math.atan(slope)))
        return found

    def test_the_rows_stand_level(self):
        found = self.table()
        level = pieces.Level(found)
        self.assertGreater(len(level._tilt), 3)
        for row in range(26):
            middles = [(box[1] + box[3]) / 2 for box in level.boxes[4 * row:4 * row + 4]]
            self.assertLess(max(middles) - min(middles), 13)

    def test_a_flat_sheet_stays_as_it_was(self):
        level = pieces.Level(self.table(rise=lambda x, y: (0.05 * (x - 700), 0.05)))
        self.assertEqual(len(level._tilt), 3)

    def test_a_slope_that_would_press_lines_together_is_refused(self):
        with mock.patch.object(pieces, "_pressed", side_effect=lambda boxes, calls=[0]: calls.__setitem__(0, calls[0] + 1) or (0 if calls[0] % 2 == 0 else 50)):
            self.assertEqual(len(pieces.Level(self.table())._tilt), 3)
        stacked = [[0, 0, 100, 20], [10, 4, 90, 24], [0, 60, 100, 80], [200, 2, 300, 22]]
        self.assertEqual(pieces._pressed(stacked), 1)


class ManyColumnsTest(unittest.TestCase):
    """Lines joined over the space between columns on a sheet seen at an angle, whose columns lean otherwise at its two sides."""

    def page(self, columns, joined, near=1.0, heading=()):
        """``columns`` by where they begin and end at the bottom of the sheet; its top is ``near`` times as wide."""
        image, found = Image.new("L", (1400, 1500), 240), []
        pen = ImageDraw.Draw(image)
        for row in range(24):
            y = 100 + 55 * row
            at = [[300 + (x - 300) * (near + (1 - near) * row / 23) for x in column] for column in columns]
            for x0, x1 in at:
                step = (x1 - x0 + 14) / 8
                for k in range(8):
                    pen.rectangle((x0 + k * step, y - 11, x0 + (k + 1) * step - 14, y + 11), fill=30)
            spans, over = [], {first: last for first, last in joined.get(row, ())}
            k = 0
            while k < len(at):
                last = over.get(k, k)
                spans.append((at[k][0], at[last][1]))
                k = last + 1
            found += [Piece(((x0 + x1) / 2, y), x1 - x0 + 10, 32, 0.0) for x0, x1 in spans]
        return image, found

    def count(self, cut, columns, near):
        """How many pieces lie in one column each."""
        alone = 0
        for piece in cut:
            row = (piece.centre[1] - 100) / 55
            at = [[300 + (x - 300) * (near + (1 - near) * row / 23) for x in column] for column in columns]
            x0, _, x1, _ = piece.bbox()
            alone += sum(x0 > a - 34 and x1 < b + 34 for a, b in at) == 1
        return alone

    def test_two_columns_seen_at_an_angle(self):
        columns = [(60, 620), (680, 1340)]
        image, found = self.page(columns, {5: [(0, 1)], 12: [(0, 1)], 18: [(0, 1)]}, near=0.6)
        self.assertEqual(len(found), 45)
        cut = pieces.cut_apart(image, found)
        self.assertEqual((len(cut), self.count(cut, columns, 0.6)), (48, 48))

    def test_three_columns_joined_in_twos_and_all_together(self):
        columns = [(60, 440), (490, 870), (920, 1300)]
        for near in (1.0, 0.8):
            with self.subTest(near=near):
                image, found = self.page(columns, {4: [(0, 1)], 9: [(1, 2)], 13: [(0, 2)], 19: [(0, 1)]}, near=near)
                cut = pieces.cut_apart(image, found)
                self.assertEqual((len(cut), self.count(cut, columns, near)), (72, 72))

    def test_formulas_that_end_at_one_place_make_no_column(self):
        # One wide column, some of whose lines the detector left in pieces that all end at the same place.
        image, found = Image.new("L", (1800, 1500), 240), []
        pen = ImageDraw.Draw(image)
        for row in range(24):
            y = 100 + 55 * row
            for x in range(80, 1680, 80):
                pen.rectangle((x, y - 11, x + 62, y + 11), fill=30)
            found += [Piece((880, y), 1610, 32, 0.0)] if row % 3 == 0 else [Piece((x + 191, y), 390, 32, 0.0) for x in (80, 480, 880, 1280)]
        self.assertEqual(pieces._cut_beside(image, found), found)

    def test_a_line_of_one_column_is_never_cut(self):
        image, found = self.page([(60, 620), (680, 1340)], {}, near=0.6)
        self.assertEqual(pieces.cut_apart(image, found), found)


class StripTest(unittest.TestCase):
    """Two columns with hardly more than a word's space between them, where the detector joined every line across both."""

    def page(self, gap=16, angle=0.0, letters=0):
        """Lines of words of changing widths; with ``letters``, of letters that all have this width."""
        image, found, random = Image.new("L", (1500, 1500), 240), [], np.random.default_rng(3)
        pen = ImageDraw.Draw(image)
        for row in range(22):
            y, columns = 100 + 50 * row, ((100, 700 - gap // 2), (700 + gap // 2, 1300)) if gap else ((100, 1300),)
            for left, right in columns:
                x = left
                while x < right:
                    end = min(right, x + (letters or int(random.integers(30, 130))))
                    if right - end < 30:
                        end = right
                    corners = [(a, b - 12 if up else b + 12) for a, b, up in ((x, y, 1), (end, y, 1), (end, y, 0), (x, y, 0))]
                    pen.polygon([(700 + (u - 700) * math.cos(angle) - (v - 700) * math.sin(angle), 700 + (u - 700) * math.sin(angle) + (v - 700) * math.cos(angle))
                                 for u, v in corners], fill=30)
                    x = end + 14
            centre = 700 - (y - 700) * math.sin(angle), 700 + (y - 700) * math.cos(angle)
            found.append(Piece(centre, 1210, 34, angle))
        return image, found

    def test_every_line_is_cut_at_the_strip_also_on_a_tilted_page(self):
        for angle in (0.0, 0.009, -0.009):
            with self.subTest(angle=angle):
                image, found = self.page(angle=angle)
                cut = pieces.cut_apart(image, found)
                self.assertEqual(len(cut), 44)
                for piece in cut:
                    self.assertAlmostEqual(piece.width, 605, delta=12)

    def test_the_spaces_between_words_are_no_strip(self):
        image, found = self.page(gap=0)
        self.assertEqual(pieces.cut_apart(image, found), found)

    def test_letters_of_one_width_stand_in_a_grid_and_are_no_columns(self):
        image, found = self.page(gap=0, letters=26)
        self.assertEqual(pieces.cut_apart(image, found), found)

    def test_a_few_lines_are_not_enough(self):
        image, found = self.page()
        self.assertEqual(pieces.cut_apart(image, found[:pieces.STRIP_LINES - 1]), found[:pieces.STRIP_LINES - 1])


class RuleTest(unittest.TestCase):
    """Two columns with a printed rule between them, where the detector joined every line across both: no bare strip there."""

    def page(self, rule=(80, 1220)):
        image, found = StripTest().page(gap=40)
        if rule:
            ImageDraw.Draw(image).line([(700, rule[0]), (700, rule[1])], fill=20, width=3)
        return image, found

    def test_every_line_is_cut_at_the_rule(self):
        image, found = self.page()
        cut = pieces._cut_at_rule(image, found)
        self.assertEqual(len(cut), 2 * len(found))
        for piece in cut:
            self.assertLess(abs(piece.centre[0] - 700), 700)
            self.assertFalse(piece.bbox()[0] < 700 < piece.bbox()[2])

    def test_a_double_rule_leaves_no_piece_between_its_strokes(self):
        """Two thin strokes, closer than twice the space kept from a rule: the stretch between them is no piece, not even one of no
        width or less, which the reader would read as a line."""
        for strokes in ((693, 707), (692, 708)):
            with self.subTest(strokes=strokes):
                image, found = self.page(rule=None)
                for x in strokes:
                    ImageDraw.Draw(image).line([(x, 80), (x, 1220)], fill=20, width=1)
                cut = pieces._cut_at_rule(image, found)
                self.assertEqual(len(cut), 2 * len(found))
                for piece in cut:
                    self.assertGreater(piece.width, pieces.COLUMN_WIDTH * piece.height)
                    self.assertFalse(piece.bbox()[0] < 700 < piece.bbox()[2])

    def test_no_rule_or_a_short_one_cuts_nothing(self):
        for rule in (None, (80, 500)):
            with self.subTest(rule=rule):
                image, found = self.page(rule)
                self.assertEqual(pieces._cut_at_rule(image, found), found)


class OrderTest(unittest.TestCase):
    def test_the_place_where_most_lines_end(self):
        for ends, reach, place in (([1], 0, 1), ([1, 5, 6, 7, 20], 1, 6), ([1, 2, 8, 9], 1, 1), ([3, 3, 3, 4, 9, 10, 10.5, 11], 1, 3), ([0, 4, 4, 4], 0, 4)):
            with self.subTest(ends=ends):
                self.assertEqual(pieces._most_near(ends, reach), place)
                self.assertEqual(place, max(ends, key=lambda x: sum(abs(x - other) <= reach for other in ends)))

    def test_a_place_to_cut_at_does_not_look_at_the_same_lines_again(self):
        """A newspaper page has hundreds of places to cut at, and took minutes."""
        boxes = [[1000 * (1 - c), 40 * k, 1000 * (1 - c) + 900 + k % 3, 40 * k + 30, (c, k)] for c in range(2) for k in range(30)]
        seen, running = [], pieces._running

        def looked(side, height, depth=0):
            if not depth:
                seen.append(tuple(box[4] for box in side))
            return running(side, height, depth)

        with mock.patch.object(pieces, "_running", looked):
            (block, other) = pieces._blocks(boxes, 30, 12 - 1)
        self.assertEqual([len(block), len(other)], [30, 30])
        self.assertEqual(len(seen), len(set(seen)))

    @staticmethod
    def every_cut(boxes, height, depth=0):
        """``pieces._blocks`` written plainly: at each place to cut at, every box is looked at again for each stretch between two
        crossing lines. Slow, and the measure for the search that goes from place to place."""
        middle, best = lambda b: (b[1] + b[3]) / 2, None
        if len(boxes) >= 2 * pieces.COLUMN_ROWS and depth < 12:
            usual = 1.2 * sorted(b[2] - b[0] for b in boxes)[3 * len(boxes) // 4]
            for half, least in ((height / 2, pieces.COLUMN_ROWS), (-pieces.CLOSE_OVER * height, pieces.CLOSE_ROWS)):
                found, best = best, None
                for x in sorted({b[2] + half for b in boxes} | {b[0] - half for b in boxes}):
                    touching = [b for b in boxes if b[0] < x + half - 1e-6 and b[2] > x - half + 1e-6]
                    out = pieces.OUT if half > 0 and len(touching) <= pieces.TOUCHING * len(boxes) else 0.0 if half > 0 else pieces.CLOSE_OUT
                    crossing = sorted(middle(b) for b in (touching if half > 0 else boxes)
                                      if min(x - b[0], b[2] - x) > max(-half, out * (b[2] - b[0])) or half > 0 and (not out or b[2] - b[0] > usual))
                    cuts = [-math.inf, *crossing, math.inf]
                    for low, high in zip(cuts, cuts[1:]):
                        between = [b for b in boxes if low < middle(b) < high]
                        right, left = [b for b in between if b[0] + b[2] >= 2 * x], [b for b in between if b[0] + b[2] < 2 * x]
                        size = min(len(right), len(left)), len(between)
                        if out and half > 0 and len(crossing) < len(touching) and not (pieces._filled(right, height) and pieces._filled(left, height)):
                            continue
                        if (size[0] >= least and (best is None or size > best[0]) and pieces._running(right, height) and pieces._running(left, height)
                                and not pieces._over_gap(right, left, height)
                                and (half > 0 or size[0] >= (found[0][0] * (1 if abs(x - found[5]) <= pieces.SAME_GAP * height else pieces.CLOSE_MORE) if found else 0)
                                     and pieces._straight(right, left, height, x))):
                            best = size, low, high, right, left, x
                best = best or found
            for x in pieces._gutters(boxes, height) if best is None else ():
                cuts = [-math.inf, *sorted(middle(b) for b in boxes if b[0] < x < b[2]), math.inf]
                for low, high in zip(cuts, cuts[1:]):
                    between = [b for b in boxes if low < middle(b) < high]
                    right, left = [b for b in between if b[0] >= x], [b for b in between if b[2] <= x]
                    size = min(len(right), len(left)), len(between)
                    if (best is None or size > best[0]) and pieces._beside(right, left, height):
                        best = size, low, high, right, left, x
        if best is None:
            return [pieces._rows(boxes)] if boxes else []
        _, low, high, right, left, _ = best
        parts = [b for b in boxes if middle(b) <= low], right, left, [b for b in boxes if middle(b) >= high]
        return [block for part in parts for block in OrderTest.every_cut(part, height, depth + 1)]

    @staticmethod
    def hard_page(rnd):
        """Columns far apart, close or overlapping, with short, missing, uneven and torn lines, and headings and strays over them."""
        count, rows, width, gap = rnd.randint(2, 4), rnd.randint(5, 14), rnd.choice((200, 300, 420)), rnd.choice((-8, -3, 0, 6, 14, 18, 30, 60))
        shake, missing, out = rnd.choice((0, 0, 2, 4)), rnd.choice((0, 0, 0, 0.2)), []

        def add(x0, y0, x1):
            out.append([x0 + rnd.uniform(-shake, shake), y0 + rnd.uniform(-shake, shake), x1 + rnd.uniform(-shake, shake), y0 + 30])

        for column in range(count):
            right, down = column * (width + gap) + width, rnd.choice((0, 0, 7, 15))
            for row in range(rows):
                if rnd.random() < missing:
                    continue
                left = right - width + rnd.choice((0, 0, 0, rnd.uniform(0, 0.8 * width)))
                if rnd.random() < 0.12:  # one line that the detector found in two pieces
                    torn = (left + right) / 2
                    add(left, down + 40 * row, torn)
                    add(torn + rnd.choice((2, 10, 40)), down + 40 * row, right)
                else:
                    add(left, down + 40 * row, right)
        for _ in range(rnd.choice((0, 0, 0, 1, 3))):
            left = rnd.uniform(0, 0.8 * count * width)
            add(left, rnd.choice((40 * rnd.randrange(rows), rnd.uniform(-60, 40 * rows))), left + rnd.uniform(20, count * width))
        rnd.shuffle(out)
        return [[*box, name] for name, box in enumerate(out)]

    def test_the_search_from_place_to_place_cuts_where_looking_at_every_box_does(self):
        rnd, cut = random.Random(913), 0
        for page in range(150):
            boxes, height = self.hard_page(rnd), rnd.choice((30, 30, 24.5, 0))
            with self.subTest(page=page):
                names = [[[[box[4] for box in row] for row in block] for block in found]
                         for found in (pieces._blocks(boxes, height, 0), self.every_cut(boxes, height))]
                self.assertEqual(*names)
                cut += len(names[0]) > 1
        self.assertGreater(cut, 30)  # the pages are hard, and still many of them have columns

    def test_the_sweep_gives_each_place_the_boxes_there(self):
        rnd = random.Random(7)
        for page in range(40):
            boxes = self.hard_page(rnd)
            down = sorted(range(len(boxes)), key=lambda i: boxes[i][1] + boxes[i][3])
            for reach, slack in ((15, 1e-6), (0.0, 0.0)):
                places = sorted({b[2] + reach for b in boxes} | {b[0] - reach for b in boxes})
                for x, touching, on_left in pieces._sweep(boxes, down, places, reach, slack):
                    self.assertEqual(touching, {i for i, b in enumerate(boxes) if b[0] < x + reach - slack and b[2] > x - reach + slack})
                    self.assertEqual(list(on_left), [boxes[i][0] + boxes[i][2] < 2 * x for i in down])

    def names(self, found, rtl=True):
        return ["".join(str(item) + " " for row in block for item in row).strip() for block in pieces.in_order(found, rtl)]

    def test_columns_of_running_text_are_read_one_after_the_other(self):
        two = boxes(*[(40 * k, [(520, 980, f"r{k}"), (0, 460, f"l{k}")]) for k in range(6)])
        self.assertEqual(" ".join(self.names(two)), "r0 r1 r2 r3 r4 r5 l0 l1 l2 l3 l4 l5")
        self.assertEqual(" ".join(self.names(two, rtl=False)), "l0 l1 l2 l3 l4 l5 r0 r1 r2 r3 r4 r5")

    def columns(self, count, rows=8, width=400, gap=60, lean=0.0):
        """Columns of running text, named from the right: a0 a1 ... b0 b1 ...; ``lean`` moves each row sideways."""
        out = []
        for row in range(rows):
            y = 40 * row
            line = [(x + lean * y, x + lean * y + width - (90 if row == rows - 1 else 0), f"{'abcdef'[count - 1 - k]}{row}")
                    for k in range(count) for x in [k * (width + gap)]]
            out.append((y, line))
        return boxes(*out), " ".join(f"{'abcdef'[k]}{row}" for k in range(count) for row in range(rows))

    def test_three_and_four_columns_are_told_apart(self):
        for count in (2, 3, 4):
            with self.subTest(columns=count):
                found, want = self.columns(count)
                self.assertEqual(" ".join(self.names(found)), want)

    def test_an_open_book_gives_its_right_page_first(self):
        right, _ = self.columns(2)
        left = [[b[0] - 1100, b[1], b[2] - 1100, b[3], b[4].upper()] for b in right]
        heads = boxes((-80, [(300, 500, "head"), (-800, -600, "HEAD")]))
        read = " ".join(self.names(heads + right + left)).split()
        body = [name for name in read if name.lower() != "head"]
        self.assertEqual(body, [f"{c}{k}" for c in "abAB" for k in range(8)])

    def test_columns_that_lean_are_told_apart(self):
        found, want = self.columns(2, rows=20, gap=40, lean=0.12)
        pieces_ = [Piece(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), b[2] - b[0], 20, 0.0) for b in found]
        lean = pieces.Level(pieces_).lean
        self.assertAlmostEqual(lean, -0.12, delta=0.02)
        self.assertEqual(" ".join(item for block in pieces.in_order(found, True, lean) for row in block for item in row), want)

    def test_columns_that_nearly_touch_are_told_apart(self):
        """As in a periodical, with a thin rule between them; the detector's boxes are larger than the text."""
        for gap in (8, 0, -12):
            with self.subTest(gap=gap):
                found, want = self.columns(2, rows=20, gap=gap)
                self.assertEqual(" ".join(self.names(found)), want)

    def test_short_last_lines_do_not_hide_close_columns(self):
        rows = []
        for k in range(24):
            left = 520 if k % 8 else 800  # every eighth line of the right column is a short last one: a wide space beside it
            rows.append((40 * k, [(left, 980, f"r{k}"), (0, 512, f"l{k}")]))
        self.assertEqual(" ".join(self.names(boxes(*rows))), " ".join(f"r{k}" for k in range(24)) + " " + " ".join(f"l{k}" for k in range(24)))

    def test_a_line_that_takes_in_a_bit_of_the_other_column_stays_in_its_own(self):
        rows = [(40 * k, [(520, 980, f"r{k}"), (0, 560 if k in (5, 11) else 512, f"l{k}")]) for k in range(16)]
        self.assertEqual(" ".join(self.names(boxes(*rows))), " ".join(f"r{k}" for k in range(16)) + " " + " ".join(f"l{k}" for k in range(16)))

    def test_two_articles_one_above_the_other_are_read_one_after_the_other(self):
        """A short heading stands over the columns of the second, close below the first: the page is not cut beside it."""
        def article(name, top):
            return [(top + 30 * k, [(504, 980, f"{name}r{k}"), (0, 497, f"{name}l{k}")]) for k in range(12)]

        rows = [*article("a", 0), (368, [(450, 552, "heading")]), *article("b", 410)]
        self.assertEqual(" ".join(self.names(boxes(*rows))), " ".join(
            [f"a{side}{k}" for side in "rl" for k in range(12)] + ["heading"] + [f"b{side}{k}" for side in "rl" for k in range(12)]))

    def test_lines_taken_apart_at_changing_places_are_no_columns(self):
        rows = [(40 * k, [(400 + 37 * (k * 5 % 9), 980, f"a{k}"), (0, 392 + 37 * (k * 5 % 9), f"b{k}")]) for k in range(16)]
        self.assertEqual(" ".join(self.names(boxes(*rows))), " ".join(f"a{k} b{k}" for k in range(16)))

    def test_a_wide_table_is_never_taken_for_columns(self):
        for count, width in ((4, 120), (6, 120), (4, 155)):  # lines are 20 high: no column of text is this narrow
            with self.subTest(columns=count, width=width):
                found, _ = self.columns(count, rows=15, width=width, gap=80)
                want = " ".join(f"{'abcdef'[k]}{row}" for row in range(15) for k in range(count))
                for lean in (0.0, 0.1, -0.1):
                    self.assertEqual(" ".join(item for block in pieces.in_order(found, True, lean) for row in block for item in row), want)

    def test_a_narrow_side_column_is_read_on_its_own(self):
        # A CV: a list of short lines beside a wide column. Their lines stand at heights of their own; a table's rows do not.
        side = boxes(*[(26 * k, [(700 - 40 * (k % 3), 800, f"s{k}")]) for k in range(9)])
        wide = boxes(*[(37 * k, [(160 + 60 * (k % 2), 560, f"w{k}")]) for k in range(7)])
        want = " ".join([*(f"s{k}" for k in range(9)), *(f"w{k}" for k in range(7))])
        self.assertEqual(" ".join(self.names(side + wide)), want)
        rows = boxes(*[(37 * k, [(700 - 40 * (k % 3), 800, f"s{k}"), (160 + 60 * (k % 2), 560, f"w{k}")]) for k in range(9)])
        for shift in (0, 12):  # a table, also when a curled sheet moves one side down
            moved = [[b[0], b[1] + shift * (b[4][0] == "w"), b[2], b[3] + shift * (b[4][0] == "w"), b[4]] for b in rows]
            self.assertIn(" ".join(f"s{k} w{k}" for k in range(9)) if not shift else "s0", " ".join(self.names(moved)))
            self.assertNotEqual(" ".join(self.names(moved)).split()[:3], ["s0", "s1", "s2"])

    def test_columns_cut_across_by_a_fold_are_put_together(self):
        # Two columns on a sheet with two folds: the strip between them moves sideways, so that no straight one is free.
        found, want = self.columns(2, rows=24, gap=40)
        bent = [[b[0] + 60 * (b[1] // 320 % 2), b[1], b[2] + 60 * (b[1] // 320 % 2), b[3], b[4]] for b in found]
        self.assertEqual(" ".join(self.names(bent)), want)
        # A heading between two parts of the page is a reason to read them one after the other.
        parts = [[b[0], b[1] + 120 * (b[1] >= 320), b[2], b[3] + 120 * (b[1] >= 320), b[4]] for b in self.columns(2, rows=16)[0]]
        read = " ".join(self.names(boxes((370, [(100, 760, "head")])) + parts)).split()
        self.assertEqual(read, [*(f"a{k}" for k in range(8)), *(f"b{k}" for k in range(8)), "head", *(f"a{k}" for k in range(8, 16)), *(f"b{k}" for k in range(8, 16))])

    def lines(self, columns, rows=range(20), lean=None, start=200, pitch=26):
        """Full lines of columns, ``name`` + row, from the first column's to the last one's; ``lean(x, y)`` moves them sideways."""
        lean = lean or (lambda x, y: x)
        return [[lean(x0, y), y, lean(x1, y), y + 20, f"{name}{k}"] for name, x0, x1 in columns for k in rows for y in (start + pitch * k,)]

    def read(self, boxes, **options):
        return [item for block in pieces.in_order(boxes, **options) for row in block for item in row]

    def test_a_heading_of_several_lines_is_no_column(self):
        # One line of the right column reaches over the left one's edge, which used to cut both columns in two.
        page = self.lines([("a", 520, 900), ("b", 100, 480)])
        page[9][0] = 446
        heading = [[250, 100 + 30 * k, 750, 122 + 30 * k, f"h{k}"] for k in range(3)]
        self.assertEqual(self.read(heading + page), ["h0", "h1", "h2"] + [f"a{k}" for k in range(20)] + [f"b{k}" for k in range(20)])

    def test_a_centred_title_over_a_poem_in_two_halves_comes_first(self):
        # heocr#406: the detector drew the title a little off the middle, so it reached over the space between the halves less
        # than a fifth of its length on one side, and was read after the right half as the left one's first line.
        right = [(1081, 1798), (1140, 1800), (1131, 1799), (1108, 1799), (1188, 1801), (1116, 1800), (1103, 1796)]
        left = [(326, 978), (304, 977), (300, 975), (266, 975), (300, 975), (316, 973), (342, 976)]
        page = [[846, 205, 1107, 264, "title"]]
        for k, ((r0, r1), (l0, l1)) in enumerate(zip(right, left)):
            page += [[r0, 332 + 93 * k, r1, 390 + 93 * k, f"r{k}"], [l0, 335 + 93 * k, l1, 394 + 93 * k, f"l{k}"]]
        page.append([1671, 498, 1807, 556, "r1+"])  # the end of the second line, on a line of its own
        page.sort(key=lambda b: b[1])
        self.assertEqual(self.read(page), ["title", "r0", "r1", "r1+", *[f"r{k}" for k in range(2, 7)], *[f"l{k}" for k in range(7)]])

    def test_a_short_last_line_beside_the_space_stays_in_its_column(self):
        # The left half's last line is short and ends at the space between the halves, as its lines do: no title.
        page = self.lines([("a", 520, 900), ("b", 100, 480)], rows=range(8))
        page[-1][0] = 330
        self.assertEqual(self.read(page), [f"a{k}" for k in range(8)] + [f"b{k}" for k in range(8)])

    def test_columns_that_lean_otherwise_at_the_two_sides(self):
        page = self.lines([("a", 520, 900), ("b", 100, 480)], lean=lambda x, y: 150 + (x - 150) * (0.55 + 0.45 * (y - 200) / 500))
        self.assertEqual(self.read(page), [f"a{k}" for k in range(20)] + [f"b{k}" for k in range(20)])

    def test_words_set_wide_are_one_line_and_columns_may_stand_close(self):
        page = []
        for name, left in (("a", 720), ("b", 410), ("c", 100)):
            for k in range(16):
                cuts = [left, left + 60 + 7 * (k % 5), left + 150 + 9 * (k % 4), left + 288]
                page += [[x0 + (8 if x0 != left else 0), 200 + 26 * k, x1 - (6 if x1 != left + 288 else 0), 220 + 26 * k, f"{name}{k}"]
                         for x0, x1 in zip(cuts, cuts[1:])]
        order = self.read(page)
        self.assertEqual([item for k, item in enumerate(order) if not k or order[k - 1] != item], [f"{name}{k}" for name in "abc" for k in range(16)])

    def test_full_columns_side_by_side_hold_no_table(self):
        columns = [("a", 720, 1000), ("b", 410, 690), ("c", 100, 380)]
        page = self.lines(columns, rows=range(14))
        self.assertEqual(sorted(pieces.running_columns(page)), sorted(box[4] for box in page))
        cells = [[x1 - (60 + 37 * ((k + n) % 6)), y0, x1, y1, item] for n, (x0, y0, x1, y1, item) in enumerate(page) for k in (n // 14,)]
        self.assertEqual(pieces.running_columns(cells), [])
        self.assertEqual(pieces.running_columns(self.lines(columns, rows=range(8))), [])

    def test_a_column_with_many_short_lines_is_still_a_column(self):
        # A newsletter: headings, last lines and a short list take up half of the left column's rows.
        long, short = (0, 460), (300, 460)
        left = [short, long, long, long, (250, 460), long, long, (240, 460), (320, 460), (290, 460), (200, 460), (280, 460)]
        found = boxes(*[(40 * k, [(520, 980, f"r{k}"), (*left[k], f"l{k}")]) for k in range(12)])
        self.assertEqual(" ".join(self.names(found)), " ".join(f"{c}{k}" for c in "rl" for k in range(12)))

    def test_a_stray_mark_beside_a_column_changes_nothing(self):
        two = boxes((-300, [(-900, -880, "x")]), *[(40 * k, [(520, 980, f"r{k}"), (0, 460, f"l{k}")]) for k in range(6)])
        self.assertEqual(" ".join(self.names(two)), "r0 r1 r2 r3 r4 r5 x l0 l1 l2 l3 l4 l5")

    def test_a_table_is_read_row_by_row(self):
        table = boxes(*[(40 * k, [(800, 980, f"a{k}"), (550, 730, f"b{k}"), (300, 480, f"c{k}"), (0, 180, f"d{k}")]) for k in range(6)])
        self.assertEqual(" ".join(self.names(table)), " ".join(f"{c}{k}" for k in range(6) for c in "abcd"))

    def test_a_few_long_lines_set_at_a_hair_do_not_bend_a_flat_table(self):
        long = [Piece((1910, 291), 650, 80, -0.0135), Piece((1748, 562), 236, 79, 0.0), Piece((1752, 674), 227, 73, 0.0),
                Piece((1732, 781), 264, 71, 0.0), Piece((1744, 889), 246, 75, 0.0), Piece((1722, 994), 284, 63, 0.0124), Piece((1713, 1148), 1046, 59, -0.0049)]
        row = [Piece((x, 460), 120, 85, 0.0) for x in (2142, 1794, 1187, 783, 450)]
        heights = [(box[1] + box[3]) / 2 for box in pieces.Level(long + row).boxes[len(long):]]
        self.assertLess(max(heights) - min(heights), 30)

    def test_a_tables_rows_stand_level_by_themselves(self):
        # Short cells drawn without an angle of their own, on a sheet whose rows rise to the middle and fall again.
        def bent(x):
            return 60 * ((x - 1000) / 1000) ** 2
        cells = [Piece((x, 300 + 90 * row - bent(x)), 90, 50, 0.0) for row in range(8) for x in (200, 650, 1100, 1550, 1900)]
        title = [Piece((1000, 100), 700, 50, 0.0)]
        boxes = pieces.Level(cells + title).rows()
        spread = [max(b[1] for b in boxes[5 * r:5 * r + 5]) - min(b[1] for b in boxes[5 * r:5 * r + 5]) for r in range(8)]
        self.assertLess(max(spread), 25)
        text = [Piece((x, 300 + 60 * row + shift), 800, 40, 0.0) for row in range(10) for x, shift in ((1500, 0), (500, 25))]
        level = pieces.Level(text)
        self.assertEqual([round(b[1]) for b in level.boxes], [280 + 60 * row + shift for row in range(10) for shift in (0, 25)])

    def test_rows_are_found_on_a_page_seen_from_the_side(self):
        # The rows' tilt grows down the page, by more than a row's height from side to side.
        tilted = [Piece((x, y + (0.03 + 0.0001 * y) * x), 180, 20, math.atan(0.03 + 0.0001 * y)) for y in range(0, 600, 40) for x in (100, 500, 900)]
        level = pieces.Level(tilted).boxes
        for row in range(0, len(level), 3):
            middles = [(b[1] + b[3]) / 2 for b in level[row:row + 3]]
            self.assertLess(max(middles) - min(middles), 8)


class PhotoTest(unittest.TestCase):
    def test_a_photo_is_known_by_its_light(self):
        page = Image.new("L", (800, 1100), 250)
        draw = ImageDraw.Draw(page)
        for y in range(100, 1000, 40):
            draw.rectangle((80, y, 720, y + 14), fill=20)
        self.assertFalse(is_photo(page))
        self.assertTrue(is_photo(shadow(page)))

    def test_a_tinted_scan_is_not_a_photo_and_a_shadowed_one_is(self):
        page = Image.new("L", (1654, 2339), 252)
        page.paste(215, (1100, 100, 1560, 2200))  # a tinted column
        a4, odd = (595.4, 842.0), (1028.0, 1371.0)
        for image, signals, flags, size, photo in (
                (page, {"image_format": "png", "dpi": 200.0}, [], a4, False), (page, {"image_format": "jpeg", "dpi": 200.0}, [], a4, False),
                (shadow(page), {"image_format": "png", "dpi": 200.0}, [], a4, True),  # a phone's scanning app
                (page, {"image_format": "jpeg", "dpi": 300.0}, ["dpi_assumed"], a4, True), (page, {"image_format": "mpo", "dpi": 300.0}, [], odd, True)):
            with self.subTest(signals=signals, size=size):
                self.assertTrue(is_photo(image))
                self.assertEqual(reader._taken_by_camera(image, signals, flags, *size), photo)


WORDS = ["שורה", "ראשונה", "כאן"]


FLATTENER = None  # the sheets of these tests are flat


class Reader:
    """Stands in for Tesseract: reads every cut as its next text."""

    lang, psm, version, route, failures, models = "heb", 3, "tesseract made up", None, 0, {"heb": "0"}
    photo_gray_otsu = False
    hebrew_page = None

    def __init__(self, texts, confidence=95.0, page=None):
        self.texts, self.confidence, self.page = list(texts), confidence, page or OcrResult([])
        self.batches = self.pages = 0

    def recognize_batch(self, images, dpi, *, psm):
        self.batches += 1
        if images and not self.texts:
            raise OcrUnavailable("no more readings")  # a second reading fails: the first one stands
        return [self.result(self.texts.pop(0), image.size) for image in images]

    def result(self, text, size):
        words = text.split()
        if not words:
            return OcrResult([])
        step = size[0] / len(words)
        read = [OcrWord(w, [size[0] - step * (k + 1), 0, size[0] - step * k, size[1]], self.confidence) for k, w in enumerate(words)]
        return OcrResult([OcrLine(text, [0, 0, *size], [self.confidence] * len(words), ("1", "1"), read)])

    def recognize(self, image, *args, **kwargs):
        self.pages += 1
        return self.page(image) if callable(self.page) else self.page


class ReaderTest(unittest.TestCase):
    def extract(self, found, engine, *, image=None, kind="PNG", **options):
        image = image or shadow(Image.new("L", (1200, 1600), 250))
        options.setdefault("ocr_try_turns", False)
        body = BytesIO()
        image.save(body, kind, **({"dpi": (200, 200)} if kind == "PNG" else {}))
        self.detector = mock.Mock()
        self.detector.find.side_effect = found if callable(found) else lambda image: found
        with mock.patch.object(reader, "engine_for", return_value=engine), mock.patch.object(reader, "number_engine_for", return_value=None), \
                mock.patch.object(pieces, "detector_for", return_value=self.detector if found is not None else None), \
                mock.patch.object(flatsheet, "flattener_for", return_value=FLATTENER):
            doc = heocr.extract(body.getvalue(), **{"check_numbers": False, **options})
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return doc

    LINES = [Piece((600, 250 + 60 * k), 900, 30, 0.0) for k in range(3)]
    TURNS = {"ocr_try_turns": None}  # the default; the tests that script each reading leave the page as it stands

    def test_bracket_check_uses_the_lean_measured_for_that_piece(self):
        from heocr.ocr import hardphoto

        engine = Reader(["ראשונה אחת", "שנייה [ ]", "שלישית שלוש"])
        with mock.patch.object(hardphoto, "leans", return_value=[0.0, 0.12, -0.08]) as measure, \
                mock.patch.object(hardphoto, "straightened", wraps=hardphoto.straightened) as cut:
            doc = self.extract(self.LINES, engine)
        self.assertIn("ocr_photo_pieces", doc.pages[0].flags)
        self.assertEqual(measure.call_count, 1)
        middle = [call.kwargs["lean"] for call in cut.call_args_list if call.args[1] == self.LINES[1]]
        self.assertEqual(middle, [0.12, 0.12])

    def test_the_pieces_become_the_page(self):
        engine = Reader(["ראשונה אחת", "שנייה שתיים", "שלישית שלוש"])
        doc = self.extract(self.LINES, engine)
        self.assertIn("ocr_photo_pieces", doc.pages[0].flags)
        self.assertEqual(doc.pages[0].signals["ocr_pieces"], 3)
        self.assertEqual([line.text for block in doc.blocks for line in block.lines], ["ראשונה אחת", "שנייה שתיים", "שלישית שלוש"])
        self.assertEqual((engine.batches, engine.pages), (1, 0))
        scale = doc.pages[0].width / 1200
        for got, want in zip(doc.blocks[0].lines[0].bbox, (150, 235, 1050, 265)):
            self.assertAlmostEqual(got, want * scale, delta=0.5)

    def test_raised_numbers_are_read_on_a_grey_scan_and_not_on_a_cameras_own_picture(self):
        from heocr.ocr.note_marks import Raised

        for kind, options, count in (("PNG", {}, 1), ("JPEG", {}, 0), ("PNG", {"repairs": False}, 0), ("PNG", {"check_numbers": False}, 0)):
            engine = Reader(["ראשונה אחת", "שנייה שתיים", "שלישית שלוש"])
            with mock.patch.object(reader, "number_model_for", return_value=mock.Mock(lang="eng")), \
                    mock.patch.object(reader.lone, "settle_lines"), mock.patch("heocr.ocr.note_marks.look", return_value={0: [Raised("ראשונה", "אחת", "7")]}) as step:
                doc = self.extract(self.LINES, engine, kind=kind, **{"check_numbers": "suspect", **options})
            page = doc.pages[0]
            self.assertIn("ocr_photo_pieces", page.flags)
            self.assertEqual((step.call_count, page.signals.get("ocr_note_marks_read", 0), "ocr_note_marks_read" in page.flags), (count, count, bool(count)))
            self.assertEqual(doc.blocks[0].lines[0].text, "ראשונה7 אחת" if count else "ראשונה אחת")

    def read_by_the_line_reader(self, engine, texts, **options):
        """The photo with HeOCR's line reader installed, reading each piece as its text in ``texts``; and that reader."""
        ours = mock.Mock(sha256="0" * 64, version="line reader made up", convention_aware=False,
                         alphabet=tuple("אבגדהוזחטיךכלםמןנסעףפץצקרשת0123456789 "))
        ours.read_many.return_value = [text and LineReading(text, (), None, 0.99) for text in texts]
        engine.lang, engine.models = "heocr_modern_measured", {"heocr_modern_measured": "0"}
        with mock.patch("heocr.ocr.crnn.line_reader_for", return_value=ours):
            return self.extract(self.LINES, engine, **options), ours

    def test_the_line_reader_reads_the_pieces_and_tesseract_keeps_what_it_is_unsure_of(self):
        doc, ours = self.read_by_the_line_reader(Reader(["ראשונה אחח", "שנייה שתיים", "שלישית שלוש"]), ["ראשונה אחת", None, "שלישית שלוש"])
        self.assertEqual([line.text for block in doc.blocks for line in block.lines], ["ראשונה אחת", "שנייה שתיים", "שלישית שלוש"])
        self.assertIn("ocr_photo_pieces", doc.pages[0].flags)
        self.assertEqual({block.ocr["engine"] for block in doc.blocks}, {"crnn"})
        ours.read_many.assert_called_once()
        self.assertIsNone(doc._crnn)

    def test_print_is_judged_by_tesseracts_confidence_once_the_line_reader_has_read_the_photo(self):
        """Without it nothing says how sure the print reading was, which the page route takes for settled print, so that a photo
        of handwriting was never read as such."""
        from heocr.handwriting_compete import print_confidence, print_stands
        from heocr.handwriting_page import PRINT_SURE, _guarded_print, print_weak

        texts = ["ראשונה אחת", "שנייה שתיים", "שלישית שלוש"]
        for sure, stands in ((95.0, True), (65.0, False)):
            with self.subTest(sure=sure):
                doc, _ = self.read_by_the_line_reader(Reader(texts, confidence=sure), texts, handwriting_auto_page=False)
                page, blocks = doc.pages[0], doc.blocks
                self.assertEqual({(b.ocr["engine"], b.ocr.get("mean_confidence")) for b in blocks}, {("crnn", None)})
                confidence = print_weak(page, blocks)[1]
                self.assertEqual(confidence, sure)
                self.assertEqual(print_stands(page, blocks, print_confidence(blocks, confidence)), stands)
        page.flags.clear()
        for sure, weak in ((reader._print_sure([]), True), (41.0, True), (60.0, False)):  # 0: nothing says how sure
            page.signals[PRINT_SURE] = sure
            self.assertEqual(print_weak(page, blocks), (weak, sure))
        for block in blocks:
            block.ocr["layout_confidence"] = 41.0
        self.assertFalse(_guarded_print(page, blocks, ruled=False))
        del page.signals[PRINT_SURE]  # not a photo: as before
        self.assertTrue(_guarded_print(page, blocks, ruled=False))
        self.assertEqual(print_weak(page, blocks), (False, None))

    def test_the_whole_page_reading_of_a_doubtful_photo_stays_tesseracts(self):
        with mock.patch("heocr.ocr.crnn.read_page_lines", side_effect=AssertionError("asked")):
            doc, ours = self.read_by_the_line_reader(Reader(["ראשונה אחח", "שנייה שתיים", "שלישית שלוש"], confidence=65.0), ["ראשונה אחת", None, None])
        ours.read_many.assert_called_once()
        self.assertEqual([line.text for block in doc.blocks for line in block.lines], ["ראשונה אחת", "שנייה שתיים", "שלישית שלוש"])

    def test_the_line_reader_leaves_a_photo_alone_when_it_is_off_or_the_print_is_pointed(self):
        texts = ["ראשונה אחת", "שנייה שתיים", "שלישית שלוש"]
        doc, ours = self.read_by_the_line_reader(Reader(texts), ["אחר"] * 3, ocr_line_reader=False)
        ours.read_many.assert_not_called()
        self.assertEqual([line.text for block in doc.blocks for line in block.lines], texts)
        as_found = reader._ocr_photo_pieces

        def with_the_pointed_pass(doc, *args, **kwargs):  # on by default where the default model is installed
            doc._pointed_pass = True
            return as_found(doc, *args, **kwargs)

        with mock.patch.object(reader, "_ocr_photo_pieces", side_effect=with_the_pointed_pass), \
                mock.patch("heocr.ocr.crnn.pointed_pieces", side_effect=lambda doc, image, pieces, read: (read, {"probe_lines": 3})) as pointed:
            doc, ours = self.read_by_the_line_reader(Reader(texts), ["אחר"] * 3)
        pointed.assert_called_once()
        ours.read_many.assert_not_called()
        self.assertEqual(doc.pages[0].signals["ocr_pointed_lines"], {"probe_lines": 3})

    def test_a_note_in_the_margin_stands_before_its_section_and_not_between_its_lines(self):
        found, texts = [], []
        sections = [("מועד ההגשה|של הטופס", 4), ("בדיקת הטופס|במשרד הרישום", 4), ("הודעה על|תוצאות הבדיקה", 4)]
        y = 300
        for number, (note, lines) in enumerate(sections, 1):
            for k in range(lines):
                words = [f"{name}{'אבגד'[number]}{'אבגד'[k]}" for name in ("מלל", "שורה", "כתוב", "נוסף", "המשך")]
                found.append(Piece((470, y), 700 if k < lines - 1 else 690, 30, 0.0))
                texts.append(" ".join(words))
                if k < 2:
                    found.append(Piece((1040, y), 220, 26, 0.0))
                    texts.append(note.split("|")[k])
                y += 44
            y += 34
        doc = self.extract(found, Reader(texts))
        read = [line.text for block in doc.blocks for line in block.lines]
        want = []
        for number, (note, lines) in enumerate(sections, 1):
            own = [t for t in texts if t.startswith(f"מלל{'אבגד'[number]}")]
            want += [*note.split("|"), *own]
        self.assertEqual(" ".join(read).split(), " ".join(want).split())
        self.assertTrue(any("reading_order_ocr_items" in block.flags for block in doc.blocks))
        scale = doc.pages[0].width / 1200
        note = next(line for block in doc.blocks for line in block.lines if line.text.startswith("מועד"))
        for got, value in zip(note.bbox, (930, 287, 1150, 313)):
            self.assertAlmostEqual(got, value * scale, delta=4)

    CELLS = [Piece((x, 300 + 60 * row), 160, 30, 0.0) for row in range(5) for x in (1000, 600, 200)]
    ROWS = [("תפוז", "4", "120"), ("אגס", "7", "85"), ("שזיף", "3", "240"), ("ענב", "9", "65"), ("תות", "6", "310")]

    def test_a_short_figure_of_a_table_that_nothing_bears_out_is_left_empty(self):
        def settle(engine, gray, lines, other=None):
            for line in lines:
                for word in line.words:
                    word.unconfirmed = word.text in ("7", "240")
        with mock.patch.object(reader.lone, "settle_lines", side_effect=settle) as again:
            doc = self.extract(self.CELLS, Reader([text for row in self.ROWS for text in row]), check_numbers=None)
            (table,) = [block for block in doc.blocks if block.kind == "table"]
            self.assertEqual([cell.text for cell in table.cells[1]], ["אגס", "", "85"])
            self.assertEqual([cell.text for cell in table.cells[2]], ["שזיף", "3", "240"])  # a longer one stays, and is flagged
            self.assertEqual([[c for c, cell in enumerate(row) if "table_figures_unconfirmed" in cell.flags] for row in table.cells],
                             [[], [1], [2], [], []])
            (entry,) = doc.unread
            self.assertEqual((entry.reason, entry.page), ("table_figure_unconfirmed", 0))
            self.assertIn("row 1, column 1: read as '7'", entry.detail)
            scale = doc.pages[0].width / 1200
            self.assertTrue(entry.bbox[0] < 600 * scale < entry.bbox[2] and entry.bbox[1] < 360 * scale < entry.bbox[3])
            self.assertEqual(doc.pages[0].signals["ocr_table_figures_unconfirmed"], 2)
            again.reset_mock()
            doc = self.extract(self.CELLS, Reader([text for row in self.ROWS for text in row]))  # check_numbers=False
            again.assert_not_called()
            self.assertEqual(doc.unread, [])

    ON_DESK = [Piece((600, 400 + 60 * k), 640, 30, 0.0) for k in range(10)] + [Piece((330, 1200), 60, 60, 0.0), Piece((60, 800), 20, 900, 0.0)]
    INVENTED = [f"שורה {name} של מכתב שלא נכתב" for name in ("ראשונה", "שנייה", "שלישית", "רביעית", "חמישית", "שישית", "שביעית", "שמינית", "תשיעית", "עשירית")]

    def on_desk(self):
        """A sheet with ten lines and a square code on it, on a dark desk that fills half the picture."""
        page = Image.new("L", (1200, 1600), 40)
        draw = ImageDraw.Draw(page)
        draw.rectangle((230, 300, 970, 1300), fill=235)
        for piece in self.ON_DESK[:11]:
            x0, y0, x1, y1 = piece.bbox()
            for x in range(int(x0), int(x1), 12):
                draw.rectangle((x, y0 + 6, x + 6, y1 - 6), fill=30)
        return shadow(page)

    def test_a_dark_desk_is_not_missing_text(self):
        doc = self.extract(self.ON_DESK, Reader([*self.INVENTED, "", ""]), image=self.on_desk(), kind="JPEG")
        (page,) = doc.pages
        self.assertIn("ocr_photo_pieces", page.flags)
        self.assertNotIn("ocr_short_for_ink", page.flags)
        self.assertEqual((page.coverage["status"], doc.unread), ("ocr", []))
        self.assertAlmostEqual(page.coverage["pieces_unread_share"], 80 / 6480, places=3)  # the code and the desk's grain
        self.assertNotIn("ink_outside_ocr_share", page.coverage)

    def test_lines_that_gave_no_words_are_reported(self):
        texts = [*self.INVENTED[:6], "", "", "", self.INVENTED[9], "", ""]
        doc = self.extract(self.ON_DESK, Reader(texts), image=self.on_desk(), kind="JPEG")
        (page,), (entry,) = doc.pages, doc.unread
        self.assertIn("ocr_photo_pieces", page.flags)
        self.assertIn("ocr_short_for_ink", page.flags)
        self.assertEqual(page.coverage["status"], "partial")
        self.assertEqual((entry.reason, entry.scope, entry.page), ("ocr_short_for_ink", "page", 0))
        self.assertEqual(entry.detail, "31% of the text found on the photo, by length, gave no words or only doubtful ones")

    def test_lines_that_gave_doubtful_words_are_unread(self):
        def line(i, confidence):
            return OcrLine("מילה", [0, 0, 9, 9], [confidence], (str(i), "0"), []), i

        share = pieces.unread_share(self.ON_DESK[:10], [line(0, 59.0), *(line(i, 95.0) for i in range(2, 10))])
        self.assertAlmostEqual(share, 0.2)

    def test_a_photo_with_hardly_a_word_is_still_tried_at_its_other_turns(self):
        """The ink decides that, as before, although the page is not reported for it."""
        for image, asked in ((self.on_desk(), 1), (Image.new("L", (1200, 1600), 250), 0)):
            with self.subTest(asked=asked), mock.patch.object(reader.orientation, "best_turn", return_value=None) as best, \
                    mock.patch.object(pieces, "stand", lambda engine, image, found, find, vote: (0, image, found)):
                doc = self.extract(self.ON_DESK[:1], Reader(["שתי מילים"]), image=image, kind="JPEG", **self.TURNS)
                self.assertNotIn("ocr_short_for_ink", doc.pages[0].flags)
                self.assertEqual(best.call_count, asked)

    def test_cells_come_out_as_a_table_in_rows(self):
        cells = [Piece((x, 200 + 60 * row), 160, 30, 0.02) for row in range(5) for x in (1000, 600, 200)]
        cells = [Piece((p.centre[0], p.centre[1] + 0.02 * p.centre[0]), p.width, p.height, 0.02) for p in cells]
        engine = Reader([f"{name}{row}" for row in range(5) for name in ("שם", "עיר", "סכום")])
        doc = self.extract(cells, engine)
        (table,) = [block for block in doc.blocks if block.kind == "table"]
        self.assertEqual([[cell.text for cell in row] for row in table.cells], [[f"שם{k}", f"עיר{k}", f"סכום{k}"] for k in range(5)])
        self.assertIn("ocr_photo_pieces", table.flags)

    def test_a_program_is_told_how_many_pieces_are_read(self):
        cells = [Piece((x, 200 + 60 * row), 160, 30, 0.0) for row in range(6) for x in (1000, 600, 200)]
        texts, heard = [f"מילה{k}" for k in range(18)], []
        told = self.extract(cells, Reader(texts), progress=heard.append)
        self.assertEqual([(now.line, now.lines) for now in heard if now.stage == "lines"], [(0, 18), (16, 18), (18, 18)])
        self.assertEqual([now.stage for now in heard][-3:], ["ocr", "order", "finish"])
        self.assertEqual(told.to_dict(), self.extract(cells, Reader(texts)).to_dict())

    def test_rows_of_cells_that_are_not_a_table_are_a_block_of_their_own(self):
        far = [Piece((x, 300 + 60 * row), 300, 30, 0.0) for row in range(2) for x in (900, 300)]
        near = [Piece((x, 600 + 60 * row), 300, 30, 0.0) for row in range(2) for x in (900, 590)]
        engine = Reader(["שם ראשון", "עיר ראשונה", "שם שני", "עיר שנייה", "שורה אחת", "שוב אחת", "שורה שתיים", "שוב שתיים"])
        doc = self.extract(far + near, engine)
        rows, *prose = doc.blocks
        self.assertIn("ocr_rows", rows.flags)
        self.assertTrue(all("ocr_rows" not in block.flags for block in prose))
        self.assertEqual(rows.text, "שם ראשון עיר ראשונה\nשם שני עיר שנייה")
        self.assertEqual("\n".join(block.text for block in prose), "שורה אחת שוב אחת\nשורה שתיים שוב שתיים")
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_one_row_of_cells_is_not_a_run_of_rows(self):
        cells = [Piece((x, 300), 300, 30, 0.0) for x in (900, 300)] + [Piece((600, 360), 900, 30, 0.0)]
        doc = self.extract(cells, Reader(["שם", "עיר", "שורה של טקסט"]))
        self.assertTrue(all("ocr_rows" not in block.flags for block in doc.blocks))

    def test_a_scan_a_switched_off_option_and_a_missing_detector_leave_the_page_as_it_was(self):
        clean = Image.new("L", (1200, 1600), 255)
        ImageDraw.Draw(clean).rectangle((200, 200, 900, 230), fill=0)
        for image, found, options in ((clean, self.LINES, {}), (None, self.LINES, {"ocr_photo_pieces": False}), (None, None, {}),
                                      (None, self.LINES, {"ocr_drop_leaders": True})):
            with self.subTest(options=options, found=bool(found)):
                engine = Reader([])
                doc = self.extract(found, engine, image=image, **options)
                self.assertNotIn("ocr_photo_pieces", doc.pages[0].flags)
                self.assertEqual(engine.batches, 0)
        self.assertEqual(self.extract(self.LINES, Reader([]), ocr_photo_pieces=False).options["ocr"]["photo_pieces"], False)

    def test_dense_entries_seen_only_on_the_side_need_an_upright_vote(self):
        photo = Image.new("L", (1600, 1200), 245)
        bands = [Piece((800, 100 + 55 * i), 350, 25, 0) for i in range(16)]
        cells = [Piece((100 + 110 * col, 90 + 95 * row), 72, 24, 0) for row in range(15) for col in range(10)]
        find = mock.Mock(return_value=cells)
        for answer in (0, -1):
            self.assertIsNone(pieces.sideways_table(photo, bands, find, lambda cuts: answer))
        for few in (cells[:-1], bands * 12):
            self.assertIsNone(pieces.sideways_table(photo, bands, lambda image: few, lambda cuts: 1))
        self.assertIsNone(pieces.sideways_table(photo, bands * 4, find, lambda cuts: 1))
        find.reset_mock()
        for initial in ([], bands[:9], cells):
            self.assertIsNone(pieces.sideways_table(photo, initial, find, lambda cuts: 1))
        find.assert_not_called()

    def test_phone_table_turn_is_optional_and_only_for_photos_with_turns(self):
        photo = Image.new("L", (1600, 1200), 245)
        ImageDraw.Draw(photo).rectangle((300, 400, 700, 460), fill=0)
        cells = [Piece((x, 50 + 30 * row), 95, 18, 0) for row in range(50) for x in (1000, 600, 200)]
        bands = [Piece((800, 100 + 55 * i), 350, 25, 0) for i in range(16)]

        def find(image):
            return bands if image.width == 1600 else cells

        with mock.patch.object(wayup, "vote", return_value=1):
            engine = Reader([word for row in self.ROWS * 10 for word in row])
            doc = self.extract(find, engine, image=photo, kind="JPEG", ocr_phone_table_turns=True, **self.TURNS)
            self.assertIn("ocr_phone_table_turn", doc.pages[0].flags)
            self.assertEqual(doc.pages[0].signals["ocr_page_turn_degrees"], 90)
            self.assertTrue(any(b.kind == "table" for b in doc.blocks))
            with mock.patch.object(pieces, "sideways_table") as retry:
                for kind, opts in (("JPEG", self.TURNS), ("JPEG", {"ocr_phone_table_turns": True}),
                                   ("PNG", {"ocr_phone_table_turns": True, **self.TURNS})):
                    self.extract(find, Reader(["משפט שלם כאן"] * 100), image=photo, kind=kind, **opts)
                retry.assert_not_called()

    def test_a_jpeg_without_a_resolution_is_a_photo_even_when_its_paper_is_clean(self):
        clean = Image.new("L", (1200, 1600), 255)
        ImageDraw.Draw(clean).rectangle((200, 200, 900, 230), fill=0)
        doc = self.extract(self.LINES, Reader(["אחת", "שתיים", "שלוש"]), image=clean, kind="JPEG")
        self.assertIn("ocr_photo_pieces", doc.pages[0].flags)

    def test_a_large_block_just_under_the_limit_still_counts(self):
        def block(confidence, letters):
            return Block(kind="text", text="א" * letters, ocr={"mean_confidence": confidence})
        pieces, other = [block(69.9, 480), block(90, 510)], [block(83, 40), block(71, 515), block(50, 600)]
        self.assertGreater(reader._letters_by_sureness(pieces), reader._letters_by_sureness(other))
        self.assertEqual([round(reader._letters_by_sureness([block(c, 100)])) for c in (50, 60, 70, 80, 95)], [0, 0, 50, 100, 100])

    def test_a_doubtful_reading_gives_way_only_to_a_fuller_one(self):
        words = " ".join(["מילה"] * 5)

        def page(count):
            lines = [OcrLine(words, [150, 85 + 60 * k, 1050, 115 + 60 * k], [90.0] * 5, ("1", "1"),
                             [OcrWord("מילה", [150 + 180 * j, 85 + 60 * k, 320 + 180 * j, 115 + 60 * k], 90.0) for j in range(5)]) for k in range(count)]
            return OcrResult(lines)

        full = self.extract(self.LINES, Reader([words] * 3, confidence=78.0, page=page(6)))
        self.assertNotIn("ocr_photo_pieces", full.pages[0].flags)
        self.assertEqual(len(full.pages), 1)
        thin = self.extract(self.LINES, Reader([words] * 3, confidence=78.0, page=page(2)))
        self.assertIn("ocr_photo_pieces", thin.pages[0].flags)
        self.assertEqual(sum(len(block.lines) for block in thin.blocks), 3)

    def test_a_photo_that_stays_hard_to_read_says_so(self):
        for confidence, warned in ((65.0, True), (75.0, False)):
            with self.subTest(confidence=confidence):
                doc = self.extract(self.LINES, Reader(["שורה ראשונה כאן"] * 3, confidence=confidence))
                self.assertIn("ocr_photo_pieces", doc.pages[0].flags)
                self.assertEqual(doc.pages[0].flags.count("ocr_short_for_ink"), int(warned))  # once, whatever the reasons
                self.assertEqual(sum(entry.reason == "ocr_short_for_ink" for entry in doc.unread), int(warned))

    def test_noise_is_not_kept(self):
        engine = Reader(["א ב", "ג ד", "ה ו"], confidence=30.0)
        self.assertNotIn("ocr_photo_pieces", self.extract(self.LINES, engine).pages[0].flags)

    def turned_page(self, transpose):
        """A page seen turned, its detector and its reader: the lines lie, and read, only as the page stands."""
        upright = Image.new("L", (1200, 1600), 250)
        ImageDraw.Draw(upright).rectangle((100, 100, 300, 160), fill=0)  # dark near the top left when the page stands
        test = self

        class Photo(Reader):
            here, seen = None, []

            def recognize_batch(self, images, dpi, *, psm):
                self.batches += 1
                # A cut turned by 180 degrees is marked: the black bar drawn at its right end has gone to the left.
                out = []
                for image in images:
                    level = np.asarray(image)
                    head_down = level[:, : image.width // 8].mean() < level[:, -image.width // 8:].mean()
                    out.append(self.result("שורה טובה מאוד כאן", image.size) if not head_down else OcrResult([]))
                return out

        def find(image):
            dark = np.asarray(image.convert("L")) < 60
            lines = [piece.centre for piece in test.LINES]
            if dark[110:150, 120:280].mean() > 0.9:
                return test.LINES
            if image.width < image.height:
                return [Piece((1200 - x, 1600 - y), 900, 30, 0.0) for x, y in lines]
            if dark[:, :200].mean() > dark[:, -200:].mean():
                return [Piece((y, 1200 - x), 30, 900, 0.0) for x, y in lines]
            return [Piece((1600 - y, x), 30, 900, 0.0) for x, y in lines]

        page = upright.copy()
        for piece in self.LINES:
            x0, y0, x1, y1 = map(int, piece.bbox())
            ImageDraw.Draw(page).rectangle((x0, y0, x1, y1), fill=255)
            ImageDraw.Draw(page).rectangle((x1 - 60, y0, x1, y1), fill=0)
        image = shadow(page)
        return (image.transpose(transpose) if transpose is not None else image), find, Photo([])

    def test_which_way_up_is_settled_before_the_page_is_read(self):
        for transpose, degrees in ((None, None), (Image.Transpose.ROTATE_180, 180), (Image.Transpose.ROTATE_90, 270), (Image.Transpose.ROTATE_270, 90)):
            with self.subTest(degrees=degrees):
                image, find, engine = self.turned_page(transpose)
                doc = self.extract(find, engine, image=image, **self.TURNS)
                self.assertIn("ocr_photo_pieces", doc.pages[0].flags)
                self.assertEqual(doc.pages[0].signals.get("ocr_page_turn_degrees"), degrees)
                self.assertEqual("ocr_page_turned" in doc.pages[0].flags, degrees is not None)
                self.assertEqual(sum(len(block.lines) for block in doc.blocks), 3)
                self.assertEqual(engine.pages, 0)  # no whole page was read to find out
                first = doc.blocks[0].lines[0].bbox
                scale = doc.pages[0].width / image.width
                want = {None: (150, 235, 1050, 265), 180: (150, 1335, 1050, 1365), 270: (235, 150, 265, 1050), 90: (1335, 150, 1365, 1050)}[degrees]
                for got, value in zip(first, want):
                    self.assertAlmostEqual(got, value * scale, delta=0.6)

    def test_turning_can_be_switched_off(self):
        image, find, engine = self.turned_page(Image.Transpose.ROTATE_180)
        self.assertNotIn("ocr_page_turned", self.extract(find, engine, image=image, ocr_try_turns=False).pages[0].flags)

    def test_a_doubtful_turned_page_is_read_again_as_it_was_turned(self):
        image, find, engine = self.turned_page(Image.Transpose.ROTATE_180)
        engine.confidence, read = 82.0, []
        engine.page = lambda seen: read.append(np.asarray(seen.convert("L"))[110:150, 120:280].mean()) or OcrResult([])
        doc = self.extract(find, engine, image=image, **self.TURNS)
        self.assertIn("ocr_photo_pieces", doc.pages[0].flags)  # the ordinary reading found nothing
        self.assertTrue(read)
        self.assertLess(max(read), 120)  # every whole page read stood: its dark corner was at the top left


class StandTest(unittest.TestCase):
    LINES = [Piece((300, 50 + 40 * k), 500, 20, 0.0) for k in range(8)]

    def stand(self, as_is, turned, vote=None, lines=None):
        asked = []

        class Engine:
            @staticmethod
            def recognize_batch(images, dpi, *, psm):
                asked.append(len(images))
                letters, confidence = (as_is, turned)[len(asked) - 1]
                word = OcrWord("א" * letters, [0, 0, 9, 9], confidence)
                return [OcrResult([OcrLine(word.text, [0, 0, 9, 9], [confidence], ("1", "1"), [word])] if letters else []) for _ in images]

        degrees, _, _ = pieces.stand(Engine, Image.new("L", (600, 400), 255), lines or self.LINES, lambda image: self.LINES, vote)
        return degrees, asked

    def test_a_page_that_reads_costs_one_small_reading(self):
        self.assertEqual(self.stand((10, 95.0), (0, 0)), (0, [pieces.WAY_LINES]))

    def test_only_a_clearly_better_reading_turns_the_page(self):
        self.assertEqual(self.stand((10, 30.0), (10, 95.0))[0], 180)
        self.assertEqual(self.stand((10, 30.0), (10, 40.0))[0], 0)
        self.assertEqual(self.stand((0, 0.0), (2, 95.0))[0], 0)  # too little to go by

    def test_a_vote_is_asked_first_and_read_only_when_it_cannot_tell(self):
        self.assertEqual(self.stand((10, 30.0), (10, 95.0), vote=lambda cuts: 1), (0, []))  # nothing is read
        self.assertEqual(self.stand((10, 30.0), (0, 0.0), vote=lambda cuts: -1)[0], 180)
        self.assertEqual(self.stand((10, 95.0), (0, 0.0), vote=lambda cuts: -1)[0], 0)  # they read well as they are
        self.assertEqual(self.stand((10, 30.0), (10, 95.0), vote=lambda cuts: 0)[0], 180)


class WayUpTest(unittest.TestCase):
    def test_the_packaged_file_is_the_pinned_one_and_runs(self):
        import hashlib

        self.assertEqual(hashlib.sha256((models.bundled_dir() / "orient-v1.onnx").read_bytes()).hexdigest(), wayup.SHA256)
        found = wayup.scores([Image.new("L", (300, 40), 255), Image.new("L", (30, 40), 200)])
        self.assertEqual(len(found), 2)
        self.assertTrue(all(math.isfinite(score) for score in found))

    def vote(self, *found):
        with mock.patch.object(wayup, "scores", return_value=list(found)):
            return wayup.vote([None] * len(found))

    def test_it_answers_only_when_the_lines_agree(self):
        self.assertEqual(self.vote(5, 6, 4, 5, 5, 6), -1)
        self.assertEqual(self.vote(-5, -6, -4, -5, -5, -6), 1)
        self.assertEqual(self.vote(5, 5, 5, 5, -5, -5), 0)
        self.assertEqual(self.vote(9, 9, 0.5, 0.5, 0.5, 0.5), 0)  # two lines alone do not speak for six
        self.assertEqual(self.vote(9, 9), 0)
        self.assertEqual(self.vote(1.2, 1.2, 1.2, 1.2, 1.2, 1.2), 0)  # all say so, none by much

    def test_another_file_is_not_used(self):
        wayup._session.cache_clear()
        self.addCleanup(wayup._session.cache_clear)
        with mock.patch.object(wayup, "SHA256", "0" * 64):
            self.assertEqual(wayup.vote([Image.new("L", (300, 40), 255)] * 6), 0)


class DetectorFileTest(unittest.TestCase):
    def test_only_a_single_image_releases_the_detector_workspace(self):
        from dataclasses import replace

        path = Path(__file__)
        model = replace(models.PHOTO_DETECTOR, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        for fmt, pages, arena in (("jpeg", 1, False), ("png", 1, False), ("tiff", 2, True), ("pdf", 1, True)):
            doc = mock.Mock(format=fmt, page_count=pages, _ocr_engines={}, components={}, flags=[])
            with self.subTest(fmt=fmt), mock.patch.object(models, "locate", return_value=path), \
                    mock.patch.object(models, "PHOTO_DETECTOR", model), mock.patch("heocr._onnx.runtime") as runtime:
                ort = runtime.return_value
                ort.SessionOptions.return_value.enable_cpu_mem_arena = True
                ort.InferenceSession.return_value.get_inputs.return_value = [mock.MagicMock()]
                self.assertIsNotNone(pieces.detector_for(doc))
                self.assertIs(ort.InferenceSession.call_args.args[1].enable_cpu_mem_arena, arena)

    def test_without_the_file_the_document_says_so_once(self):
        doc = mock.Mock(_ocr_engines={}, components={}, flags=[])
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict("os.environ", {"HEOCR_MODELS": folder}), \
                mock.patch.object(models, "bundled_dir", return_value=Path(folder) / "none"):
            self.assertIsNone(pieces.detector_for(doc))
            self.assertIsNone(pieces.detector_for(doc))
        self.assertEqual(doc.flags, ["photo_detector_unavailable"])

    def test_detector_file_and_session_failures_use_the_cached_fallback(self):
        import hashlib
        from dataclasses import replace

        body = b"invented detector"
        model = replace(models.PHOTO_DETECTOR, sha256=hashlib.sha256(body).hexdigest(), size=len(body))
        with tempfile.TemporaryDirectory() as folder:
            for stage in ("locate", "read", "runtime", "session", "inputs"):
                path = Path(folder) / f"{stage}.onnx"
                doc = mock.Mock(_ocr_engines={}, components={}, flags=[])
                runtime = mock.Mock()
                if stage != "read":
                    path.write_bytes(body)
                if stage == "session":
                    runtime.InferenceSession.side_effect = RuntimeError("private backend detail")
                elif stage == "inputs":
                    runtime.InferenceSession.return_value.get_inputs.return_value = []
                with (self.subTest(stage=stage), mock.patch.object(models, "PHOTO_DETECTOR", model),
                      mock.patch.object(models, "locate", return_value=path) as locate,
                      mock.patch("heocr._onnx.runtime", return_value=runtime) as backend):
                    if stage == "runtime":
                        backend.side_effect = OSError("cannot load native library")
                    if stage == "locate":
                        locate.side_effect = PermissionError("private path")
                    self.assertIsNone(pieces.detector_for(doc, flag=False))
                    self.assertEqual(doc.flags, [])
                    self.assertIsNone(pieces.detector_for(doc))
                    self.assertIsNone(pieces.detector_for(doc))
                    self.assertEqual(doc.flags, ["photo_detector_unavailable"])
                    self.assertEqual(doc.components, {})
                    locate.assert_called_once()

    def detector_in(self, cache, packaged, cache_bytes, packaged_bytes):
        """detector_for with made-up files; the detector is a stand-in that records which file it was given."""
        from dataclasses import replace

        data = b"made up detector"
        model = replace(models.PHOTO_DETECTOR, sha256=hashlib.sha256(data).hexdigest(), size=len(data))
        for folder, body in ((cache, cache_bytes), (packaged, packaged_bytes)):
            Path(folder).mkdir(exist_ok=True)
            if body is not None:
                (Path(folder) / "ppocrv5_mobile_det.onnx").write_bytes(body)
        doc = mock.Mock(_ocr_engines={}, components={}, flags=[])
        with mock.patch.dict("os.environ", {"HEOCR_MODELS": str(cache)}), \
                mock.patch.object(models, "bundled_dir", return_value=Path(packaged)), \
                mock.patch.object(models, "PHOTO_DETECTOR", model), \
                mock.patch.object(pieces, "Detector", side_effect=lambda path, sha, *, single_image=False: (path, sha)):
            found = pieces.detector_for(doc)
        return doc, found, data

    def test_the_packaged_detector_is_used_without_a_download(self):
        with tempfile.TemporaryDirectory() as folder:
            doc, found, data = self.detector_in(Path(folder) / "cache", Path(folder) / "packaged", None, b"made up detector")
            self.assertEqual(found[0], Path(folder) / "packaged" / "ppocrv5_mobile_det.onnx")
            self.assertEqual(doc.flags, [])

    def test_the_cache_comes_first_and_a_wrong_file_in_it_does_not_hide_the_packaged_one(self):
        with tempfile.TemporaryDirectory() as folder:
            _, found, _ = self.detector_in(Path(folder) / "cache", Path(folder) / "packaged", b"made up detector", b"made up detector")
            self.assertEqual(found[0].parent.name, "cache")
        with tempfile.TemporaryDirectory() as folder:
            doc, found, _ = self.detector_in(Path(folder) / "cache", Path(folder) / "packaged", b"a partial download", b"made up detector")
            self.assertEqual(found[0].parent.name, "packaged")
            self.assertEqual(doc.flags, [])
        with tempfile.TemporaryDirectory() as folder:
            doc, found, _ = self.detector_in(Path(folder) / "cache", Path(folder) / "packaged", b"a partial download", b"another")
            self.assertIsNone(found)
            self.assertEqual(doc.flags, ["photo_detector_unavailable"])

    def test_a_page_asked_about_twice_is_looked_at_once(self):
        detector, found = pieces.Detector.__new__(pieces.Detector), np.zeros((400, 600), np.float32)
        found[50:58, 100:400] = 0.9
        page, other = Image.new("L", (600, 400), 255), Image.new("L", (600, 400), 254)
        with mock.patch.object(pieces.Detector, "probabilities", return_value=(found, (1.0, 1.0))) as looked:
            first = detector.find(page)
            wanted = [piece.width for piece in first]
            first.pop().width = 0  # what a caller does to its pieces is its own
            self.assertEqual([piece.width for piece in detector.find(page.convert("RGB"))], wanted)
            self.assertEqual(looked.call_count, 1)
            detector.find(other)
            self.assertEqual(looked.call_count, 2)

    def test_another_file_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.onnx"
            path.write_bytes(b"not the detector")
            with self.assertRaises(pieces.Unavailable):
                pieces.Detector(path, models.PHOTO_DETECTOR.sha256)

    def test_the_download_keeps_the_detector_under_its_own_suffix(self):
        data = b"made up detector"
        from dataclasses import replace

        model = replace(models.PHOTO_DETECTOR, sha256=hashlib.sha256(data).hexdigest(), size=len(data))
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict("os.environ", {"HEOCR_MODELS": folder}), \
                mock.patch.object(models, "PHOTO_DETECTOR", model), \
                mock.patch("heocr.models.urllib.request.urlopen", return_value=BytesIO(data)):
            path = models.download(model.name)
            self.assertEqual((path.name, path.read_bytes()), ("ppocrv5_mobile_det.onnx", data))


if __name__ == "__main__":
    unittest.main()
