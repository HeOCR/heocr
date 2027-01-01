"""Synthetic two-column scan regressions. See scripts/check_knesset_order.py for the local replay."""

import unittest
from unittest.mock import patch

import numpy as np

from heocr.ocr import ordernet
from heocr.pdf import scantables
from heocr.pdf.tables import Rule
from tests.synth.column_continuity import agenda, line, prose, short_columns


class HeadingTest(unittest.TestCase):
    def predict(self, lines):
        pieces = [ordernet._Piece(row, i, row.words) for i, row in enumerate(lines)]
        pieces[3:4] = [ordernet._Piece(lines[3], 3, words) for words in (lines[3].words[:2], lines[3].words[2:])]
        scores = np.full((8, 8), 4.0)
        with (patch.object(ordernet, "cut", return_value=(pieces, 20)),
              patch.object(ordernet, "scores", return_value=(scores, scores)),
              patch.object(ordernet, "best_order", return_value=[3, 5, 6, 7, 0, 1, 2, 4])):
            return ordernet.in_order(lines, "unused")

    def test_finish_upper_left_before_spanning_title_and_lower_right(self):
        lines = ([prose(920, y) for y in (30, 60, 90)] + agenda()
                 + [prose(480, y) for y in (190, 220, 250)])
        expected = [id(w) for row in lines for w in row.words]
        # Both neighbouring columns support a cut in an ordinary title space.
        # Reproduce the model's jump, including the undisturbed outer runs.
        pieces, _ = ordernet.cut(lines)
        self.assertEqual([p.number for p in pieces], [*range(7), *range(6, 13)])
        scores = np.full((14, 14), 4.0)
        order = [0, 1, 2, 6, 8, 9, 10, 3, 4, 5, 7, 11, 12, 13]
        with (patch.object(ordernet, "scores", return_value=(scores, scores)),
              patch.object(ordernet, "best_order", return_value=order)):
            output = ordernet.in_order(lines, "unused")
        self.assertEqual([id(row) for row in output], [id(row) for row in lines])
        self.assertEqual([id(w) for row in output for w in row.words], expected)

    def test_leave_split_rows_and_ambiguous_overlap_alone(self):
        for case in ("wide", "overlap", "flush"):
            with self.subTest(case=case):
                rows = agenda(60 if case == "wide" else 14)
                if case == "overlap":
                    rows[2] = prose(480, 132)
                if case == "flush":
                    rows[:3] = [line(("פסקה", 320, 480), y=y) for y in (30, 60, 90)]
                result = self.predict(rows)
                self.assertEqual(len(result), 8)
                self.assertEqual(result[0].words, rows[3].words[:2])


class IntactHeadingTest(unittest.TestCase):
    # The network reads the whole title and next right column before the
    # short upper left. The two outside runs should not move.
    jump = [0, 1, 2, 6, 7, 8, 9, 3, 4, 5, 10, 11, 12]

    def predict(self, rows, order):
        pieces, _ = ordernet.cut(rows)
        self.assertEqual([p.number for p in pieces], list(range(len(rows))))
        scores = np.full((len(rows), len(rows)), 4.0)
        with (patch.object(ordernet, "scores", return_value=(scores, scores)),
              patch.object(ordernet, "best_order", return_value=order.copy())):
            return ordernet.in_order(rows, "unused")

    def test_whole_heading_after_short_left_column(self):
        rows = short_columns()
        # Even a short last line belongs to the upper column.
        rows[5] = line(("סוף", 434, 480), y=90)
        expected = [id(w) for row in rows for w in row.words]
        result = self.predict(rows, self.jump)
        self.assertEqual([id(row) for row in result], [id(row) for row in rows])
        self.assertEqual([id(w) for row in result for w in row.words], expected)

    def test_ambiguous_crossings_retain_model_order(self):
        for case in ("one column", "overlap", "mixed", "reordered", "no lower left", "no upper right",
                     "sidebar", "narrow", "too few lines"):
            with self.subTest(case=case):
                rows, order = short_columns(), self.jump.copy()
                if case == "one column":
                    rows[6] = line(("שאלה", 664, 740), ("נוספת", 580, 657), y=140)
                if case == "overlap":
                    rows[5] = prose(480, 130)
                if case == "mixed":
                    order[5], order[7] = order[7], order[5]
                if case == "reordered":
                    order[7], order[8] = order[8], order[7]
                if case == "no lower left":
                    rows, order = rows[:10], order[:10]
                if case == "no upper right":
                    rows, order = rows[3:], [i - 3 for i in order[3:]]
                if case == "sidebar":
                    rows[10] = prose(920, 260)
                if case == "narrow":
                    rows[6] = line(("ב.", 506, 520), ("דיון", 480, 500), y=140)
                if case == "too few lines":
                    rows.pop(5)
                    order = [0, 1, 2, 5, 6, 7, 8, 3, 4, 9, 10, 11]
                result = self.predict(rows, order)
                self.assertEqual([id(row) for row in result], [id(rows[i]) for i in order])


class InterruptedColumnsTest(unittest.TestCase):
    @staticmethod
    def columns():
        return [prose(x, 30 * i) for x in (920, 480) for i in range(12)]

    def predict(self, rows, order):
        scores = np.full((len(rows), len(rows)), 4.0)
        with (patch.object(ordernet, "scores", return_value=(scores, scores)),
              patch.object(ordernet, "best_order", return_value=order.copy())):
            result = ordernet.in_order(rows, "unused")
        indices = {id(row): i for i, row in enumerate(rows)}
        return [indices[id(row)] for row in result]

    def test_complete_the_right_column_before_starting_the_left(self):
        # A notice in two parts, with its last lines scattered among left-column items.
        order = [*range(6), *range(12, 16), 6, 7, 9, *range(16, 20), 8, 10, 11, *range(20, 24)]
        self.assertEqual(self.predict(self.columns(), order), list(range(24)))

    def test_put_a_detached_middle_run_back_without_undoing_other_swaps(self):
        order = [1, 0, 2, *range(6, 24), 3, 4, 5]
        self.assertEqual(self.predict(self.columns(), order), [1, 0, *range(2, 24)])

    def test_do_not_move_an_interval_starting_halfway_through_a_line(self):
        rows = self.columns()
        pieces, height = ordernet.cut(rows)
        pieces[3:4] = [ordernet._Piece(rows[3], 3, words) for words in (rows[3].words[:2], rows[3].words[2:])]
        order = [*range(4), *range(7, len(pieces)), 4, 5, 6]
        original = order.copy()
        ordernet._finish_right_column(rows, pieces, order, height)
        self.assertEqual(order, original)

    def test_keep_uncertain_or_unrelated_jumps(self):
        for case in ("footer", "disjoint", "title", "offset", "figures", "upward", "neighbours"):
            with self.subTest(case=case):
                rows = self.columns()
                late = [3, 4, 5]
                if case == "footer":
                    late = [9, 10, 11]
                elif case == "disjoint":
                    late = [3, 5, 6]
                elif case == "title":
                    rows[1] = line(("כותרת", 365, 645), y=30)
                elif case == "offset":
                    rows[12] = prose(480, -90)
                elif case == "figures":
                    rows[12:] = [line(("123", 350, 480), y=30 * i) for i in range(12)]
                elif case == "upward":
                    rows[3], rows[4] = rows[4], rows[3]
                order = [i for i in range(24) if i not in late] + late
                if case == "neighbours":
                    order[1], order[2] = order[2], order[1]
                self.assertEqual(self.predict(rows, order), order)


class ProseTest(unittest.TestCase):
    def test_tight_leading_does_not_turn_two_columns_into_a_table(self):
        # The running head forms a short first row. Twelve close-set lines
        # collapse to one apparent cell per column in the second row.
        lines = [line(("עמוד", 870, 930), y=20), line(("כותרת", 390, 490), y=20)]
        for x in (945, 475):
            lines.extend(prose(x, 80 + 26 * i) for i in range(12))
        box = [55, 10, 970, 415]
        self.assertIsNone(scantables.build(lines, box, 1.0, True))
        # A real column rule is independent evidence for a two-cell layout.
        ruled = scantables.build(lines, box, 1.0, True, rulings=([], [Rule(510, 10, 415)]))
        self.assertIsNotNone(ruled)
        self.assertEqual(len(ruled.rows[0]), 2)

    def test_keep_short_answer_pairs(self):
        rows = [line(("תשובה", x - 110, x), y=y) for y in range(40, 480, 40) for x in (930, 470)]
        self.assertIsNotNone(scantables.build(rows, [60, 15, 970, 510], 1.0, True))
