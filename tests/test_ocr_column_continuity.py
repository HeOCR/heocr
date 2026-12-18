"""Synthetic two-column scan regressions. See scripts/check_knesset_order.py for the local replay."""

import unittest
from unittest.mock import patch

import numpy as np

from heocr.ocr import ordernet
from heocr.pdf import scantables
from heocr.pdf.tables import Rule
from tests.synth.column_continuity import agenda, line, prose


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
