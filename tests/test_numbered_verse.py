"""Invented piece readings. Coordinates in pixels, printed rules in points."""

import unittest

from heocr.ocr.tesseract import OcrLine, OcrWord
from heocr.pdf.ocrrows import table_rows
from heocr.pdf.tables import Rule


class NumberedVerse(unittest.TestCase):
    def lines(self, *, stop="׃", number="8", middle="", edge="עָנָן", shift=True):
        lines = []
        for i, row in enumerate([
            ["שָׁקַט" + stop, middle, "בַּבֹּקֶר 7"],
            ["נָח" + ("" if shift else stop), "הַיָּם" + stop if shift else "", f"{edge} {number}"],
            ["עָבַר", "" if shift else "יוֹם", "מֵעַל"],
        ]):
            for j, text in enumerate(row):
                if text:
                    x, y = 360 - 160 * j, 40 + 30 * i
                    box = [x, y, x + 100, y + 20]
                    words = [OcrWord(word, [x + 45 * k, y, x + 45 * k + 42, y + 20], 95)
                             for k, word in enumerate(text.split())]
                    lines.append(OcrLine(text, box, words=words))
        return lines

    def grids(self, lines, rules=((), ())):
        return table_rows(lines, 2, True, cell_lines=True, rulings=lambda: rules)

    def test_verse_keeps_original_lines_for_reading_order(self):
        for stop in ("׃", ":"):
            lines = self.lines(stop=stop)
            original = [line.text for line in lines]
            self.assertEqual(self.grids(lines), [])
            self.assertEqual([line.text for line in lines], original)

    def test_keep_data_and_ambiguous_rows(self):
        for changes in (dict(number="9"), dict(stop=""), dict(edge="ענן"), dict(middle="15"),
                        dict(edge=""), dict(shift=False)):
            with self.subTest(changes=changes):
                self.assertEqual(len(self.grids(self.lines(**changes))), 1)

    def test_dividers_are_evidence_for_the_table(self):
        for rules in (([Rule(33, 15, 240)], []), ([], [Rule(80, 15, 70)])):
            self.assertEqual(len(self.grids(self.lines(), rules)), 1)
        self.assertEqual(self.grids(self.lines(), ([], [Rule(195, 15, 70)])), [])

    def test_leave_other_paths_alone(self):
        lines = self.lines()
        self.assertEqual(len(table_rows(lines, 2, True, cell_lines=True)), 1)
        self.assertEqual(len(table_rows(lines, 2, False, cell_lines=True, rulings=lambda: ([], []))), 1)
        self.assertEqual(len(table_rows(lines, 2, True, rulings=lambda: ([], []))), 1)
