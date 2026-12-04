"""The two OCR reads must locate the same short figure before it can move."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from heocr.contract import Block, Cell, Line
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
from heocr.pdf import reader
from heocr.pdf.ocrretryfigures import UNCONFIRMED, corroborated, keep_figures


def digit(value, x, y):
    return value, 90, [x - 4, y - 4, x + 4, y + 4]


def cell(value, x, y, flags=()):
    return Cell(value, flags=list(flags), _scan_box=[x - 9, y - 5, x + 9, y + 5])


def row(value, y, flags=()):
    return [cell("ארגזים", 160, y), cell(value, 110, y, flags)]


class RetryFiguresTest(unittest.TestCase):
    def test_crop_cannot_shorten_a_complete_short_figure_in_the_retry(self):
        for protect_short, expected in ((True, "97"), (False, "7")):
            with self.subTest(protect_short=protect_short):
                box = [100, 100, 120, 115]
                word = OcrWord("97", box, 77)
                result = OcrResult([OcrLine(word.text, box, [77], words=[word])])
                with patch.object(reader, "_number_reading", return_value=("7", 93)):
                    reader._reread_number_words(SimpleNamespace(lang="eng"), None, result, 150, protect_short=protect_short)
                self.assertEqual(word.text, expected)

    def test_agreement_is_required_in_the_same_slot(self):
        figures = (digit("87", 110, 25), digit("16", 160, 25))
        raw = (("87", .97), ("18", .76))
        self.assertEqual(corroborated(figures, "87 18", raw), figures[:1])
        self.assertEqual(corroborated(figures, "16 87", raw), ())
        self.assertEqual(corroborated(figures, "87", raw), ())
        self.assertEqual(corroborated(figures, "- 87 16", raw), ())
        self.assertEqual(corroborated(figures, "87 16", (("18", .76), ("16", .96))), figures[1:])

    def test_the_better_figure_keeps_the_rebuilt_layout_and_the_two_readings(self):
        earlier = Block("text", lines=[
            Line("87", [106, 21, 114, 29], _scan_digits=(digit("87", 110, 25),), _scan_verified=True),
            Line("94", [106, 41, 114, 49], _scan_digits=(digit("94", 110, 45),), _scan_verified=True),
        ])
        source_cell = Cell("91", _scan_digits=(digit("91", 110, 65),))
        original_table = Block("table", cells=[[source_cell]])
        cells = [row("8", 25, [UNCONFIRMED]), row("", 45), row("-1", 65), row("93", 85)]
        for y, items in zip((25, 45, 65, 85), cells):
            items.append(cell("בדיקה", 210, y))
        cells[1][1] = Cell("")
        selected = Block("table", cells=cells, flags=[UNCONFIRMED])
        self.assertEqual(keep_figures([earlier, original_table], [selected]), (2, 3))
        self.assertEqual([item[1].text for item in selected.cells], ["87", "94", "-1", "93"])
        self.assertNotIn(UNCONFIRMED, selected.flags)
        self.assertEqual([(c["first"], c["second"], c["row"], c["column"])
                          for c in selected.checks["number_readings"]], [("8", "87", 0, 1), ("", "94", 1, 1)])

    def test_ambiguous_or_unverified_figures_are_left_alone(self):
        early = [Line("87", [106, 21, 114, 29], _scan_digits=(digit("87", 110, 25),)),
                 Line("94 95", [106, 41, 114, 49], _scan_verified=True,
                      _scan_digits=(digit("94", 110, 45), digit("95", 112, 45)))]
        got = Block("table", cells=[row("8", 25), row("9", 45), row("93", 85)])
        self.assertEqual(keep_figures([Block("text", lines=early)], [got]), (0, 0))
        self.assertIsNone(got.checks)
