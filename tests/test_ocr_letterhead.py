"""Reading order of a dated Hebrew letterhead on a synthetic scan."""

import copy
import unittest
from unittest.mock import Mock, patch

import heocr
from heocr.ocr import ordernet
from heocr.ocr.letterhead import order_letterhead
from heocr.ocr.tesseract import OcrResult
from heocr.pdf import reader
from tests.synth.letterhead import row, rows, scan


class LetterheadTest(unittest.TestCase):
    def test_preserve_both_columns_and_surrounding_lines(self):
        lines = rows()
        original = copy.deepcopy(lines)
        ordered = order_letterhead(lines, 1200, 1500)
        self.assertEqual([id(item) for item in ordered], [id(lines[i]) for i in (0, 3, 4, 1, 2, 5)])
        self.assertEqual(lines, original)
        self.assertIsNone(order_letterhead(ordered, 1200, 1500))

    def test_leave_ambiguous_openings_in_model_order(self):
        for case in ("prose", "month", "other label", "addressee", "different paragraph", "extra line", "intervening",
                     "same side", "far below", "not aligned", "inserted", "body", "missing"):
            with self.subTest(case=case):
                lines = rows()
                if case == "prose":
                    lines[1] = row("יום נטיעות", 220, 95)
                elif case == "month":
                    lines[2] = row("13 שתילים 2025", 230, 130)
                elif case == "other label":
                    lines[1] = row("ט״ו עצים תשפ״ה", 220, 95)
                elif case == "addressee":
                    lines[3] = row("תכנית", 1090, 160)
                elif case == "different paragraph":
                    lines[3].paragraph = ("other", "1")
                elif case == "extra line":
                    lines.insert(5, row("עיר הגנים", 1090, 230))
                elif case == "intervening":
                    lines.append(row("הערה", 620, 160, "note"))
                elif case == "same side":
                    lines[3:5] = [row("לכבוד", 270, 160), row("ועד הבית", 270, 195)]
                elif case == "far below":
                    lines[3:5] = [row("לכבוד", 1090, 235), row("ועד הבית", 1090, 270)]
                elif case == "not aligned":
                    lines[4] = row("ועד הבית", 945, 195)
                elif case == "inserted":
                    lines[3].words[0].inserted = True
                elif case == "body":
                    for line in lines:
                        line.bbox[1] += 700
                        line.bbox[3] += 700
                else:
                    lines = lines[:4]
                self.assertIsNone(order_letterhead(lines, 1200, 1500))

    def test_two_part_month_and_no_surrounding_headings(self):
        lines = rows()[1:5]
        lines[0] = row("י׳ אדר ב׳ תשפ״ד", 220, 95)
        lines[1] = row("20 במרץ 2024", 192, 130)
        self.assertEqual(order_letterhead(lines, 1200, 1500), lines[2:] + lines[:2])

    def test_network_scan_emits_recipient_first_and_flags_page(self):
        lines = rows()
        engine = Mock(version="fixture-ocr", lang="heb", route=None)
        engine.recognize.side_effect = lambda *a, **kw: OcrResult(copy.deepcopy(lines))
        with (patch.object(reader, "engine_for", return_value=engine),
              patch.object(ordernet, "available", return_value=True),
              patch.object(ordernet, "PATH", "fixture"),
              patch.object(ordernet, "sha256", return_value="0" * 64),
              patch.object(ordernet, "LAST", {}),
              patch.object(ordernet, "in_order", side_effect=lambda found, path: found)):
            doc = heocr.extract(scan(lines), reading_order="network", check_numbers=False,
                                ocr_try_turns=False, ocr_photo_pieces=False, ocr_line_reader=False)
            rules = heocr.extract(scan(lines), reading_order="rules", check_numbers=False,
                                  ocr_try_turns=False, ocr_photo_pieces=False, ocr_line_reader=False)
        self.assertNotIn("reading_order_ocr_letterhead", rules.pages[0].flags)
        self.assertIn("reading_order_ocr_letterhead", doc.pages[0].flags)
        self.assertEqual(doc.blocks[1].text, "\n".join(lines[i].text for i in (3, 4, 1, 2)))
        self.assertEqual(heocr.validate(doc.to_dict()), [])
