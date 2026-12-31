"""Invented cell readings and ink, with no model files or external OCR."""

import unittest
from types import SimpleNamespace

from PIL import Image, ImageDraw

from heocr import models
from heocr.ocr import crnn, table_signs
from tests.test_cell_points import Unsure, cells


class TableSignsTest(unittest.TestCase):
    def test_only_keep_range_with_ink_and_matching_endpoints(self):
        crop = Image.new("L", (100, 30), 255)
        pen = ImageDraw.Draw(crop)
        for x in (8, 22, 68, 82):
            pen.rectangle((x, 5, x + 7, 24), 0)
        self.assertEqual(table_signs.check(crop, "37 62", "37–62"), ("37 62", True))
        pen.rectangle((39, 14, 60, 16), 0)
        self.assertEqual(table_signs.check(crop, "37 62", "37–62"), ("37–62", False))
        self.assertEqual(table_signs.check(crop, "37 63", "37–62")[0], "37 63")
        self.assertEqual(table_signs.check(crop, "37\n62", "37–62"), ("37\n62", False))

    def test_faint_minus_inside_a_ruled_cell(self):
        crop = Image.new("L", (100, 30), 255)
        pen = ImageDraw.Draw(crop)
        pen.rectangle((30, 5, 38, 24), 0)
        self.assertEqual(table_signs.check(crop, "3", "3", isolated=True), ("3", False))
        pen.rectangle((14, 14, 25, 15), 190)
        self.assertEqual(table_signs.check(crop, "3", "3", isolated=True), ("3", True))

    def test_tall_leading_glyph_warns_without_inventing_a_sign(self):
        crop = Image.new("L", (80, 40), 255)
        pen = ImageDraw.Draw(crop)
        for x in (4, 20, 36):
            pen.rectangle((x, 4, x + 10, 23), 0)
        self.assertEqual(table_signs.check(crop, "572", "572"), ("572", False))
        pen.rectangle((4, 23, 14, 28), 0)
        self.assertEqual(table_signs.check(crop, "572", "572"), ("572", True))

    def test_missing_sign_or_leading_digit_keeps_the_warning(self):
        crop = Image.new("L", (100, 30), 255)
        for chosen, first in (("544", "§44"), ("§29", "§§29"), ("607", "6.07"), ("23", "-23"), ("32", "132")):
            with self.subTest(first=first):
                self.assertEqual(table_signs.check(crop, chosen, first), (chosen, True))
        self.assertEqual(table_signs.check(crop, "B7 report", "B8 report"), ("B7 report", False))

    def test_a_ruling_is_not_evidence_of_a_lost_one(self):
        crop = Image.new("L", (100, 30), 255)
        pen = ImageDraw.Draw(crop)
        pen.rectangle((19, 4, 29, 25), 0)
        pen.line((3, 0, 3, 29), 0)
        self.assertEqual(table_signs.check(crop, "7", "17"), ("7", False))
        self.assertEqual(table_signs.check(crop, "7", "7", "17"), ("7", False))
        self.assertEqual(table_signs.check(crop, "7", "§7"), ("7", True))

    def test_ordinary_disagreement_is_not_a_sign_warning(self):
        crop = Image.new("L", (100, 30), 255)
        for chosen, other in (("68", "88"), ("24", "4"), ("7,052", "7.052"),
                              ("2345", "2.345"), ("48", "48-"), ("32", "132 cats")):
            with self.subTest(other=other):
                self.assertEqual(table_signs.check(crop, chosen, other), (chosen, False))
                self.assertEqual(table_signs.check(crop, chosen, chosen, other), (chosen, False))

    def test_rejected_range_can_warn_but_cannot_replace_the_first_reading(self):
        crop = Image.new("L", (100, 30), 255)
        ImageDraw.Draw(crop).rectangle((20, 12, 80, 15), 0)
        self.assertEqual(table_signs.check(crop, "3762", "3762", "37–62"), ("3762", True))
        self.assertEqual(table_signs.check(crop, "3762", "62–37"), ("3762", True))
        self.assertEqual(table_signs.check(crop, "3762", "3762", "62–37"), ("3762", True))

    def test_reuse_low_confidence_reading_only_for_the_shipped_table_reader(self):
        image, lines = cells(["34"])
        piece = lines[0]
        table = SimpleNamespace(rows=[[[piece]]], row_major=False)
        for pin in ("other", models.TABLE_LINE_READER.sha256):
            reader = Unsure(["3–4"])
            reader.sha256 = pin
            doc = SimpleNamespace(_crnn=reader, _deadline=None)
            found = crnn.read_row_tables(doc, image, [table])
            self.assertEqual(reader.asked, 1)
            if pin == models.TABLE_LINE_READER.sha256:
                text, note, _ = found[id(piece)]
                self.assertIsNone(text)
                self.assertTrue(note[table_signs.FLAG])
                self.assertEqual((note["first"], note["second"]), ("34", "3–4"))
            else:
                self.assertEqual(found, {})
