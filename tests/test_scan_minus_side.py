"""An OCR table cell keeps the side of the minus seen in a made-up scan."""

import unittest

from PIL import ImageDraw

from heocr.contract import Block, Cell, Document
from heocr.ocr import amount_marks, minus_side
from heocr.repairs import repair_ocr_sign_order
from tests.test_plusminus import cell


class ScanMinusTest(unittest.TestCase):
    def read(self, image, text, *, direction="ltr", grid="ruled_table", enabled=True, flags=(), source="ocr"):
        entry = Cell(text, bbox=[0, 0, image.width / 2, image.height / 2], flags=list(flags))
        block = Block("table", cells=[[entry]], source=source, flags=[grid], page=0, direction=direction)
        doc = Document("", 0, "image", "", blocks=[block], options={"repairs": enabled})
        self.signals = {}
        amount_marks.check(doc, doc.blocks, image, 2, [], self.signals)
        self.assertEqual(entry.text, text)
        if enabled:
            repair_ocr_sign_order(doc)
        self.repairs = block.repairs
        self.unread = doc.unread
        return entry

    def test_ink_overrules_either_reader_and_keeps_the_original_reading(self):
        for grid in ("ruled_table", "ocr_numeric_grid"):
            for direction in ("rtl", "ltr"):
                with self.subTest(grid=grid, direction=direction):
                    entry = self.read(cell("-", "lead", soft=0.6), "7.84-", grid=grid, direction=direction)
                    self.assertEqual(entry.text, "-7.84")
                    self.assertEqual(entry.readings[0]["text"], "7.84-")
                    self.assertEqual(entry.normalized_number, {"digits": "7.84", "sign": "-", "unit": ""})
                    self.assertEqual(self.repairs, [{"rule": "ocr_sign_order", "from": "7.84-", "to": "-7.84", "count": 1}])
                    self.assertNotIn("_scan_minus", entry.to_dict())

    def test_accounting_minus_can_stand_after_a_decimal_in_a_hebrew_table(self):
        for raw in ("−7.84", "7.84−"):
            entry = self.read(cell("-", "trail"), raw, direction="rtl")
            self.assertEqual(entry.text, "7.84−")
            self.assertEqual(bool(self.repairs), raw != entry.text)
            self.assertEqual(self.unread, [])

    def test_keep_the_glyph_and_space(self):
        self.assertEqual(self.read(cell("-", "lead"), " 7.84 — ").text, " — 7.84 ")

    def test_unclear_sign_warns_once_and_does_not_move(self):
        both = cell("-", "lead")
        ImageDraw.Draw(both).rectangle((166, 52, 190, 56), fill=0)
        for image in (both, cell(), cell("-", "trail", digits=4)):
            entry = self.read(image, "7.84-")
            self.assertEqual(entry.text, "7.84-")
            self.assertIn(minus_side.FLAG, entry.flags)
            self.assertEqual([u.reason for u in self.unread], [minus_side.FLAG])
            self.assertEqual(self.unread[0].bbox, entry.bbox)
            self.assertEqual(self.signals[amount_marks.PAGE], 1)
            self.read(image, "7.84-", flags=[minus_side.FLAG])
            self.assertEqual(self.unread, [])

    def test_existing_cross_warning_survives(self):
        entry = self.read(cell("+", "lead"), "-7.84")
        self.assertEqual(entry.text, "-7.84")
        self.assertEqual([u.reason for u in self.unread], [amount_marks.FLAG])

    def test_leave_other_marks_and_unrelated_paths_to_their_own_checks(self):
        for text in ("7.84+", "7–84", "7.84)", "–", "-784-", "סך 784-"):
            entry = self.read(cell("-", "lead"), text)
            self.assertEqual(entry.text, text)
            self.assertNotIn(minus_side.FLAG, entry.flags)
        for options in ({"enabled": False}, {"source": "pdf"}, {"grid": "other"}, {"flags": ["redaction_box"]}):
            entry = self.read(cell("-", "lead"), "7.84-", **options)
            self.assertEqual(entry.text, "7.84-")
            self.assertEqual(self.unread, [])
