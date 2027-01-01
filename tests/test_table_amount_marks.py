"""Warnings for marks missing from isolated amounts on a scan."""

from io import BytesIO
import unittest
from unittest.mock import Mock, patch

from PIL import Image

import heocr
from tests.test_numeric_grid import rows
from tests.test_plusminus import cell


class AmountMarksTest(unittest.TestCase):
    def test_the_sheet_names_only_the_cells_with_a_conflicting_mark(self):
        image = Image.new("L", (2880, 1920), 255)
        result = rows()
        examples = [("+", "1.23"), ("-", "1.23"), ("", "123"), ("+", "-1.23"),
                    ("+", "+1.23"), ("-", "1.23-"), ("", "1.23")]
        for i, line in enumerate(result.lines):
            for j, word in enumerate(line.words):
                word.bbox = [v * 3 for v in word.bbox]
                if i == 4 and 1 <= j <= len(examples):
                    sign, word.text = examples[j - 1]
                    crop = cell(sign, "lead", height=24, ruled=False)
                    image.paste(crop, (word.bbox[0] - 50, word.bbox[1] - 22))
            line.bbox = [v * 3 for v in line.bbox]
            line.text = " ".join(w.text for w in line.words)
        stream = BytesIO()
        image.save(stream, "PNG", dpi=(300, 300))
        engine = Mock(lang="heb", psm=3, version="invented", route=None, failures=0)
        engine.recognize.return_value = result
        with patch("heocr.pdf.numeric_lattice.bundled", return_value=None), \
             patch("heocr.pdf.reader.engine_for", return_value=engine), \
             patch("heocr.pdf.numeric_grid.prepare", return_value=(image, image, 0)):
            doc = heocr.extract(stream.getvalue(), ocr_numeric_grid=True, ocr_scan_tables=False,
                                ocr_try_turns=False, ocr_photo_pieces=False, ocr_line_reader=False,
                                check_numbers=False)
        table, = [b for b in doc.blocks if b.kind == "table"]
        self.assertIn("ocr_numeric_grid", table.flags)
        self.assertIn("ocr_table_amount_marks", doc.pages[0].flags)
        self.assertEqual(doc.pages[0].signals["ocr_table_amount_marks"], 4)
        warned = [c for row in table.cells for c in row if "table_cell_amount_unsure" in c.flags]
        self.assertCountEqual([c.text for c in warned], [text for _, text in examples[:4]])
        self.assertCountEqual([u.bbox for u in doc.unread if u.reason == "table_cell_amount_unsure"],
                              [c.bbox for c in warned])
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_only_visible_isolated_marks_count(self):
        from heocr.ocr.amount_marks import conflict

        self.assertEqual(conflict(cell("-", "lead", soft=1.1), "123"), "sign and decimal point")
        self.assertEqual(conflict(cell("+", "lead", faint=True), "1.23"), "sign")
        self.assertEqual(conflict(cell(), "1 23"), "decimal point")
        for text in ("", "1.23", "1,23", "123 kg", "1:23", "1–23", "1234"):
            with self.subTest(text=text):
                self.assertIsNone(conflict(cell(), text))
        self.assertIsNone(conflict(cell(digits=4), "1234"))  # a thousands separator
        self.assertIsNone(conflict(cell(), "-1.23"))  # absence is inconclusive
        self.assertIsNone(conflict(cell("-", "lead"), "1.23−"))
        self.assertIsNone(conflict(Image.new("L", (200, 80), 255), "123"))

    def test_ruled_table_uses_the_scan_before_the_grid_is_masked(self):
        from heocr.contract import Block, Cell
        from tests.test_ocr_tables import XS, YS, px, scan, scan_png

        image = scan([[None] * 3 for _ in range(3)])
        image.paste(cell("+", "lead", height=20, ruled=False), (px(XS[1] + 10), px(YS[1] + 5)))
        box = [XS[1], YS[1], XS[2], YS[2]]
        table = Block(kind="table", source="ocr", page=0, bbox=[XS[0], YS[0], XS[-1], YS[-1]],
                      flags=["ruled_table"], cells=[[Cell("1.23", bbox=box)]])
        engine = Mock(lang="heb", psm=3, version="invented", route=None, failures=0)
        with patch("heocr.pdf.reader.engine_for", return_value=engine), \
             patch("heocr.pdf.reader._ocr_tables", return_value=([table], 4)):
            doc = heocr.extract(scan_png(image), ocr_scan_tables=False, ocr_try_turns=False,
                                ocr_photo_pieces=False, ocr_line_reader=False, check_numbers=False)
        self.assertIn("ocr_rest_blank", doc.pages[0].flags)
        self.assertEqual(doc.pages[0].signals.get("ocr_table_amount_marks"), 1)
        self.assertEqual([u.bbox for u in doc.unread if u.reason == "table_cell_amount_unsure"], [box])
