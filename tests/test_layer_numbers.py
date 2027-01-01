"""Read the numbers of a searchable scan in their own cells, with OCR disabled."""

import unittest
from unittest.mock import patch

import heocr
from tests.synth.layer_numbers import sheet


class LayerNumbers(unittest.TestCase):
    def test_layer_and_order(self):
        for angle in (0, 1.5, -1.5):
            with self.subTest(angle=angle):
                doc = heocr.extract(sheet(angle=angle), ocr=False)
                table, = [b for b in doc.blocks if b.kind == "table"]
                self.assertEqual(table.source, "text_layer")
                self.assertEqual(len(table.cells), 8)
                for r, row in enumerate(table.cells):
                    cells = sorted(row, key=lambda c: c.bbox[0])
                    self.assertEqual([c.text for c in cells], [str(1000 + 10 * r + c) for c in range(6)])
                self.assertNotIn("coverage_mismatch", doc.pages[0].flags)
                self.assertEqual([b.text for b in doc.blocks if b.kind != "table"], ["Orders", "End"])

    def test_uncertain_layout_keeps_every_byte(self):
        for args in (dict(rules=False), dict(vertical=51), dict(offset=35), dict(boxed=True)):
            with self.subTest(**args):
                data = sheet(**args)
                with patch("heocr.pdf.layer_numbers.recover", return_value=None):
                    before = heocr.extract(data, ocr=False)
                self.assertEqual(before.to_json(), heocr.extract(data, ocr=False).to_json())

    def test_split_amount(self):
        from PIL import Image, ImageDraw

        from heocr.pdf.layer_numbers import recover
        from heocr.pdf.lines import Atom

        # Fix the internal space at four points. A substitute PDF font can
        # otherwise make it wide enough to look like two separate amounts.
        scan = Image.new("L", (900, 1200), 255)
        for y in (195, 825):
            ImageDraw.Draw(scan).line((90, y, 810, y), fill=0, width=3)
        atoms = []
        for r in range(8):
            for c in range(6):
                text = "2 13" if (r, c) == (3, 2) else str(1000 + 10 * r + c)
                for k, ch in enumerate(text):
                    x, y = 38 + 39 * c + 4 * k, 85 + 24 * r
                    atoms.append(Atom(ch, x, y, x + 4, y + 10, 10, len(atoms)))
        segment, = recover(lambda: (scan, 3), atoms, 0, rtl=True, repairs_on=True)
        table = segment.block
        row = sorted(table.cells[3], key=lambda c: c.bbox[0])
        self.assertEqual(row[2].text.replace(" ", ""), "213")

    def test_existing_region_table_bypasses_recovery(self):
        from heocr.contract import Block, Cell

        def found(doc, index, *args, **kwargs):
            doc.blocks.append(Block("table", cells=[[Cell("408")]], page=index))
            return {"image_regions_ocr": 1, "image_regions_unread": 0, "image_region_tables": 1}

        with (patch("heocr.pdf.reader._ocr_regions", side_effect=found),
              patch("heocr.pdf.layer_numbers.recover") as probe):
            heocr.extract(sheet(), ocr=False)
            probe.assert_not_called()

    def test_keep_text_already_placed_by_region_reader(self):
        from heocr.contract import Block

        def found(doc, index, *args, **kwargs):
            doc.blocks.insert(1, Block("paragraph", text="Invoice", bbox=[40, 48, 130, 62], page=index,
                                       flags=["from_image_region", "reading_order_region_placed"]))
            return {"image_regions_ocr": 1, "image_regions_unread": 0, "image_regions_placed": 1}

        with patch("heocr.pdf.reader._ocr_regions", side_effect=found):
            doc = heocr.extract(sheet(), ocr=False)
        self.assertEqual([b.kind if b.cells else b.text for b in doc.blocks], ["Orders", "Invoice", "table", "End"])

    def test_visible_text_over_image(self):
        with patch("heocr.pdf.layer_numbers.recover") as probe:
            heocr.extract(sheet(foreground=True), ocr=False)
            probe.assert_not_called()

    def test_invisible_layer_over_image(self):
        # This path runs only after the ordinary digit check keeps an all-number layer.
        with patch("heocr.pdf.reader._layer_digits", return_value=(1.0, 192, 99.0)):
            doc = heocr.extract(sheet(invisible=True), ocr=False)
        self.assertIn("ocr_layer_kept_by_digits", doc.pages[0].flags)
        table, = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual(table.source, "text_layer")
        self.assertEqual(sorted(c.text for c in table.cells[0]), [str(1000 + i) for i in range(6)])
