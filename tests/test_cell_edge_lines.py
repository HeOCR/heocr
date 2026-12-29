"""A stroke at the side of a ruled cell can bridge two printed lines."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image, ImageDraw

from heocr.contract import Document
from heocr.ocr.tesseract import OcrLine, OcrResult, Tesseract
from heocr.pdf.ocrtables import CELL_PSM, LINE_PSM, cell_crop, cell_lines
from heocr.pdf.reader import _ocr_tables


class CellEdgeLinesTest(unittest.TestCase):
    def read(self, *, second=True, bridge=True, mirror=False):
        image = Image.new("L", (900, 120), 255)
        pen = ImageDraw.Draw(image)
        pen.rectangle((0, 0, 899, 119), outline=0, width=2)
        for y in ([20, 78] if second else [20]):
            for x in range(55, 415, 24):
                pen.rectangle((x, y, x + 14, y + 18), outline=0, width=3)
        # The inset clips the hook. Following it out picks up a long vertical stroke.
        pen.line((13, 30, 5, 30, 5, 85 if bridge else 37), fill=0, width=2)
        if not second:
            pen.ellipse((220, 80, 222, 82), fill=0)
        if mirror:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        box = [0, 0, 225, 30]
        plain = cell_crop(image, box, 4)
        whole = cell_crop(image, box, 4, whole=True)
        self.assertGreater(whole.width, plain.width)
        self.assertEqual(cell_lines(plain), 2)
        self.assertEqual(cell_lines(whole), 1 if bridge else 2)

        batch = []

        def recognize(crop, dpi, psm):
            self.assertEqual(batch, [(crop.size, dpi, psm)])
            self.assertEqual(crop.size, whole.size)
            if psm == LINE_PSM:
                return OcrResult([OcrLine("x", [45, 12, 410, 89])])
            self.assertEqual(psm, CELL_PSM)
            return OcrResult([OcrLine("Rates", [45, 12, 410, 30]), OcrLine("15% 25% 60%", [45, 70, 410, 89])])

        engine = Mock(spec=Tesseract, _ahead={}, psm=3, lang="eng", route=None, version="fixture")
        engine.read_ahead.side_effect = lambda items: batch.extend((c.size, dpi, mode) for c, dpi, mode in items)
        engine.made_ahead.return_value = None
        engine.recognize.side_effect = recognize
        cell = dict(box=box, col=0, placeholder=False, colspan=1, rowspan=1)
        grid = SimpleNamespace(bbox=box, flags=[], rows=[[cell]])
        doc = Document("0" * 64, 1, "pdf", "fixture")
        (table,), _ = _ocr_tables(doc, 0, engine, image, 4, [grid])
        return table.cells[0][0]

    def test_both_lines_survive_widening_on_either_side(self):
        for mirror in (False, True):
            with self.subTest(mirror=mirror):
                cell = self.read(mirror=mirror)
                self.assertEqual(cell.text, "Rates\n15% 25% 60%")
                self.assertIn("ocr_cell_edge_lines", cell.flags)

    def test_a_speck_is_not_a_second_line(self):
        cell = self.read(second=False)
        self.assertEqual(cell.text, "x")
        self.assertNotIn("ocr_cell_edge_lines", cell.flags)

    def test_separate_lines_already_use_block_mode(self):
        cell = self.read(bridge=False)
        self.assertEqual(cell.text, "Rates\n15% 25% 60%")
        self.assertNotIn("ocr_cell_edge_lines", cell.flags)
