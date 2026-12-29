"""The specialist should see paper around a touching figure, without taking neighbouring ink."""

import unittest
from types import SimpleNamespace

from PIL import Image, ImageDraw

from heocr.ocr import crnn
from tests.test_cell_points import cells


class CropReader(crnn.CrnnReader):
    def __init__(self, retry="12.7"):
        self.sizes = []
        self.alphabet = tuple("0123456789.")
        self.retry = retry

    def read_many(self, crops, **kwargs):
        self.sizes.extend(c.size for c in crops)
        return [crnn.LineReading("2.7" if crop.width == 46 else self.retry, confidence=.99) for crop in crops]


class TableAmountCropTest(unittest.TestCase):
    def test_only_the_single_amount_in_a_table_gets_the_extra_paper(self):
        image, lines = cells(["12.7", "item 8", "20"])
        image.paste(255, (0, 0, image.width, image.height))
        pen = ImageDraw.Draw(image)
        for y in (9, 49):
            pen.rectangle((17, y, 28, y + 19), fill=0)
        pen.rectangle((20, 93, 28, 103), fill=0)
        reader = CropReader()
        doc = SimpleNamespace(_crnn=reader, _deadline=None)
        crnn.reread_lines(doc, image, lines)
        self.assertEqual(reader.sizes, [(46, 20)] * 3)
        reader.sizes.clear()
        result = crnn.reread_lines(doc, image, lines, cells=[0, 1, 2])
        self.assertEqual(reader.sizes, [(46, 20)] * 3 + [(49, 26)])
        self.assertEqual(result[0].text, "12.7")
        doc._crnn = CropReader(retry="92.7")
        self.assertEqual(crnn.reread_lines(doc, image, lines[:1], cells=[0])[0].text, "2.7")

    def test_trailing_digit_needs_new_paper_and_confirmation(self):
        image, lines = cells(["2.74"])
        image.paste(255, (0, 0, *image.size))
        reader = CropReader(retry="2.74")
        doc = SimpleNamespace(_crnn=reader, _deadline=None)
        self.assertEqual(crnn.reread_lines(doc, image, lines, cells=[0])[0].text, "2.7")
        image.paste(0, (52, 13, 63, 25))
        self.assertEqual(crnn.reread_lines(doc, image, lines, cells=[0])[0].text, "2.74")

    def test_neighbour_rule_corner_and_page_edge_bound_the_margin(self):
        image = Image.new("RGB", (26, 18), "white")
        pen = ImageDraw.Draw(image)
        pen.rectangle((2, 2, 23, 15), outline="black")
        box = (2, 2, 24, 16)
        self.assertEqual(crnn._pad_figure(image, box), (0, 0, 26, 18))
        pen.line((1, 0, 1, 17), fill="gray")
        pen.point((24, 1), fill="black")
        pen.point((12, 16), fill="black")
        self.assertEqual(crnn._pad_figure(image, box), (2, 2, 26, 16))
        page = image.crop(box)
        self.assertEqual(crnn._pad_figure(page, (0, 0, *page.size)), (0, 0, *page.size))
