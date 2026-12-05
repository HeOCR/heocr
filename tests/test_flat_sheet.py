"""Photographed sheets made flat before they are read (heocr.ocr.flatsheet). Made-up grids and texts."""

import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

from heocr.ocr import flatsheet
from heocr.ocr.pieces import Piece
from tests import test_photo_pieces as photo


def grid_of(size, place, rows=45, columns=31):
    """Where the points of the flat sheet lie: ``place(u, v)`` with both from 0 to 1, in shares of the photo."""
    return np.array([[place(j / (columns - 1), i / (rows - 1)) for j in range(columns)] for i in range(rows)]) * (np.array(size) - 1)


def bent(u, v):
    return 0.1 + 0.8 * u, 0.15 + 0.7 * v + 0.08 * u * u * (1 - v)


class Session:
    """Stands in for the network: the grid as it gives it, from -1 to 1."""

    def __init__(self, grid, size):
        self.out = (grid / (np.array(size) - 1) * 2 - 1).transpose(2, 0, 1)[None].astype(np.float32)

    def get_inputs(self):
        return [mock.Mock()]

    def run(self, names, feed):
        (pixels,) = feed.values()
        assert pixels.shape == (1, 3, flatsheet.SIZE[1], flatsheet.SIZE[0]) and 0 <= pixels.min() and pixels.max() <= 1
        return [self.out]


def flattener(size, place=bent):
    made = flatsheet.Flattener.__new__(flatsheet.Flattener)
    made._session = Session(grid_of(size, place), size)
    return made


class FlatSheetTest(unittest.TestCase):
    SIZE = 1200, 1600

    def test_a_mark_on_the_photo_is_where_the_flat_image_says(self):
        image = Image.new("L", self.SIZE, 240)
        pen = ImageDraw.Draw(image)
        for u, v in ((0.2, 0.3), (0.8, 0.1), (0.5, 0.9)):
            x, y = (a * (b - 1) for a, b in zip(bent(u, v), self.SIZE))
            pen.ellipse((x - 12, y - 12, x + 12, y + 12), fill=0)
        for photo_image in (image, image.convert("RGB")):
            sheet = flattener(self.SIZE).flat(photo_image)
            self.assertEqual(sheet.image.size, self.SIZE)
            dark = np.asarray(sheet.image.convert("L")) < 100
            for u, v in ((0.2, 0.3), (0.8, 0.1), (0.5, 0.9)):
                x, y = u * (self.SIZE[0] - 1), v * (self.SIZE[1] - 1)
                self.assertTrue(dark[round(y), round(x)])
                for got, want in zip(sheet.back(x, y), (a * (b - 1) for a, b in zip(bent(u, v), self.SIZE))):
                    self.assertAlmostEqual(got, want, delta=1.0)

    def test_a_long_box_on_a_bent_sheet_goes_around_the_whole_line(self):
        sheet = flattener(self.SIZE).flat(Image.new("L", self.SIZE, 240))
        x0, y0, x1, y1 = sheet.box_back([0, 400, 1199, 430])
        self.assertAlmostEqual(x0, 0.1 * 1199, delta=1)
        self.assertAlmostEqual(x1, 0.9 * 1199, delta=1)
        self.assertAlmostEqual(y0, sheet.back(0, 400)[1], delta=1)
        self.assertAlmostEqual(y1, sheet.back(1199, 430)[1], delta=1)

    def test_a_point_outside_is_taken_to_the_edge(self):
        sheet = flattener(self.SIZE).flat(Image.new("L", self.SIZE, 240))
        self.assertEqual(sheet.back(-50, 9999), sheet.back(0, 1599))

    def test_a_sheet_that_lies_flat_or_only_tilts_is_left_alone(self):
        for place in (lambda u, v: (0.1 + 0.8 * u, 0.1 + 0.8 * v), lambda u, v: (0.1 + 0.7 * u + 0.05 * v, 0.1 + 0.7 * v + 0.12 * u)):
            self.assertIsNone(flattener(self.SIZE, place).flat(Image.new("L", self.SIZE, 240)))

    def test_without_the_model_the_photo_is_read_as_it_is(self):
        doc = mock.Mock(_ocr_engines={}, flags=[], components={})
        with mock.patch("heocr.models.locate", side_effect=flatsheet_error()):
            self.assertIsNone(flatsheet.flattener_for(doc))
            self.assertIsNone(flatsheet.flattener_for(doc))
        self.assertEqual(doc.flags, ["sheet_flattener_unavailable"])


def flatsheet_error():
    from heocr.models import ModelError

    return ModelError("not here")


class FlatPhotoTest(photo.ReaderTest):
    """A whole photo, with a detector and a reader that are made up."""

    def test_the_lines_are_found_on_the_flat_sheet_and_their_boxes_lie_on_the_photo(self):
        seen = []

        def found(image):
            seen.append(np.asarray(image.convert("L")).copy())
            return [Piece((600, 400 + 60 * k), 900, 30, 0.0) for k in range(3)]

        with mock.patch.object(photo, "FLATTENER", flattener((1200, 1600))):
            doc = self.extract(found, photo.Reader(["ראשונה אחת", "שנייה שתיים", "שלישית שלוש"]))
        self.assertEqual(len(seen), 2)  # once to see how the photo stands, once on the flat sheet
        self.assertFalse(np.array_equal(*seen))
        page = doc.pages[0]
        self.assertIn("ocr_sheet_flattened", page.flags)
        lines = [line for block in doc.blocks for line in block.lines]
        self.assertEqual([line.text for line in lines], ["ראשונה אחת", "שנייה שתיים", "שלישית שלוש"])
        sheet = flattener((1200, 1600)).flat(Image.new("L", (1200, 1600), 240))
        scale = page.width / 1200
        for k, line in enumerate(lines):
            for got, want in zip(line.bbox, sheet.box_back([150, 385 + 60 * k, 1050, 415 + 60 * k])):
                self.assertAlmostEqual(got, want * scale, delta=1.0)


# The inherited tests run in their own module.
for _name in [name for name in dir(photo.ReaderTest) if name.startswith("test_")]:
    setattr(FlatPhotoTest, _name, None)


if __name__ == "__main__":
    unittest.main()
