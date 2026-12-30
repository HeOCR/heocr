"""Photographed sheets made flat before they are read (heocr.ocr.flatsheet). Made-up grids and texts."""

import hashlib
import unittest
from pathlib import Path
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

    def test_flattener_does_not_reserve_a_cpu_arena(self):
        model = Path(__file__)
        with mock.patch("heocr._onnx.runtime") as runtime:
            ort = runtime.return_value
            ort.SessionOptions.return_value.enable_cpu_mem_arena = True
            flatsheet.Flattener(model, hashlib.sha256(model.read_bytes()).hexdigest())
        options = ort.InferenceSession.call_args.args[1]
        self.assertIs(options.enable_cpu_mem_arena, False)

    @staticmethod
    def on_flat(sheet, u, v):
        """Where a point of the sheet, from 0 to 1 both ways, lies on the flat image, which has a margin around the sheet."""
        rows, columns = 45, 31
        (down, across), size = flatsheet.AROUND, sheet.image.size
        return (across + u * (columns - 1)) / (columns - 1 + 2 * across) * (size[0] - 1), (down + v * (rows - 1)) / (rows - 1 + 2 * down) * (size[1] - 1)

    def test_a_mark_on_the_photo_is_where_the_flat_image_says(self):
        image = Image.new("L", self.SIZE, 240)
        pen = ImageDraw.Draw(image)
        for u, v in ((0.2, 0.3), (0.8, 0.1), (0.5, 0.9)):
            x, y = (a * (b - 1) for a, b in zip(bent(u, v), self.SIZE))
            pen.ellipse((x - 12, y - 12, x + 12, y + 12), fill=0)
        for photo_image in (image, image.convert("RGB")):
            sheet = flattener(self.SIZE).flat(photo_image)
            dark = np.asarray(sheet.image.convert("L")) < 100
            for u, v in ((0.2, 0.3), (0.8, 0.1), (0.5, 0.9)):
                x, y = self.on_flat(sheet, u, v)
                self.assertTrue(dark[round(y), round(x)])
                for got, want in zip(sheet.back(x, y), (a * (b - 1) for a, b in zip(bent(u, v), self.SIZE))):
                    self.assertAlmostEqual(got, want, delta=1.0)

    def test_a_long_box_on_a_bent_sheet_goes_around_the_whole_line(self):
        sheet = flattener(self.SIZE).flat(Image.new("L", self.SIZE, 240))
        (left, top), (right, bottom) = self.on_flat(sheet, 0, 0.25), self.on_flat(sheet, 1, 0.27)
        x0, y0, x1, y1 = sheet.box_back([left, top, right, bottom])
        self.assertAlmostEqual(x0, 0.1 * 1199, delta=1)
        self.assertAlmostEqual(x1, 0.9 * 1199, delta=1)
        self.assertAlmostEqual(y0, sheet.back(left, top)[1], delta=1)
        self.assertAlmostEqual(y1, sheet.back(right, bottom)[1], delta=1)

    def test_text_beside_the_sheet_the_network_sees_is_on_the_flat_image_too(self):
        image = Image.new("L", self.SIZE, 240)
        x, y = 0.05 * 1199, 0.5 * 1599  # the network's sheet begins at 0.1
        ImageDraw.Draw(image).ellipse((x - 12, y - 12, x + 12, y + 12), fill=0)
        sheet = flattener(self.SIZE).flat(image)
        dark = np.argwhere(np.asarray(sheet.image) < 100)
        self.assertGreater(len(dark), 100)
        for got, want in zip(sheet.back(*dark.mean(0)[::-1]), (x, y)):
            self.assertAlmostEqual(got, want, delta=2)

    def test_a_point_outside_is_taken_to_the_edge(self):
        sheet = flattener(self.SIZE).flat(Image.new("L", self.SIZE, 240))
        self.assertEqual(sheet.back(-50, 9999), sheet.back(0, sheet.image.height - 1))

    def test_a_sheet_that_lies_flat_or_only_tilts_is_left_alone(self):
        for place in (lambda u, v: (0.1 + 0.8 * u, 0.1 + 0.8 * v), lambda u, v: (0.1 + 0.7 * u + 0.05 * v, 0.1 + 0.7 * v + 0.12 * u)):
            self.assertIsNone(flattener(self.SIZE, place).flat(Image.new("L", self.SIZE, 240)))

    def test_the_network_is_asked_only_when_the_lines_found_run_in_different_directions(self):
        level = [Piece((500, 100 + 50 * k), 800, 30, 0.01 * (k % 2)) for k in range(8)]
        self.assertFalse(flatsheet.may_bend(level))
        self.assertFalse(flatsheet.may_bend(level[:2] + [Piece((500, 600), 40, 30, 0.5)]))  # short pieces say nothing
        self.assertTrue(flatsheet.may_bend([Piece((500, 100 + 50 * k), 800, 30, 0.02 * k) for k in range(8)]))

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

    SIZE = 1200, 1600
    TEXTS = ["ראשונה אחת 4731", "שנייה שתיים", "שלישית שלוש"]

    def read(self, lies, flat):
        """The photo with ``lies`` lines found as it lies and ``flat`` on the flat sheet, each a text. Returns what the detector saw too."""
        seen = []

        def found(image):
            seen.append(image.size)
            lines = lies if len(seen) == 1 else flat
            return [Piece((image.width / 2, 400 + 60 * k), 900, 30, 0.0) for k in range(len(lines))]

        # The lines' directions are made up here: the cheap look (``may_bend``) has its own test.
        with mock.patch.object(photo, "FLATTENER", flattener(self.SIZE)), mock.patch.object(flatsheet, "may_bend", return_value=True):
            return self.extract(found, photo.Reader([*lies, *flat])), seen

    def test_the_surer_reading_of_the_flat_sheet_stays_and_its_boxes_lie_on_the_photo(self):
        doc, seen = self.read(self.TEXTS[:1], self.TEXTS)
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0], self.SIZE)
        self.assertGreater(seen[1], self.SIZE)  # with a margin around the sheet
        page = doc.pages[0]
        self.assertIn("ocr_sheet_flattened", page.flags)
        lines = [line for block in doc.blocks for line in block.lines]
        self.assertEqual([line.text for line in lines], self.TEXTS)
        sheet = flattener(self.SIZE).flat(Image.new("L", self.SIZE, 240))
        scale, middle = page.width / self.SIZE[0], sheet.image.width / 2
        for k, line in enumerate(lines):
            for got, want in zip(line.bbox, sheet.box_back([middle - 450, 385 + 60 * k, middle + 450, 415 + 60 * k])):
                self.assertAlmostEqual(got, want * scale, delta=1.0)

    def test_a_photo_whose_lines_run_level_is_read_once(self):
        seen = []

        def found(image):
            seen.append(image.size)
            return [Piece((600, 400 + 60 * k), 900, 30, 0.0) for k in range(3)]

        flat = flattener(self.SIZE)
        with mock.patch.object(photo, "FLATTENER", flat), mock.patch.object(flat, "grid", side_effect=AssertionError("asked")):
            doc = self.extract(found, photo.Reader(self.TEXTS))
        self.assertEqual(len(seen), 1)
        self.assertNotIn("ocr_sheet_flattened", doc.pages[0].flags)

    def test_the_photo_as_it_lies_stays_when_the_flat_sheet_reads_no_better(self):
        for flat in (self.TEXTS, self.TEXTS[:2], []):
            doc, seen = self.read(self.TEXTS, flat)
            self.assertEqual(len(seen), 2)
            self.assertNotIn("ocr_sheet_flattened", doc.pages[0].flags)
            self.assertEqual([line.text for block in doc.blocks for line in block.lines], self.TEXTS)
            self.assertAlmostEqual(doc.blocks[0].lines[0].bbox[1], 385 * doc.pages[0].width / self.SIZE[0], delta=1.0)


# The inherited tests run in their own module.
for _name in [name for name in dir(photo.ReaderTest) if name.startswith("test_")]:
    setattr(FlatPhotoTest, _name, None)


if __name__ == "__main__":
    unittest.main()
