import tempfile
from pathlib import Path
from unittest import TestCase

from PIL import Image

from heocr.ocr import line_router


class LineRouterTest(TestCase):
    def test_without_its_file_the_router_has_no_opinion(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "none.onnx"
            self.assertIsNone(line_router.scores(Image.new("L", (400, 50), 240), missing))
            self.assertFalse(line_router.handwritten_line(Image.new("L", (400, 50), 240), missing))
            self.assertFalse(line_router.plainly_print(Image.new("L", (400, 50), 240), missing))

    def test_a_file_of_another_sha256_is_not_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp) / "other.onnx"
            other.write_bytes(b"not the router")
            self.assertIsNone(line_router.scores(Image.new("L", (400, 50), 240), other))

    def test_the_crop_is_prepared_as_the_router_was_trained(self):
        wide = line_router._prepare(Image.new("L", (3000, 100), 100))
        self.assertEqual(wide.shape, (1, 1, 64, 384))
        narrow = line_router._prepare(Image.new("L", (100, 100), 100))
        self.assertEqual(narrow.shape, (1, 1, 64, 384))
        self.assertAlmostEqual(float(narrow[0, 0, 0, 0]), 100 / 255, places=5)  # padded with the crop's grey
