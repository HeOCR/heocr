"""The NumPy-only geometry helpers reproduce the SciPy calls they replaced."""
import ast
import inspect
import unittest

import numpy as np
from PIL import Image

from heocr import handwriting_geometry as g

try:
    from scipy import ndimage
except ImportError:  # SciPy is only the reference here
    ndimage = None


def _ink():
    rng = np.random.default_rng(1)
    ink = ndimage.gaussian_filter(rng.random((300, 340)), 2) > 0.52
    ink[:, 100] = True
    return ink


@unittest.skipUnless(ndimage, "SciPy is the reference")
class MatchesScipy(unittest.TestCase):
    def test_gaussian_blur(self):
        a = np.random.default_rng(2).random((200, 230)).astype(np.float32) * 255
        self.assertLess(np.abs(g._gaussian_blur(a, 9) - ndimage.gaussian_filter(a, 9)).max(), 1e-3)

    def test_label8(self):
        ink = _ink()
        labels, count = g._label8(ink)
        expected, expected_count = ndimage.label(ink, structure=np.ones((3, 3)))
        self.assertEqual(count, expected_count)
        self.assertTrue((labels == expected).all())

    def test_edt(self):
        ink = _ink()
        self.assertLess(np.abs(g._edt(ink) - ndimage.distance_transform_edt(ink)).max(), 1e-9)

    def test_boxes(self):
        labels, count = g._label8(_ink())
        for box, found in zip(g._find_boxes(labels, count), ndimage.find_objects(labels)):
            self.assertEqual(tuple(box), (found[0].start, found[0].stop, found[1].start, found[1].stop))


class NoScipy(unittest.TestCase):
    def test_empty_page_has_no_score(self):
        self.assertIsNone(g.handwriting_score(Image.new("L", (800, 1000), 255)))

    def test_module_imports_no_scipy(self):
        tree = ast.parse(inspect.getsource(g))
        modules = {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        modules |= {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        self.assertNotIn("scipy", modules)


if __name__ == "__main__":
    unittest.main()
