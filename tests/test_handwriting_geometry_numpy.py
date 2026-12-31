"""The NumPy-only geometry helpers reproduce the SciPy calls they replaced."""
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
    def setUp(self):  # the helpers use SciPy when it imports: test the NumPy code itself
        g.USE_SCIPY = False
        self.addCleanup(setattr, g, "USE_SCIPY", True)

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


def _glyph_ink():
    """A synthetic page of 300 random small blobs in rows: enough body-sized glyphs for the score's measurements."""
    rng = np.random.default_rng(3)
    ink = np.zeros((520, 640), dtype=bool)
    for row in range(10):
        for col in range(30):
            y, x = 20 + row * 48 + int(rng.integers(-3, 4)), 10 + col * 20 + int(rng.integers(-2, 3))
            h, w = int(rng.integers(12, 20)), int(rng.integers(6, 14))
            yy, xx = np.ogrid[:h, :w]
            ink[y:y + h, x:x + w] |= ((yy - h / 2) / (h / 2)) ** 2 + ((xx - w / 2) / (w / 2)) ** 2 <= rng.uniform(.5, 1)
    return ink


@unittest.skipUnless(ndimage, "SciPy is the reference")
class BothPathsAgree(unittest.TestCase):
    def measurements(self, use_scipy):
        g.USE_SCIPY = use_scipy
        try:
            labels, glyphs = g.components(_glyph_ink())
            height = float(np.median([c.height for _, c in glyphs]))
            body = [(i, c) for i, c in glyphs if 0.62 * height <= c.height <= 1.6 * height]
            return labels, glyphs, g.baseline_residual(body, height), g.shape_novelty(labels, body)
        finally:
            g.USE_SCIPY = True

    def test_components_and_measurements_are_equal(self):
        a, b = self.measurements(True), self.measurements(False)
        self.assertGreaterEqual(len(a[1]), g.MIN_COMPONENTS)
        self.assertTrue((a[0] == b[0]).all())
        self.assertEqual([c for _, c in a[1]], [c for _, c in b[1]])
        self.assertIsNotNone(a[2])
        self.assertIsNotNone(a[3])
        self.assertAlmostEqual(a[2], b[2], places=12)
        self.assertAlmostEqual(a[3], b[3], places=12)

    def test_blur_paths_agree(self):
        a = np.random.default_rng(4).random((120, 150)).astype(np.float32) * 255
        g.USE_SCIPY = True
        with_scipy = g._gaussian_blur(a, 9)
        g.USE_SCIPY = False
        try:
            self.assertLess(np.abs(g._gaussian_blur(a, 9) - with_scipy).max(), 1e-3)
        finally:
            g.USE_SCIPY = True


class NoScipy(unittest.TestCase):
    def test_empty_page_has_no_score(self):
        self.assertIsNone(g.handwriting_score(Image.new("L", (800, 1000), 255)))

    def test_runs_without_scipy_installed(self):
        import sys
        from unittest import mock

        blocked = {name: None for name in list(sys.modules) + ["scipy", "scipy.ndimage", "scipy.spatial",
                                                              "scipy.spatial.distance"] if name.split(".")[0] == "scipy"}
        with mock.patch.dict(sys.modules, blocked):
            labels, count = g._label8(np.eye(5, dtype=bool))
            self.assertEqual(count, 1)
            self.assertEqual(g._edt(np.ones((3, 3), dtype=bool)).shape, (3, 3))
            labels, glyphs = g.components(_glyph_ink())
            self.assertGreaterEqual(len(glyphs), g.MIN_COMPONENTS)
            self.assertIsNotNone(g.shape_novelty(labels, glyphs))

    def test_shape_comparison_stays_small_in_memory(self):
        import tracemalloc
        from unittest import mock

        labels, glyphs = g.components(_glyph_ink())
        glyphs = (glyphs * (g.MAX_DESCRIPTORS // len(glyphs) + 1))[:g.MAX_DESCRIPTORS]  # as many as the largest page gives
        with mock.patch.object(g, "USE_SCIPY", False):
            tracemalloc.start()
            self.addCleanup(tracemalloc.stop)
            self.assertIsNotNone(g.shape_novelty(labels, glyphs))
            self.assertLess(tracemalloc.get_traced_memory()[1], 100e6)  # all pairs at once took 500 MB


class BlurStrips(unittest.TestCase):
    def test_numpy_blur_keeps_the_exact_sum_across_strip_edges(self):
        from unittest.mock import patch

        rng = np.random.default_rng(61)
        for h, w in ((3, 9), (64, 67), (129, 150)):
            pixels = rng.normal(size=(h, w)).astype(np.float32)
            kernel = np.exp(-.5 * np.arange(-36, 37, dtype=np.float64) ** 2 / 81)
            kernel /= kernel.sum()
            expected = pixels.astype(np.float64)
            for axis in (0, 1):
                pad = [(0, 0), (0, 0)]
                pad[axis] = (36, 36)
                full = np.pad(expected, pad, mode="symmetric")
                expected = np.zeros_like(expected)
                for i, weight in enumerate(kernel):
                    expected += weight * (full[i:i+h] if axis == 0 else full[:, i:i+w])
            with patch.object(g, "USE_SCIPY", False):
                np.testing.assert_array_equal(g._gaussian_blur(pixels, 9), expected.astype(np.float32))


if __name__ == "__main__":
    unittest.main()
