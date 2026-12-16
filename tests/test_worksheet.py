"""Compare the bundled ruled operations to the original optional backend on invented data."""
import unittest

import numpy as np

from heocr import worksheet


class WorksheetTest(unittest.TestCase):
    def test_rows(self):
        tile = np.array([[0, 80], [100, 20]], dtype=np.uint8)
        y = np.array([[-1, 0], [.5, .75], [1, 1.1]])
        np.testing.assert_array_equal(worksheet.sample_rows(tile, y), [[255, 80], [50, 35], [100, 255]])

    def test_peaks(self):
        f = np.zeros(500)
        f[1:4], f[5], f[32], f[290:294], f[292] = .9, .6, .38, .8, .85
        np.testing.assert_array_equal(worksheet.peaks(f), [2, 292])
        self.assertEqual(len(worksheet.peaks(np.zeros(100))), 0)

    def test_regions(self):
        from scipy import ndimage

        rng = np.random.default_rng(19)
        for p in (0, .05, .5, .9, 1):
            ink = rng.random((60, 110)) < p
            actual, boxes = worksheet.regions(ink)
            expected, count = ndimage.label(ink)
            self.assertEqual(len(boxes), count)
            for i, (ys, xs) in enumerate(boxes, 1):
                region = actual == i
                label = expected[region][0]
                self.assertTrue(label)
                np.testing.assert_array_equal(region, expected == label)
                self.assertEqual(ndimage.find_objects(region.astype(int))[0], (ys, xs))
        self.assertIsNone(worksheet.regions(np.indices((800, 800)).sum(axis=0) % 2 == 0))

    def test_filter_edges_and_peaks(self):
        from scipy import ndimage, signal

        rng = np.random.default_rng(12)
        a = rng.integers(0, 256, size=(200, 207), dtype=np.uint8)
        for width, origin in [(4, 1), (4, -2), (13, 0), (31, 0), (32, 0)]:
            for axis in (0, 1):
                np.testing.assert_array_equal(worksheet.extreme(a, width, axis, origin),
                                              ndimage.maximum_filter1d(a, width, axis, origin=origin))
        for n in (430, 1100, 1800):
            values = rng.random(n)
            expected, _ = signal.find_peaks(values, height=.40, distance=n * .014, prominence=.17)
            np.testing.assert_array_equal(worksheet.peaks(values), expected)
