"""The handwriting segmenter on ONNX Runtime: model pin, route selection without Kraken, and the post-processing."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import MagicMock, patch

from heocr import handwriting_page as hp

LITE = all(find_spec(name) is not None for name in ("numpy", "onnxruntime"))


def only(names: set[str]):
    return lambda name, *a, **k: object() if name in names else None


class OnnxSegmenterPinTest(unittest.TestCase):
    def test_onnx_file_is_a_pinned_download_of_the_same_repo(self):
        from heocr import models

        model = models.HANDWRITING_SEGMENTER_ONNX
        self.assertFalse(model.bundled)
        self.assertEqual((model.licence, model.suffix), ("Apache-2.0", ".onnx"))
        self.assertEqual(model.public_id, "heocr-seg-handwriting-onnx-v1")
        self.assertIs(models.other_files()[model.name], model)
        self.assertIn("HeOCR/heocr-seg-handwriting/resolve/" + model.hf_revision, model.url)

    def test_kraken_wins_when_present_and_onnx_runs_without_it(self):
        from heocr.models import HANDWRITING_SEGMENTER, HANDWRITING_SEGMENTER_ONNX

        with patch("importlib.util.find_spec", return_value=object()):
            config = hp.manuscript_config()
        self.assertEqual((Path(config.segmenter_model).name, config.segmenter_sha256),
                         (hp.SEGMENTER_FILE, HANDWRITING_SEGMENTER.sha256))
        lite = {"numpy", "onnxruntime"}
        with patch("importlib.util.find_spec", side_effect=only(lite)):
            config = hp.manuscript_config()
        self.assertEqual((config.segmenter, config.mode, Path(config.segmenter_model).name, config.segmenter_sha256),
                         ("kraken-own", "guarded", hp.SEGMENTER_ONNX_FILE, HANDWRITING_SEGMENTER_ONNX.sha256))

    def test_no_route_without_kraken_and_without_the_lite_packages(self):
        for missing in ("onnxruntime", "numpy"):
            have = {"numpy", "onnxruntime"} - {missing}
            with patch("importlib.util.find_spec", side_effect=only(have)):
                self.assertIsNone(hp.manuscript_config(), missing)

    def test_config_accepts_an_onnx_model_for_kraken_own(self):
        sha = "a" * 64
        config = hp.HandwritingPageConfig("kraken-own", segmenter_model=Path("seg.onnx"), segmenter_sha256=sha)
        self.assertEqual(config.segmenter_model.suffix, ".onnx")
        with self.assertRaises(ValueError):
            hp.HandwritingPageConfig("kraken-own", segmenter_model=Path("seg.bin"), segmenter_sha256=sha)

    def test_loader_picks_the_onnx_class_by_suffix_and_the_fetch_by_flavour(self):
        config = hp.HandwritingPageConfig("kraken-own", segmenter_model=Path("seg.onnx"), segmenter_sha256="b" * 64)
        with patch("heocr.handwriting_seg_onnx.OnnxBllaSegmenter") as onnx:
            hp.load_segmenter(config)
        onnx.assert_called_once_with(Path("seg.onnx"), "b" * 64)
        from heocr import models

        with patch.object(models, "locate", return_value=Path("x.onnx")) as locate:
            hp._fetch_segmenter(None, onnx=True)
        locate.assert_called_once_with(models.HANDWRITING_SEGMENTER_ONNX)

    def test_a_wrong_hash_is_refused_before_loading(self):
        from heocr.handwriting_seg_onnx import OnnxBllaSegmenter

        with tempfile.TemporaryDirectory() as tmp, patch.dict("sys.modules", {"onnxruntime": MagicMock()}):
            path = Path(tmp, "seg.onnx")
            path.write_bytes(b"not a model")
            with self.assertRaises(ValueError):
                OnnxBllaSegmenter(path, hashlib.sha256(b"other").hexdigest())


@unittest.skipUnless(LITE, "needs numpy and onnxruntime")
class LinesAcrossTest(unittest.TestCase):
    def test_segmenter_does_not_reserve_a_cpu_arena(self):
        from heocr.handwriting_seg_onnx import OnnxBllaSegmenter

        model = Path(__file__)
        with patch("heocr._onnx.runtime") as runtime:
            ort = runtime.return_value
            ort.__version__ = "stub"
            ort.SessionOptions.return_value.enable_cpu_mem_arena = True
            OnnxBllaSegmenter(model, hashlib.sha256(model.read_bytes()).hexdigest())
        options = ort.InferenceSession.call_args.args[1]
        self.assertIs(options.enable_cpu_mem_arena, False)

    def segmenter(self, ends, shapes):
        import numpy as np
        from heocr._onnx import runtime

        onnxruntime = runtime()

        from heocr.handwriting_seg_onnx import OnnxBllaSegmenter

        class Session:
            def run(self, _names, feed, _options=None):
                _, _, height, width = feed["image"].shape
                shapes.append((width, height))
                maps = np.full((1, 4, height // 4, width // 4), -8.0, dtype=np.float32)
                for row, end in enumerate(ends):  # baselines from a tenth of the width to ``end``, one under another
                    y, x0, x1 = 10 + 14 * row, width // 40, int(end * width / 4)
                    maps[0, 2, y:y + 2, x0:x1] = 8.0
                    maps[0, 0, y - 1:y + 3, x0 - 1:x0 + 2] = 8.0
                    maps[0, 1, y - 1:y + 3, x1 - 2:x1 + 1] = 8.0
                return [maps]

        segmenter = OnnxBllaSegmenter.__new__(OnnxBllaSegmenter)
        segmenter.session, segmenter._ort = Session(), onnxruntime
        return segmenter

    def test_only_lines_over_the_share_count_and_the_page_is_made_small(self):
        from PIL import Image

        shapes = []
        segmenter = self.segmenter((.6, .7, .2, .15), shapes)
        self.assertEqual(segmenter.lines_across(Image.new("L", (2400, 1600), 255), .25), 2)
        self.assertEqual(segmenter.lines_across(Image.new("L", (1600, 2400), 255), .25), 2)
        self.assertEqual(shapes, [(600, 400), (400, 600)])

    def test_a_network_outside_this_process_gives_no_answer(self):
        from PIL import Image

        segmenter = self.segmenter((.6,), [])
        segmenter._ort = None
        self.assertIsNone(segmenter.lines_across(Image.new("L", (2400, 1600), 255), .25))


@unittest.skipUnless(LITE, "needs numpy and onnxruntime")
class OnnxPostProcessingTest(unittest.TestCase):
    def test_a_drawn_baseline_becomes_one_line_with_a_polygon(self):
        import numpy as np
        from PIL import Image, ImageDraw

        from heocr.handwriting_seg_onnx import OnnxBllaSegmenter

        class Session:
            def run(self, _names, feed):
                _, _, height, width = feed["image"].shape
                maps = np.full((1, 4, height // 4, width // 4), -8.0, dtype=np.float32)
                rows = slice(height // 8 - 2, height // 8 + 2)  # a baseline across the middle of the page
                maps[0, 2, rows, 20:width // 4 - 20] = 8.0
                maps[0, 0, rows, width // 4 - 40:width // 4 - 20] = 8.0  # start separator at the right (RTL)
                maps[0, 1, rows, 20:40] = 8.0
                return [maps]

        segmenter = object.__new__(OnnxBllaSegmenter)
        segmenter.session = Session()
        image = Image.new("L", (900, 1200), 255)
        ImageDraw.Draw(image).line([(60, 600), (840, 600)], fill=0, width=9)
        lines = segmenter.segment(image.convert("RGB"))
        self.assertEqual(len(lines), 1)
        x0, y0, x1, y1 = lines[0].bbox
        self.assertTrue(x0 < 120 and x1 > 780 and y0 < 600 < y1, lines[0].bbox)

    def test_upsampling_is_nearest_like_torch(self):
        import numpy as np

        out = np.arange(2 * 3, dtype=np.float32).reshape(1, 2, 3)
        rows = (np.arange(5) * out.shape[1] // 5).astype(np.intp)
        cols = (np.arange(7) * out.shape[2] // 7).astype(np.intp)
        up = out[:, rows][:, :, cols]
        self.assertEqual(up.shape, (1, 5, 7))
        self.assertEqual(up[0, 4, 6], out[0, 1, 2])


@unittest.skipUnless(LITE, "needs numpy and onnxruntime")
class BllaPrimitivesTest(unittest.TestCase):
    def test_skeleton_of_a_bar_is_one_line_in_the_middle(self):
        import numpy as np

        from heocr.handwriting_blla import _skeletonize

        bar = np.zeros((30, 80), dtype=bool)
        bar[10:21, 5:75] = True
        skeleton = _skeletonize(bar)
        rows = np.nonzero(skeleton)[0]
        self.assertTrue(8 <= rows.min() and rows.max() <= 22)
        self.assertEqual(int(skeleton[:, 40].sum()), 1)

    @unittest.skipUnless(find_spec("skimage") is not None, "scikit-image gives the reference")
    def test_skeleton_and_douglas_peucker_agree_with_scikit_image(self):
        import numpy as np
        from skimage.measure import approximate_polygon
        from skimage.morphology import skeletonize

        from heocr.handwriting_blla import _simplify, _skeletonize

        rng = np.random.default_rng(3)
        blobs = np.zeros((120, 160), dtype=bool)
        for _ in range(12):
            r, c = rng.integers(10, 110), rng.integers(10, 150)
            blobs[max(r - 4, 0):r + 5, max(c - 30, 0):c + 31] |= True
        np.testing.assert_array_equal(_skeletonize(blobs), skeletonize(blobs))
        path = np.cumsum(rng.normal(size=(300, 2)) * 2, axis=0)
        np.testing.assert_allclose(_simplify(path, 3), approximate_polygon(path, 3))

    def test_flood_fill_joins_the_two_ends_of_an_l_shaped_skeleton(self):
        import numpy as np

        from heocr.handwriting_blla import _skeleton_paths

        skeleton = np.zeros((20, 20), dtype=bool)
        skeleton[5, 3:15] = True
        skeleton[5:12, 14] = True
        paths = _skeleton_paths(skeleton, np.array([[5, 3], [11, 14]]))
        self.assertEqual(len(paths), 1)
        self.assertEqual({tuple(paths[0][0]), tuple(paths[0][-1])}, {(5, 3), (11, 14)})
        self.assertTrue(skeleton[tuple(paths[0].T)].all())

    def test_vectorize_lines_finds_a_drawn_baseline_and_orients_it(self):
        import numpy as np

        from heocr.handwriting_blla import vectorize_lines

        maps = np.zeros((3, 200, 400), dtype=np.float32)
        maps[2, 98:103, 30:370] = 1.0
        maps[0, 90:110, 20:60] = 1.0  # a start separator on the left
        maps[1, 90:110, 340:380] = 1.0
        lines = vectorize_lines(maps)
        self.assertEqual(len(lines), 1)
        (x0, y0), (x1, y1) = lines[0][0], lines[0][-1]
        self.assertTrue(x0 < 45 and x1 > 355 and abs(y0 - 100) < 4 and abs(y1 - 100) < 4, lines[0])

    def test_rays_stop_one_pixel_before_a_line_and_run_on_without_one(self):
        import numpy as np

        from heocr.handwriting_blla import _first_hits

        origins = np.array([[0.0, 0.0], [20.0, 0.0]])
        ends = np.array([[0.0, 10.0], [20.0, 10.0]])
        hits = _first_hits(origins, ends, [np.array([[-5.0, 5.0], [5.0, 5.0]])])
        np.testing.assert_allclose(hits[0], [0.0, 4.0])
        np.testing.assert_allclose(hits[1], [20.0, 10.0])

    def test_offset_polyline_moves_sideways_and_refuses_to_fold(self):
        import numpy as np

        from heocr.handwriting_blla import _offset_polyline

        line = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
        np.testing.assert_allclose(_offset_polyline(line, 4, "right")[:, 1], [-4, -4, -4])
        np.testing.assert_allclose(_offset_polyline(line, 4, "left")[:, 1], [4, 4, 4])
        hairpin = np.array([[0.0, 0.0], [10.0, 0.0], [9.0, 2.0]])
        self.assertIsNone(_offset_polyline(hairpin, 4, "left"))

    def test_clip_keeps_only_the_part_inside_the_regions(self):
        import numpy as np

        from heocr.handwriting_blla import _clip_to_region

        wide = np.array([[10, 10], [90, 10], [90, 50], [10, 50]])
        region = np.array([[0, 0], [50, 0], [50, 60], [0, 60]])
        clipped = _clip_to_region(wide, (region, region))
        self.assertTrue(clipped[:, 0].max() <= 51 and clipped[:, 0].min() >= 9 and clipped[:, 1].min() >= 9)
        self.assertTrue((clipped[0] == clipped[-1]).all())

    def test_region_membership_uses_the_middle_of_the_baseline(self):
        from heocr.handwriting_blla import is_in_region

        ring = [[0, 0], [100, 0], [100, 100], [0, 100], [0, 0]]
        self.assertTrue(is_in_region([[10, 50], [90, 50]], ring))
        self.assertFalse(is_in_region([[60, 150], [190, 150]], ring))

    def test_a_line_between_two_others_gets_a_polygon_between_them(self):
        import numpy as np

        from heocr.handwriting_blla import line_polygon

        features = np.full((300, 400), 0.1, dtype=np.float32)
        middle = [[50, 150], [350, 150]]
        others = [[[50, 100], [350, 100]], [[50, 200], [350, 200]]]
        polygon = np.array(line_polygon(middle, others, features))
        self.assertEqual(polygon.ndim, 2)
        self.assertTrue(polygon[:, 1].min() > 100 and polygon[:, 1].max() < 200, polygon[:, 1].tolist())
        self.assertTrue(polygon[:, 0].min() <= 52 and polygon[:, 0].max() >= 348)


@unittest.skipUnless(LITE and find_spec("scipy") is not None, "needs SciPy for the fast path")
class BllaScipyAndNumpyPathsAgreeTest(unittest.TestCase):
    """The module uses SciPy when it imports and NumPy functions otherwise; both must give the same results."""

    def both(self, function, *args, **kwargs):
        import heocr.handwriting_blla as blla

        results = []
        for use_scipy in (True, False):
            old, blla.USE_SCIPY = blla.USE_SCIPY, use_scipy
            try:
                results.append(function(*args, **kwargs))
            finally:
                blla.USE_SCIPY = old
        return results

    def setUp(self):
        import numpy as np

        self.rng = np.random.default_rng(5)
        self.image = self.rng.random((60, 70)).astype(np.float32)

    def test_gaussian_filters(self):
        import numpy as np

        from heocr.handwriting_blla import gaussian

        for sigma, orders, mode, truncate in ((0.5, (0, 0), "reflect", 4.0), (2.1, (1, 0), "constant", 8), (4.6, (0, 2), "constant", 8)):
            fast, plain = self.both(gaussian, self.image, sigma, orders, mode, truncate)
            np.testing.assert_allclose(plain, fast, atol=2e-6)

    def test_other_filters(self):
        import numpy as np

        from heocr.handwriting_blla import _chessboard_distance, _erode, _label8, _maximum_filter, _neighbour_sum, _warp_nearest

        mask = self.image > 0.8
        fast, plain = self.both(_maximum_filter, self.image, 20)
        np.testing.assert_array_equal(fast, plain)
        (fast_labels, fast_blobs), (labels, blobs) = self.both(_label8, mask)
        np.testing.assert_array_equal(fast_labels, labels)
        self.assertEqual([i for i, _ in fast_blobs], [i for i, _ in blobs])
        self.assertTrue(all((a == b).all() for (_, a), (_, b) in zip(fast_blobs, blobs)))
        for function, argument in ((_chessboard_distance, ~(self.image > 0.97)), (_neighbour_sum, mask)):
            fast, plain = self.both(function, argument)
            np.testing.assert_array_equal(fast, plain)
        fast, plain = self.both(_erode, mask, 2)
        np.testing.assert_array_equal(fast, plain)
        matrix, offset = np.array([[0.9137, -0.3071], [0.3071, 0.9137]]), np.array([4.3137, -7.7291])
        fast, plain = self.both(_warp_nearest, self.image, matrix, offset, (80, 90), -1.0)
        np.testing.assert_array_equal(fast, plain)

    def test_a_drawn_page_gives_the_same_baselines_and_regions(self):
        import numpy as np

        from heocr.handwriting_blla import vectorize_lines, vectorize_regions

        maps = np.zeros((4, 300, 400), dtype=np.float32)
        for row in (60, 140, 220):
            maps[2, row - 2:row + 3, 30:370] = 1.0
            maps[0, row - 10:row + 10, 20:50] = 1.0
        maps[2, 100:200, 200:203] = 0.6
        maps[3, 20:280, 10:390] = 1.0
        fast, plain = self.both(vectorize_lines, maps[:3], text_direction="horizontal", threshold=0.17)
        self.assertEqual(fast, plain)
        self.assertTrue(len(fast) >= 3)
        fast, plain = self.both(vectorize_regions, maps[3])
        self.assertEqual(fast, plain)


if __name__ == "__main__":
    unittest.main()
