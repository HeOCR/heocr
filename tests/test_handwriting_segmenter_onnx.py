"""The handwriting segmenter on ONNX Runtime: model pin, route selection without Kraken, and the post-processing."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import MagicMock, patch

from heocr import handwriting_page as hp

LITE = all(find_spec(name) is not None for name in ("numpy", "scipy", "skimage", "shapely", "onnxruntime"))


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
        lite = {"numpy", "scipy", "skimage", "shapely", "onnxruntime"}
        with patch("importlib.util.find_spec", side_effect=only(lite)):
            config = hp.manuscript_config()
        self.assertEqual((config.segmenter, config.mode, Path(config.segmenter_model).name, config.segmenter_sha256),
                         ("kraken-own", "guarded", hp.SEGMENTER_ONNX_FILE, HANDWRITING_SEGMENTER_ONNX.sha256))

    def test_no_route_without_kraken_and_without_the_lite_packages(self):
        for missing in ("scipy", "skimage", "shapely"):
            have = {"numpy", "scipy", "skimage", "shapely", "onnxruntime"} - {missing}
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


@unittest.skipUnless(LITE, "needs numpy, scipy, scikit-image, shapely and onnxruntime")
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


if __name__ == "__main__":
    unittest.main()
