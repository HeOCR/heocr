"""The phone apps serve the segmenter network and the line reader themselves (no ONNX Runtime for Python)."""
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from heocr import handwriting_page as hp


class FakeSession:
    """Answers like the network: four heat maps at a quarter of the input size, all quiet."""

    def __init__(self):
        self.calls = []

    def run(self, names, feeds, *extra):
        image = feeds["image"]
        self.calls.append(image.shape)
        return [np.full((1, 4, -(-image.shape[2] // 4), -(-image.shape[3] // 4)), -20.0, dtype=np.float32)]


class PhoneRuntimeTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(hp.register_phone_runtime, None)
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        folder = Path(self.folder.name)
        (folder / "seg.ort").write_bytes(b"segmenter")
        (folder / "reader.ort").write_bytes(b"reader")
        self.session, self.reader = FakeSession(), object()
        self.runtime = hp.PhoneRuntime(
            folder / "seg.ort", hashlib.sha256(b"segmenter").hexdigest(), lambda path: self.session,
            folder / "reader.ort", hashlib.sha256(b"reader").hexdigest(), lambda: self.reader)

    def test_registered_runtime_gives_the_guarded_route(self):
        hp.register_phone_runtime(self.runtime)
        config = hp.manuscript_config()
        self.assertEqual((config.segmenter, config.mode), ("kraken-own", "guarded"))
        self.assertEqual(config.segmenter_model, self.runtime.segmenter_model)
        self.assertEqual(config.provenance()["segmenter_sha256"], "sha256:" + self.runtime.segmenter_sha256)
        self.assertEqual(config.provenance()["reader_sha256"], "sha256:" + self.runtime.reader_sha256)

    def test_segmenter_and_reader_come_from_the_runtime(self):
        from PIL import Image

        hp.register_phone_runtime(self.runtime)
        config = hp.manuscript_config()
        segmenter = hp.load_segmenter(config)
        self.assertEqual(segmenter.segment(Image.new("RGB", (100, 140), "white")), [])
        self.assertEqual(self.session.calls, [(1, 3, 1800, 1285)])
        self.assertIs(hp.load_line_reader(config.reader_model, config.reader_sha256), self.reader)

    def test_a_wrong_pin_is_refused(self):
        from heocr.handwriting_seg_onnx import OnnxBllaSegmenter

        with self.assertRaises(ValueError):
            OnnxBllaSegmenter(self.runtime.segmenter_model, "0" * 64, session=self.session)


if __name__ == "__main__":
    unittest.main()
