"""The phone apps serve the segmenter network and the line reader themselves (no ONNX Runtime for Python)."""
import hashlib
import tempfile
import unittest
from dataclasses import replace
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
        hp.register_phone_runtime(replace(self.runtime, segmenter_height=1600))
        self.session.calls.clear()
        hp.load_segmenter(hp.manuscript_config()).segment(Image.new("RGB", (100, 140), "white"))
        self.assertEqual(self.session.calls, [(1, 3, 1600, 1142)])
        self.assertIs(hp.load_line_reader(config.reader_model, config.reader_sha256), self.reader)

    def test_no_model_means_the_phone_reader(self):
        # The competing page arm ("ruled") names no reader model.
        arm = hp.HandwritingPageConfig("ruled", mode="competing", rectify=True)
        hp.register_phone_runtime(self.runtime)
        self.assertIs(hp.load_line_reader(arm.reader_model, arm.reader_sha256), self.reader)
        self.assertEqual(arm.provenance()["reader_sha256"], "sha256:" + self.runtime.reader_sha256)

    def test_the_phone_reader_has_its_own_limit_on_ruled_sheets(self):
        arm = hp.HandwritingPageConfig("ruled", mode="competing", rectify=True)
        self.assertEqual(hp.sheet_line_confidence(arm), hp.LINE_CONFIDENT)
        hp.register_phone_runtime(self.runtime)
        self.assertEqual(hp.sheet_line_confidence(arm), .75)
        self.assertEqual(hp.sheet_line_confidence(replace(arm, reader_model=self.runtime.reader_model,
                                                          reader_sha256=self.runtime.reader_sha256)), .75)
        other = replace(arm, reader_model=Path("other.onnx"), reader_sha256=self.runtime.reader_sha256)
        self.assertEqual(hp.sheet_line_confidence(other), hp.LINE_CONFIDENT)
        hp.register_phone_runtime(replace(self.runtime, sheet_line_confidence=.9))
        self.assertEqual(hp.sheet_line_confidence(arm), .9)

    def test_without_a_phone_runtime_the_bundled_reader_loads_as_before(self):
        from unittest import mock

        from heocr import models

        arm = hp.HandwritingPageConfig("ruled", mode="competing", rectify=True)
        hp.register_phone_runtime(self.runtime)
        hp.register_phone_runtime(None)
        with mock.patch.object(models, "locate", return_value=Path("bundled.onnx")) as locate, \
                mock.patch("heocr.ocr.handwriting_reader.HandwritingLineReader") as reader:
            self.assertIs(hp.load_line_reader(), reader.return_value)
        locate.assert_called_once_with(models.HANDWRITING_READER)
        data = models.bundled_dir()
        self.assertEqual(reader.call_args.args, (Path("bundled.onnx"), data / "heocr_lines_handwriting.alphabet.json",
                                                 data / "heocr_lines_handwriting.priors.json.gz"))
        self.assertEqual(reader.call_args.kwargs["model_sha256"], models.HANDWRITING_READER.sha256)
        self.assertEqual(arm.provenance()["reader_sha256"], "sha256:" + models.HANDWRITING_READER.sha256)
        self.assertEqual(arm.provenance()["reader"], models.HANDWRITING_READER.public_id)

    def test_a_wrong_pin_is_refused(self):
        from heocr.handwriting_seg_onnx import OnnxBllaSegmenter

        with self.assertRaises(ValueError):
            OnnxBllaSegmenter(self.runtime.segmenter_model, "0" * 64, session=self.session)


if __name__ == "__main__":
    unittest.main()


class LineListenerTest(unittest.TestCase):
    def tearDown(self):
        hp.register_line_listener(None)

    def run_page(self, reader):
        from PIL import Image

        class Segmenter:
            name = "test"

            def segment(self, image):
                box = lambda y: ((10, y), (90, y), (90, y + 10), (10, y + 10))
                return [hp.TextLine(((10, y + 8), (90, y + 8)), box(y)) for y in (5, 25, 45)]

        return hp.read_lines(Image.new("L", (100, 70), 255), Segmenter(), reader)

    def test_each_line_is_announced_as_it_is_read(self):
        class Reader:
            def read(self, crop):
                Reader.n = getattr(Reader, "n", 0) + 1
                if Reader.n == 2:
                    raise RuntimeError("one line fails")
                return f"line {Reader.n}", 0.9

        seen = []
        hp.register_line_listener(lambda done, total, text: seen.append((done, total, text)))
        self.run_page(Reader())
        self.assertEqual(seen, [(0, 3, ""), (1, 3, "line 1"), (2, 3, ""), (3, 3, "line 3")])

    def test_a_broken_listener_costs_no_reading(self):
        class Reader:
            def read(self, crop):
                return "ok", 1.0

        def broken(*args):
            raise ValueError("display")

        hp.register_line_listener(broken)
        self.assertEqual(len(self.run_page(Reader()).read), 3)
