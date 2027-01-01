"""Large page buffers may go away, but the network inputs and cache hits must stay the same."""

import hashlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from heocr import _onnx, cli
from heocr.handwriting_seg_onnx import OnnxBllaSegmenter
from heocr.ocr import flatsheet, pieces


class WorkspaceTests(unittest.TestCase):
    def test_pressure_relief_only_when_available(self):
        with patch.object(_onnx, "_pressure_relief", return_value=None):
            _onnx.release_workspace()
            self.assertTrue(_onnx.use_arena())
        release = Mock()
        with patch.object(_onnx, "_pressure_relief", return_value=release):
            self.assertFalse(_onnx.use_arena())
            _onnx.release_workspace()
            release.assert_called_once_with(None, 0)

    def test_memory_message_without_traceback(self):
        for error in (MemoryError(), self.native_failure()):
            with patch.object(cli, "_run_with_signals", side_effect=error), patch("sys.stderr", new=io.StringIO()) as err:
                self.assertEqual(cli.main([]), 1)
                self.assertIn("Not enough memory", err.getvalue())
                self.assertNotIn("Traceback", err.getvalue())
        with patch.object(cli, "_run_with_signals", side_effect=ValueError("file std::bad_alloc")):
            with self.assertRaises(ValueError):
                cli.main([])

    @staticmethod
    def native_failure():
        failure = type("Fail", (RuntimeError,), {"__module__": "onnxruntime.capi.onnxruntime_pybind11_state"})
        return failure("private path: std::bad_alloc")

    def test_optional_handwriting_pass_explains_allocation_failure(self):
        from PIL import Image

        reader = OnnxBllaSegmenter.__new__(OnnxBllaSegmenter)
        reader.session = Mock()
        reader.session.run.side_effect = self.native_failure()
        with self.assertLogs("heocr.handwriting_seg_onnx", "WARNING") as log, self.assertRaises(RuntimeError):
            reader._maps(Image.new("L", (16, 32)), 32)
        self.assertIn("Not enough memory", log.output[0])
        self.assertNotIn("private path", log.output[0])

    def test_rgb_digest_across_strip_boundaries(self):
        from PIL import Image

        page = Image.new("L", (51, 257), 244)
        page.putpixel((10, 127), 0)
        reader = pieces.Detector.__new__(pieces.Detector)
        reader.probabilities = Mock(return_value=(None, None))
        with patch.object(pieces, "pieces_in", return_value=[]):
            reader.find(page)
            rgb = page.convert("RGB")
            self.assertEqual(reader._last[0], (page.size, hashlib.blake2b(rgb.tobytes(), digest_size=16).digest()))
            reader.find(rgb)
            self.assertEqual(reader.probabilities.call_count, 1)
            rgb.putpixel((10, 256), (243, 244, 244))
            reader.find(rgb)
            self.assertEqual(reader.probabilities.call_count, 2)

    def test_grey_resize_matches_expanding_rgb_first(self):
        import numpy as np
        from PIL import Image

        page = Image.fromarray(np.random.default_rng(84).integers(256, size=(947, 601), dtype=np.uint8))
        rgb = page.convert("RGB")
        detector = pieces.Detector.__new__(pieces.Detector)
        detector._input = "image"
        sheet = flatsheet.Flattener.__new__(flatsheet.Flattener)
        segmenter = OnnxBllaSegmenter.__new__(OnnxBllaSegmenter)
        recorder = Mock()
        recorder.get_inputs.return_value = [SimpleNamespace(name="image")]
        recorder.run.return_value = [np.zeros((1, 2, 16, 16), dtype=np.float32)]
        detector._session = sheet._session = segmenter.session = recorder
        with patch.object(pieces, "LONG_SIDE", 128):
            for run in (detector.probabilities, sheet.grid, lambda image: segmenter._maps(image, 96)):
                run(rgb)
                previous = recorder.run.call_args.args[1]["image"]
                run(page)
                self.assertEqual(previous.tobytes(), recorder.run.call_args.args[1]["image"].tobytes())

    def test_previous_document_goes_away_before_loading_the_next(self):
        import tempfile
        import weakref
        from pathlib import Path

        from heocr.contract import Block, Document

        previous = []

        def read(_source, **options):
            if previous:
                self.assertIsNone(previous[-1]())
            doc = Document("a" * 64, 5, "pdf", "header", blocks=[Block("text", "Sample", tool="fixture")])
            previous.append(weakref.ref(doc))
            return doc

        with tempfile.TemporaryDirectory() as folder, patch.object(cli, "extract", new=read):
            dest = Path(folder) / "out"
            self.assertEqual(cli.main(["first.pdf", "next.pdf", "-o", str(dest)]), 0)
            self.assertEqual(len(previous), 2)
            self.assertEqual((dest / "next.txt").read_text(), "Sample\n")
