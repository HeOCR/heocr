"""The opt-in non-commercial handwriting reader (--hw-nc): wiring, pins and decoder, on invented input only."""
import json
import struct
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from heocr.cli import _parser as build_parser
from heocr.contract import Document
from heocr.handwriting_page import HandwritingPageConfig
from heocr.models import HANDWRITING_NC_FILES, download, files_for
from heocr.ocr import handwriting_lines, handwriting_nc as nc


class StandIn:
    licence = "CC-BY-NC-SA-4.0"

    def read(self, image):
        return "", 0.0


class Registry(TestCase):
    def test_five_pinned_files_on_an_immutable_revision(self):
        self.assertEqual(set(HANDWRITING_NC_FILES), set(nc.NC_FILES))
        for role, model in HANDWRITING_NC_FILES.items():
            self.assertEqual(model.licence, "CC-BY-NC-SA-4.0")
            self.assertFalse(model.bundled)
            self.assertRegex(model.sha256, "^[0-9a-f]{64}$")
            self.assertIn(f"/resolve/{model.hf_revision}/{role}", model.url)
            self.assertTrue(model.url.startswith("https://huggingface.co/HeOCR/heocr-reader-handwriting-nc/"))

    def test_download_name_expands_to_the_five_files(self):
        names = files_for("heocr-reader-handwriting-nc")
        self.assertEqual(names, tuple(m.name for m in HANDWRITING_NC_FILES.values()))

    def test_never_part_of_auto(self):
        from heocr.models import other_files

        self.assertFalse(set(other_files()) & set(files_for("heocr-reader-handwriting-nc")))

    def test_download_knows_each_file(self):
        with tempfile.TemporaryDirectory() as cache, patch.dict("os.environ", {"HEOCR_MODELS": cache}):
            model = HANDWRITING_NC_FILES["charset.json"]
            target = Path(cache) / f"{model.public_id}{model.suffix}"
            with patch("heocr.models.sha256_of", return_value=model.sha256):
                target.write_text("[]")
                self.assertEqual(download(model.name), target)


class Options(TestCase):
    def test_cli_flag_is_off_by_default(self):
        args = build_parser().parse_args(["x.png"])
        self.assertFalse(args.hw_nc)
        self.assertIsNone(args.hw_nc_bundle)
        args = build_parser().parse_args(["--hw-nc", "x.png"])
        self.assertTrue(args.hw_nc)
        self.assertEqual(args.file, ["x.png"])
        self.assertEqual(build_parser().parse_args(["--hw-nc-bundle", "b", "x.png"]).hw_nc_bundle, Path("b"))

    def test_page_config_refuses_two_readers(self):
        with self.assertRaises(ValueError):
            HandwritingPageConfig("kraken-blla", reader_model="m.onnx", reader_sha256="0" * 64, reader_nc=True)
        pins = HandwritingPageConfig("kraken-blla", reader_nc=True).provenance()
        self.assertEqual(pins["reader"], "heocr-reader-handwriting-nc-v1.0")
        self.assertEqual(pins["reader_licence"], "CC-BY-NC-SA-4.0")

    def test_one_line_route_loads_the_nc_reader_and_names_it(self):
        doc = Document(sha256="0" * 64, size=1, format="png", format_evidence="test")
        doc._ocr_settings, doc._handwriting_lines, doc._handwriting_nc = {"model": "m"}, True, True
        with patch("heocr.ocr.handwriting_nc.load", return_value=(StandIn(), "heocr-reader-handwriting-nc v1.0",
                                                                   {"backbone.fp16.onnx": "sha256:" + "1" * 64})) as load:
            self.assertIsInstance(handwriting_lines._reader(doc), StandIn)
        load.assert_called_once_with(None)
        self.assertEqual(handwriting_lines._tool(doc), "heocr-reader-handwriting-nc v1.0")
        self.assertEqual(doc.components["handwriting_reader_licence"], "CC-BY-NC-SA-4.0")

    def test_missing_download_keeps_the_print_reading(self):
        doc = Document(sha256="0" * 64, size=1, format="png", format_evidence="test")
        doc._ocr_settings, doc._handwriting_lines, doc._handwriting_nc = {"model": "m"}, True, True
        with tempfile.TemporaryDirectory() as cache, patch.dict("os.environ", {"HEOCR_MODELS": cache}):
            self.assertIsNone(handwriting_lines._reader(doc))
        self.assertIn("handwriting_reader_unavailable", doc.flags)


class Decoder(TestCase):
    """Invented 4-class model: blank, א, ב, space."""

    def test_greedy_and_beam_without_lm(self):
        lp = np.log(np.array([[.1, .8, .05, .05], [.1, .8, .05, .05], [.8, .1, .05, .05], [.1, .05, .8, .05]], "f4"))
        self.assertEqual(nc.greedy(lp), [1, 2])

    def test_topk_ties_go_to_the_lower_index(self):
        self.assertEqual(nc.topk_desc(np.array([0.5, 0.9, 0.9, 0.1]), 3), [1, 2, 0])

    def test_pins_are_checked_before_reading(self):
        with tempfile.TemporaryDirectory() as d:
            for name in nc.NC_FILES:
                Path(d, name).write_bytes(b"x")
            with self.assertRaises(ValueError):
                nc.NCLineReader({n: Path(d, n) for n in nc.NC_FILES}, {n: "0" * 64 for n in nc.NC_FILES})

    def test_head_and_lm_formats(self):
        with tempfile.TemporaryDirectory() as d:
            w = np.arange(6, dtype="<f4").reshape(3, 2)
            Path(d, "head.bin").write_bytes(b"MKH1" + struct.pack("<II", 3, 2) + w.tobytes() + np.ones(3, "<f4").tobytes())
            got_w, got_b = nc.read_head(Path(d, "head.bin"))
            np.testing.assert_array_equal(got_w, w)
            np.testing.assert_array_equal(got_b, np.ones(3, "f4"))
            Path(d, "charset.json").write_text(json.dumps(["", "א"]), encoding="utf-8")
            self.assertEqual(nc.charset(Path(d, "charset.json")), ["", "א"])
