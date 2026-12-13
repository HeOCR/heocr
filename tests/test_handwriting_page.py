"""The whole-page handwriting path, offline: invented ink, invented line readings, a weightless ONNX segmenter."""

import contextlib
import hashlib
import json
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

import heocr
from heocr.cli import main
from heocr.handwriting_page import (
    HandwritingPageConfig, HandwritingPageReader, HeocrSegmenter, KrakenBllaSegmenter, TextLine, crop_line,
    line_regions, read_lines, reading_order,
)
from heocr.ocr.tesseract import OcrLine, OcrResult
from tests.synth.onnx_identity import identity_model
from tests.test_handwriting import HandwritingTest

PIN = "c" * 64
OWN_AUTO = HandwritingPageConfig("kraken-own", mode="auto", segmenter_model="/local/own.safetensors", segmenter_sha256=PIN)
ROWS = (40, 100, 160)  # invented line positions on the invented page


def invented_page(width=420, height=220):
    """Three rows of invented pen strokes, no script."""
    image = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(image)
    for y in ROWS:
        for x in range(60, 360, 13):
            draw.line([(x, y + 8), (x + 5, y), (x + 9, y + 12)], fill=0, width=3)
    return image


def png(image) -> bytes:
    out = BytesIO()
    image.save(out, format="PNG", dpi=(144, 144))
    return out.getvalue()


def box_line(x0, y0, x1, y1):
    return TextLine(((x0, y1), (x1, y1)), ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))


class FakeSegmenter:
    name = "kraken-blla"
    sha256 = "a" * 64
    version = None

    def __init__(self, lines=None):
        self.lines = [box_line(50, y - 6, 370, y + 18) for y in ROWS] if lines is None else lines

    def segment(self, image):
        return list(self.lines)


class FakeReader:
    """Reads the invented lines top to bottom as invented words; ``texts`` may hold an exception to raise."""

    def __init__(self, texts=("שורה ראשונה", "שורה שנייה", "שורה שלישית")):
        self.texts = list(texts)
        self.crops = []

    def read(self, image):
        self.crops.append(image)
        text = self.texts[len(self.crops) - 1]
        if isinstance(text, Exception):
            raise text
        return text, 0.75


def patched(segmenter=None, reader=None):
    return (patch("heocr.handwriting_page.load_segmenter", return_value=segmenter or FakeSegmenter()),
            patch("heocr.handwriting_page.load_line_reader", return_value=reader or FakeReader()))


class CropTest(unittest.TestCase):
    def test_crop_is_the_polygon_bbox_white_outside(self):
        page = Image.new("L", (50, 40), 0)  # all ink, so the mask shows
        crop = crop_line(page, [(10, 5), (30, 5), (10, 25)])
        self.assertEqual(crop.size, (21, 21))  # far edges one past the last polygon pixel
        self.assertEqual(crop.getpixel((0, 0)), 0)  # inside
        self.assertEqual(crop.getpixel((20, 20)), 255)  # outside the triangle: white
        self.assertEqual(crop.mode, "L")

    def test_points_are_clamped_and_degenerate_polygons_skipped(self):
        page = Image.new("L", (30, 20), 100)
        crop = crop_line(page, [(-5, -5), (40, -5), (40, 50), (-5, 50)])
        self.assertEqual(crop.size, (30, 20))
        self.assertEqual(crop.getpixel((15, 10)), 100)
        self.assertIsNone(crop_line(page, [(3, 3), (3, 3), (8, 3)]))


class OrderTest(unittest.TestCase):
    def test_top_to_bottom_then_right_to_left(self):
        upper_left, upper_right = box_line(10, 10, 90, 30), box_line(110, 12, 200, 32)
        lower = box_line(10, 60, 200, 80)
        self.assertEqual(reading_order([lower, upper_left, upper_right]), [upper_right, upper_left, lower])


class HeocrSegmenterTest(unittest.TestCase):
    def model(self, directory, **names):
        path = Path(directory) / "segmenter.onnx"
        path.write_bytes(identity_model(**names))
        return path, hashlib.sha256(path.read_bytes()).hexdigest()

    def test_dummy_model_finds_the_lines_in_reading_order(self):
        page = Image.new("L", (300, 200), 255)
        draw = ImageDraw.Draw(page)
        draw.rectangle((20, 120, 280, 140), fill=0)  # lower line
        draw.rectangle((160, 30, 280, 50), fill=0)  # upper line, right half
        draw.rectangle((20, 32, 140, 52), fill=0)  # upper line, left half
        with TemporaryDirectory() as directory:
            path, sha = self.model(directory)
            lines = HeocrSegmenter(path, sha).segment(page)
        self.assertEqual([tuple(round(v) for v in line.bbox) for line in lines],
                         [(160, 30, 281, 51), (20, 32, 141, 53), (20, 120, 281, 141)])
        self.assertTrue(all(len(line.boundary) >= 4 and line.baseline for line in lines))

    def test_large_pages_are_scaled_back_to_page_pixels(self):
        page = Image.new("L", (2560, 400), 255)
        ImageDraw.Draw(page).rectangle((200, 100, 2400, 160), fill=0)
        with TemporaryDirectory() as directory:
            path, sha = self.model(directory)
            (line,) = HeocrSegmenter(path, sha).segment(page)
        x0, y0, x1, y1 = line.bbox
        self.assertAlmostEqual(x0, 200, delta=2)
        self.assertAlmostEqual(y1, 162, delta=2)

    def test_pin_and_contract_are_checked(self):
        with TemporaryDirectory() as directory:
            path, sha = self.model(directory)
            with self.assertRaisesRegex(ValueError, "checksum"):
                HeocrSegmenter(path, "0" * 64)
            other, other_sha = self.model(directory, input_name="image", output_name="mask")
            with self.assertRaisesRegex(ValueError, "'pixels'"):
                HeocrSegmenter(other, other_sha)

    def test_regions_are_eight_connected_and_small_ones_dropped(self):
        import numpy as np

        mask = np.zeros((20, 40), bool)
        mask[2:6, 2:12] = True
        mask[6:10, 12:20] = True  # touches the first diagonally: one region
        mask[15:17, 30:31] = True  # two pixels: noise
        (region,) = line_regions(mask)
        self.assertEqual(min(region), 2)
        self.assertEqual(max(region), 19)
        self.assertEqual(region[12], (6, 10))


class KrakenAdapterTest(unittest.TestCase):
    def test_kraken_lines_keep_their_order_and_wide_pages_are_padded_below(self):
        segmenter = object.__new__(KrakenBllaSegmenter)
        segmenter.config = "config"
        lines = [SimpleNamespace(baseline=[(5, 20), (90, 21)], boundary=[(5, 10), (90, 10), (90, 22), (5, 22)]),
                 SimpleNamespace(baseline=[(5, 50), (90, 50)], boundary=None)]
        segmenter.model = Mock()
        segmenter.model.predict.return_value = SimpleNamespace(lines=lines)
        out = segmenter.segment(Image.new("L", (300, 100), 255))
        view, config = segmenter.model.predict.call_args.args
        self.assertEqual((view.size, view.mode, config), ((300, 300), "RGB", "config"))
        self.assertEqual(out[0].boundary, ((5, 10), (90, 10), (90, 22), (5, 22)))
        self.assertEqual(out[1].boundary, ())


def fake_kraken():
    """Stand-ins for the kraken modules the segmenter imports (kraken is an optional extra, absent in CI)."""
    import sys
    from types import ModuleType

    configs, tasks, root = ModuleType("kraken.configs"), ModuleType("kraken.tasks"), ModuleType("kraken")
    configs.SegmentationInferenceConfig = lambda **kwargs: SimpleNamespace(**kwargs)
    tasks.SegmentationTaskModel = Mock()
    root.configs, root.tasks = configs, tasks
    return tasks.SegmentationTaskModel, patch.dict(sys.modules, {"kraken": root, "kraken.configs": configs,
                                                                 "kraken.tasks": tasks})


class KrakenOwnTest(unittest.TestCase):
    def test_own_weights_take_the_kraken_path_after_their_pin_is_checked(self):
        loader, modules = fake_kraken()
        with TemporaryDirectory() as directory, modules, patch("importlib.metadata.version", return_value="7.2"):
            model = Path(directory) / "segmenter.safetensors"
            model.write_bytes(b"invented segmentation weights")
            sha = hashlib.sha256(model.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "checksum"):
                KrakenBllaSegmenter(model, PIN)
            loader.load_model.assert_not_called()
            segmenter = KrakenBllaSegmenter(model, sha)
        loader.load_model.assert_called_once_with(model)
        self.assertEqual((segmenter.name, segmenter.sha256), ("kraken-own", sha))
        self.assertEqual((segmenter.config.text_direction, segmenter.config.accelerator, segmenter.config.raise_on_error),
                         ("horizontal-rl", "cpu", False))

    def test_kraken_own_settings_and_loader(self):
        with self.assertRaisesRegex(ValueError, ".safetensors"):
            HandwritingPageConfig("kraken-own", segmenter_model="seg.onnx", segmenter_sha256=PIN)
        with self.assertRaisesRegex(ValueError, ".safetensors"):
            HandwritingPageConfig("kraken-own")
        config = HandwritingPageConfig("kraken-own", segmenter_model="/local/seg.safetensors", segmenter_sha256=PIN)
        self.assertEqual(config.provenance()["segmenter"], "kraken-own")
        self.assertNotIn("/local/", json.dumps(config.provenance()))
        from heocr.handwriting_page import load_segmenter

        with patch("heocr.handwriting_page.KrakenBllaSegmenter") as segmenter:
            load_segmenter(config)
        segmenter.assert_called_once_with("/local/seg.safetensors", PIN)

    def test_cli_kraken_own(self):
        stdout = StringIO()
        with (TemporaryDirectory() as directory, patch("heocr.handwriting_page.load_segmenter",
                                                       return_value=FakeSegmenter()) as load,
              patch("heocr.handwriting_page.load_line_reader", return_value=FakeReader()),
              contextlib.redirect_stdout(stdout)):
            path = Path(directory) / "page.png"
            path.write_bytes(png(invented_page()))
            self.assertEqual(main([str(path), "-f", "json", "--hw-page-path", "kraken-own", "--hw-page-segmenter",
                                   "seg.safetensors", "--hw-page-segmenter-sha256", PIN]), 0)
        self.assertEqual(load.call_args.args[0].segmenter_model, "seg.safetensors")
        self.assertEqual(json.loads(stdout.getvalue())["options"]["handwriting"]["segmenter"], "kraken-own")


class ReadLinesTest(unittest.TestCase):
    def test_lines_are_cut_read_and_counted(self):
        lines = [box_line(50, 34, 370, 58), TextLine(((1, 1), (2, 1)), ()), box_line(50, 94, 370, 118),
                 box_line(50, 154, 370, 178)]
        reader = FakeReader(("שורה ראשונה", "", RuntimeError("invented")))
        reading = read_lines(invented_page(), FakeSegmenter(lines), reader)
        self.assertEqual(reading.text, "שורה ראשונה")
        self.assertEqual(reading.counts(), {"lines_detected": 4, "lines_read": 1, "lines_unread": 3, "lines_empty": 1,
                                            "lines_skipped": 1, "lines_failed": 1, "lines_unread_time_limit": 0,
                                            "chars": 11})
        self.assertEqual(reader.crops[0].size, (321, 25))


class PagePathTest(unittest.TestCase):
    def test_force_reads_every_line_in_order_with_line_counts_in_the_record(self):
        segmenter, reader = patched()
        with segmenter, reader, patch("heocr.pdf.reader.engine_for", side_effect=AssertionError("no page OCR")):
            doc = heocr.extract(png(invented_page()), handwriting=HandwritingPageConfig("kraken-blla"))
        self.assertEqual(doc.text.strip().split("\n"), ["שורה ראשונה", "שורה שנייה", "שורה שלישית"])
        (page,) = doc.pages
        self.assertEqual((page.route, page.page_class), ("ocr", "T5"))
        self.assertIn("hw_page_lines", page.flags)
        self.assertEqual(page.signals["handwriting_page"]["lines_detected"], 3)
        self.assertEqual(page.signals["handwriting_page"]["lines_read"], 3)
        self.assertEqual(page.signals["ocr_engine"], "heocr-reader-handwriting")
        self.assertEqual(doc.blocks[0].bbox, [25.0, 17.0, 185.5, 29.5])
        self.assertEqual(doc.blocks[0].ocr["mean_confidence"], 75.0)
        self.assertEqual(doc.options["handwriting"]["segmenter"], "kraken-blla")
        self.assertEqual(doc.components["handwriting_segmenter:kraken-blla"], "sha256:" + "a" * 64)
        self.assertIn("handwriting_reader:heocr-reader-handwriting-v1.2", doc.components)
        record = doc.to_dict()
        self.assertEqual(heocr.validate(record), [])
        self.assertEqual(record["pages"][0]["signals"]["handwriting_page"]["lines_detected"], 3)

    def test_a_line_read_as_nothing_is_counted_and_does_not_void_the_page(self):
        segmenter, reader = patched(reader=FakeReader(("שורה ראשונה", "  ", "שורה שלישית")))
        with segmenter, reader, patch("heocr.pdf.reader.engine_for", side_effect=AssertionError("no page OCR")):
            doc = heocr.extract(png(invented_page()), handwriting=HandwritingPageConfig("kraken-blla"))
        self.assertEqual(doc.text.strip().split("\n"), ["שורה ראשונה", "שורה שלישית"])
        (page,) = doc.pages
        self.assertEqual(page.route, "ocr")
        self.assertIn("handwriting_lines_unread", page.flags)
        self.assertEqual(page.signals["handwriting_lines_unread"], 1)
        self.assertEqual(page.signals["handwriting_page"]["lines_unread"], 1)
        self.assertNotIn("handwriting_forced_unread", doc.flags)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def assert_ordinary_ocr(self, handwriting, flag):
        engine = Mock(lang="heb", psm=3, version="tesseract invented", route=None)
        engine.recognize.return_value = OcrResult([OcrLine("הטקסט הרגיל", [75, 30, 320, 105], [80])])
        with (patch("heocr.pdf.reader.engine_for", return_value=engine),
              patch("heocr.pdf.reader.number_engine_for", return_value=None)):
            doc = heocr.extract(png(invented_page()), handwriting=handwriting, check_numbers=False)
        self.assertEqual(doc.text.strip(), "הטקסט הרגיל")
        self.assertIn(flag, doc.pages[0].flags)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return doc

    def failures(self):
        return (("hw_page_no_text", FakeSegmenter(), FakeReader(("", "", ""))),
                ("hw_page_no_lines", FakeSegmenter([]), FakeReader()))

    def test_forced_page_with_nothing_read_is_unread_never_print_ocr(self):
        config = HandwritingPageConfig("kraken-blla")
        for flag, segmenter, reader in self.failures():
            with self.subTest(flag=flag):
                load_segmenter, load_reader = patched(segmenter, reader)
                with load_segmenter, load_reader:
                    HandwritingTest.assert_forced_unread(self, png(invented_page()), flag, config)
        with patch("heocr.handwriting_page.load_segmenter", side_effect=RuntimeError("/private/model/path")):
            doc = HandwritingTest.assert_forced_unread(self, png(invented_page()), "hw_page_segmenter_unavailable",
                                                       config)
        self.assertNotIn("/private/", doc.to_json())

    def test_auto_mode_failures_take_ordinary_ocr(self):
        config = OWN_AUTO
        for flag, segmenter, reader in self.failures():
            with self.subTest(flag=flag):
                load_segmenter, load_reader = patched(segmenter, reader)
                with load_segmenter, load_reader, patch("heocr.handwriting_page._is_handwritten", return_value=True):
                    self.assert_ordinary_ocr(config, flag)

    def test_auto_mode_reads_only_pages_the_geometry_gate_accepts(self):
        config = OWN_AUTO
        load_segmenter, load_reader = patched()
        with (load_segmenter as loaded, load_reader,
              patch("heocr.handwriting_page._is_handwritten", return_value=False)):
            self.assert_ordinary_ocr(config, "hw_page_not_detected")
        loaded.assert_not_called()
        load_segmenter, load_reader = patched()
        with load_segmenter, load_reader, patch("heocr.handwriting_page._is_handwritten", return_value=True):
            doc = heocr.extract(png(invented_page()), handwriting=config)
        self.assertIn("hw_page_lines", doc.pages[0].flags)

    def test_auto_mode_never_uses_the_probe_segmenter(self):
        load_segmenter, load_reader = patched()
        with (load_segmenter as loaded, load_reader,
              patch("heocr.handwriting_page._is_handwritten", return_value=True) as gate):
            self.assert_ordinary_ocr(HandwritingPageConfig("kraken-blla", mode="auto"), "hw_page_auto_needs_own_segmenter")
        loaded.assert_not_called()
        gate.assert_not_called()

    def test_default_extraction_never_takes_the_page_path(self):
        with patch("heocr.handwriting_page.load_segmenter") as load:
            engine = Mock(lang="heb", psm=3, version="tesseract invented", route=None)
            engine.recognize.return_value = OcrResult([OcrLine("הטקסט הרגיל", [75, 30, 320, 105], [80])])
            with (patch("heocr.pdf.reader.engine_for", return_value=engine),
                  patch("heocr.pdf.reader.number_engine_for", return_value=None)):
                doc = heocr.extract(png(invented_page()), check_numbers=False)
        load.assert_not_called()
        self.assertNotIn("handwriting", doc.options)
        self.assertNotIn("handwriting_page", doc.pages[0].signals)

    def test_one_backend_per_document(self):
        data = BytesIO()
        invented_page().save(data, format="TIFF", save_all=True, append_images=[invented_page()])
        load_segmenter, load_reader = patched(reader=FakeReader(["שורה"] * 6))
        with load_segmenter as loaded, load_reader:
            doc = heocr.extract(data.getvalue(), handwriting=HandwritingPageConfig("kraken-blla"))
        loaded.assert_called_once()
        self.assertEqual([block.page for block in doc.blocks], [0, 0, 0, 1, 1, 1])

    def test_wide_input_beyond_the_budget_skips_the_backend(self):
        doc = heocr.Document("", 0, "png", "invented")
        with patch("heocr.handwriting_page.load_segmenter") as load:
            reader = HandwritingPageReader(HandwritingPageConfig("kraken-blla"))
            self.assertEqual(reader.read(doc, Image.new("L", (7000, 50), 255)), ("hw_page_input_too_wide", []))
        load.assert_not_called()


class ConfigTest(unittest.TestCase):
    def test_settings_are_checked(self):
        with self.assertRaisesRegex(ValueError, "one of"):
            HandwritingPageConfig("tesseract")
        with self.assertRaisesRegex(ValueError, "force or auto"):
            HandwritingPageConfig("kraken-blla", mode="always")
        with self.assertRaisesRegex(ValueError, "local model"):
            HandwritingPageConfig("heocr")
        with self.assertRaisesRegex(ValueError, "bundled"):
            HandwritingPageConfig("kraken-blla", segmenter_model="x.onnx", segmenter_sha256=PIN)
        with self.assertRaisesRegex(ValueError, "together"):
            HandwritingPageConfig("kraken-blla", reader_model="mobile.onnx")
        config = HandwritingPageConfig("heocr", segmenter_model="/local/seg.onnx", segmenter_sha256=f"sha256:{PIN}",
                                       reader_model="/local/mobile.onnx", reader_sha256=PIN)
        self.assertEqual(config.provenance(), {"path": "page_lines", "mode": "force", "segmenter": "heocr",
                                               "segmenter_sha256": f"sha256:{PIN}", "reader": "local",
                                               "reader_sha256": f"sha256:{PIN}"})
        self.assertNotIn("/local/", json.dumps(config.provenance()))
        with self.assertRaisesRegex(ValueError, "handwriting needs OCR"):
            heocr.extract(png(invented_page()), ocr=False, handwriting=config)

    def test_heocr_segmenter_and_local_reader_end_to_end(self):
        page = Image.new("L", (300, 200), 255)
        draw = ImageDraw.Draw(page)
        for y in (40, 120):
            draw.rectangle((20, y, 280, y + 20), fill=0)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "segmenter.onnx"
            path.write_bytes(identity_model())
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            config = HandwritingPageConfig("heocr", segmenter_model=path, segmenter_sha256=sha,
                                           reader_model=Path(directory) / "mobile.onnx", reader_sha256=PIN)
            reader = FakeReader(("שורה עליונה", "שורה תחתונה"))
            with patch("heocr.handwriting_page.load_line_reader", return_value=reader) as load_reader:
                doc = heocr.extract(png(page), handwriting=config)
        self.assertEqual(load_reader.call_args.args, (Path(directory) / "mobile.onnx", PIN))
        self.assertEqual(doc.text.strip().split("\n"), ["שורה עליונה", "שורה תחתונה"])
        self.assertEqual(doc.blocks[0].tool, "local handwriting line reader")
        self.assertEqual(doc.components["handwriting_reader:local"], f"sha256:{PIN}")
        self.assertEqual(doc.components["handwriting_segmenter:heocr"], f"sha256:{sha}")
        self.assertNotIn(directory, doc.to_json())


class CliTest(unittest.TestCase):
    def test_cli_opt_in_and_invalid_settings(self):
        stdout, stderr = StringIO(), StringIO()
        load_segmenter, load_reader = patched()
        with (TemporaryDirectory() as directory, load_segmenter, load_reader,
              contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr)):
            path = Path(directory) / "page.png"
            path.write_bytes(png(invented_page()))
            self.assertEqual(main([str(path), "-f", "json", "--hw-page-path", "kraken-blla"]), 0)
            record = json.loads(stdout.getvalue())
            self.assertEqual(record["pages"][0]["signals"]["handwriting_page"]["lines_detected"], 3)
            self.assertEqual(record["blocks"][0]["ocr"]["engine"], "heocr-reader-handwriting")
            self.assertEqual(main([str(path), "--hw-page-mode", "auto"]), 1)
            self.assertEqual(main([str(path), "--hw-page-path", "kraken-blla", "--handwriting", "x.safetensors",
                                   "--handwriting-sha256", PIN, "--handwriting-mode", "force"]), 1)
            self.assertEqual(main([str(path), "--hw-page-path", "heocr"]), 1)
        with (TemporaryDirectory() as directory, contextlib.redirect_stdout(StringIO()), contextlib.redirect_stderr(stderr),
              patch("heocr.handwriting_page.load_segmenter", side_effect=RuntimeError("unavailable")),
              patch("heocr.pdf.reader.engine_for", side_effect=AssertionError("print OCR must not run"))):
            path = Path(directory) / "page.png"
            path.write_bytes(png(invented_page()))
            self.assertEqual(main([str(path), "-f", "json", "--hw-page-path", "kraken-blla"]), 1)
        errors = stderr.getvalue()
        self.assertIn("handwriting mode is force", errors)
        self.assertIn("require --hw-page-path", errors)
        self.assertIn("choose one", errors)
        self.assertIn("local model", errors)


if __name__ == "__main__":
    unittest.main()
