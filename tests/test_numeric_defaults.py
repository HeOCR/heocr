"""Exercise the ordinary OCR defaults without local TableFormer or an OCR executable."""
from hashlib import sha256
from io import BytesIO
import json
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

import heocr
from heocr import models
from heocr.cli import _parser
from heocr.contract import Page
from heocr.pdf import numeric_grid, numeric_lattice
from tests.synth.numeric_scan import header_sheet, numeric_sheet
from tests.test_numeric_lattice import linear


class DefaultGridTest(unittest.TestCase):
    def setUp(self):
        # Exercise the production loader with an invented bundle on source-only CI.
        self.folder = self.enterContext(TemporaryDirectory())
        self.model = Path(self.folder) / "numeric_lattice.json"
        raw = json.dumps(linear(-1)).encode()
        self.model.write_bytes(raw)
        self.cache = Path(self.folder) / "cache"
        self.enterContext(patch.object(models, "cache_dir", return_value=self.cache))
        self.enterContext(patch.object(numeric_lattice, "_BUNDLED", self.model))
        self.enterContext(patch.object(numeric_lattice, "SHA256", sha256(raw).hexdigest()))
        numeric_lattice.bundled.cache_clear()
        self.addCleanup(numeric_lattice.bundled.cache_clear)

    def test_candidate_both_axes_and_empty_document(self):
        page = numeric_sheet()
        for angle in (0, 90, 180, 270):
            self.assertTrue(numeric_grid.candidate(page.rotate(angle, expand=True)))
        self.assertFalse(numeric_grid.candidate(Image.new("L", (800, 900), 255)))
        self.assertFalse(numeric_grid.candidate(Image.new("L", (50, 75), 0)))

    def test_continuous_prose_does_not_request_a_probe(self):
        page = Image.new("L", (960, 640), 255)
        ink = ImageDraw.Draw(page)
        for i in range(20):
            ink.text((25, 20 + i * 30), "A printed line of running text. " * 6, fill=0)
        self.assertFalse(numeric_grid.candidate(page))

    def test_cli_defaults_and_opt_out(self):
        args = _parser().parse_args(["scan.pdf"])
        self.assertIsNone(args.ocr_numeric_grid)
        self.assertIsNone(args.ocr_numeric_headers)
        args = _parser().parse_args(["--no-ocr-numeric-grid", "--no-ocr-numeric-headers", "scan.pdf"])
        self.assertFalse(args.ocr_numeric_grid)
        self.assertFalse(args.ocr_numeric_headers)

    def read(self, *, turn=0, **options):
        page, result = header_sheet(titles=2)
        stream = BytesIO()
        page.save(stream, "PNG", dpi=(300, 300))
        engine = Mock(lang="heb", psm=3, version="invented", route=None, failures=0)
        engine.recognize.return_value = result
        with (
            patch("heocr.pdf.reader.engine_for", return_value=engine),
            patch("heocr.ocr.table_turns.numeric_turn", return_value=turn) as probe,
            patch("heocr.pdf.scantables.page_boxes", return_value=[]),
        ):
            doc = heocr.extract(stream.getvalue(), check_numbers=False, **options)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return doc, probe.call_count

    def test_default_without_tableformer(self):
        doc, count = self.read()
        self.assertEqual(count, 1)
        self.assertEqual(doc.options["ocr"]["numeric_lattice_sha256"], numeric_lattice.SHA256)
        self.assertIn("ocr_numeric_lattice", doc.pages[0].flags)
        self.assertIn("ocr_numeric_headers", doc.pages[0].flags)
        table, = [b for b in doc.blocks if b.kind == "table"]
        self.assertIn("ocr_numeric_lattice", table.flags)
        self.assertIn("ocr_numeric_headers", table.flags)
        self.assertEqual([(c.text, c.colspan) for c in table.cells[0]], [("West", 2), ("East", 2)])
        self.assertEqual([b.text for b in doc.blocks if b.kind == "text"], ["שנת דוח"] * 2)

    def test_image_only_pdf_gets_a_chance_before_photo_routing(self):
        page, result = header_sheet()
        stream = BytesIO()
        page.convert("RGB").save(stream, "PDF", resolution=300)
        engine = Mock(lang="heb", psm=3, version="invented", route=None, failures=0)
        engine.recognize.return_value = result
        with (
            patch("heocr.pdf.reader.engine_for", return_value=engine),
            patch("heocr.pdf.reader._photo_in_pdf", return_value=(page, 300 / 72)),
            patch("heocr.pdf.reader._taken_by_camera", return_value=True),
            patch("heocr.pdf.reader._ruled_straight", return_value=False),
            patch("heocr.ocr.table_turns.numeric_turn", return_value=0) as probe,
        ):
            doc = heocr.extract(stream.getvalue(), check_numbers=False)
        probe.assert_called_once()
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        self.assertIn("ocr_numeric_lattice", doc.pages[0].flags)
        self.assertNotIn("ocr_photo_pieces", doc.pages[0].flags)

    def test_painted_bands_and_few_numbers_make_a_sheet_of_a_scan_only(self):
        page, result = header_sheet()
        stream = BytesIO()
        page.convert("RGB").save(stream, "PDF", resolution=300)
        engine = Mock(lang="heb", psm=3, version="invented", route=None, failures=0)
        engine.recognize.return_value = result

        def by_camera(doc, index, page, width, height, page_class, *rest, **options):
            doc.pages.append(Page(index, width, height, page_class, "ocr", {}, {}, []))

        for photo in (False, True):
            with (
                patch("heocr.pdf.reader.engine_for", return_value=engine),
                patch("heocr.pdf.reader._photo_in_pdf", return_value=(page, 300 / 72) if photo else None),
                patch("heocr.pdf.reader._taken_by_camera", return_value=photo),
                patch("heocr.pdf.reader._ruled_straight", return_value=False),
                patch("heocr.pdf.reader._ocr_page_as_found", side_effect=by_camera) if photo
                else patch("heocr.pdf.scantables.page_boxes", return_value=[]),
                patch("heocr.ocr.table_turns.numeric_turn", return_value=0) as probe,
                patch("heocr.pdf.reader.short_for_ink", return_value=(True, .5)),
                patch("heocr.pdf.reader.unread_ink_beside_bands", return_value=(False, .01)),
            ):
                doc = heocr.extract(stream.getvalue(), check_numbers=False)
            self.assertEqual([call.kwargs["sparse"] for call in probe.call_args_list], [not photo])
            self.assertEqual([b.kind for b in doc.blocks if "ocr_numeric_grid" in b.flags], [] if photo else ["table"])

    def test_disable_grammar_alone(self):
        doc, _ = self.read(ocr_numeric_headers=False)
        self.assertIn("ocr_numeric_lattice", doc.pages[0].flags)
        self.assertNotIn("ocr_numeric_headers", doc.pages[0].flags)

    def test_off_or_weak_evidence_respects_ordinary_reader(self):
        for options in ({"ocr_numeric_grid": False}, {"ocr_scan_tables": False}, {"turn": None}):
            with self.subTest(options=options), patch("heocr.pdf.numeric_lattice.bundled") as load:
                doc, count = self.read(**options)
                self.assertEqual(count, int("turn" in options))
                self.assertNotIn("ocr_numeric_grid", doc.pages[0].flags)
                load.assert_not_called()

    def test_missing_or_invalid_bundle_retains_grid(self):
        self.model.write_bytes(b"changed")
        doc, _ = self.read()
        self.assertIn("ocr_numeric_grid", doc.pages[0].flags)
        self.assertIn("ocr_numeric_lattice_unavailable", doc.pages[0].flags)
        self.assertNotIn("numeric_lattice_sha256", doc.options["ocr"])

    def test_missing_install_fetches_only_the_small_companion_and_reuses_it(self):
        raw = self.model.read_bytes()
        self.model.unlink()
        pin = replace(models.NUMERIC_LATTICE, size=len(raw), sha256=sha256(raw).hexdigest())
        with (
            patch.dict(os.environ, HF_HUB_OFFLINE="0"),
            patch.object(models, "NUMERIC_LATTICE", pin),
            patch("urllib.request.urlopen", return_value=BytesIO(raw)) as fetch,
        ):
            doc, _ = self.read()
            self.assertIn("ocr_numeric_lattice", doc.pages[0].flags)
            self.assertEqual((self.cache / self.model.name).read_bytes(), raw)
            numeric_lattice.bundled.cache_clear()
            self.assertIsNotNone(numeric_lattice.bundled())
            fetch.assert_called_once_with(pin.url, timeout=3)

    def test_bad_cache_does_not_hide_packaged_model(self):
        self.cache.mkdir()
        (self.cache / self.model.name).write_bytes(b"old")
        with patch("urllib.request.urlopen") as fetch:
            self.assertIsNotNone(numeric_lattice.bundled())
            fetch.assert_not_called()

    def test_offline_or_deadline_never_requests_a_missing_file(self):
        self.model.unlink()
        for offline, allowed in [("1", True), ("0", False)]:
            with (
                patch.dict(os.environ, HF_HUB_OFFLINE=offline),
                patch("urllib.request.urlopen") as fetch,
                self.assertLogs(numeric_lattice.__name__, "WARNING") as log,
            ):
                self.assertIsNone(numeric_lattice.bundled(allow_download=allowed))
                self.assertIsNone(numeric_lattice.bundled(allow_download=allowed))
                self.assertEqual(len(log.output), 1)
                fetch.assert_not_called()

    def test_failed_or_corrupt_download_logs_once_and_retains_simple_grid(self):
        self.model.unlink()
        for failure in [TimeoutError(), BytesIO(b"untrusted"), BytesIO(b"x" * 7000)]:
            numeric_lattice.bundled.cache_clear()
            with (
                patch.dict(os.environ, HF_HUB_OFFLINE="0"),
                patch("urllib.request.urlopen", side_effect=[failure]) as fetch,
                self.assertLogs(numeric_lattice.__name__, "WARNING") as log,
            ):
                doc, _ = self.read()
                self.assertIsNone(numeric_lattice.bundled(allow_download=True))
                self.assertIn("ocr_numeric_lattice_unavailable", doc.pages[0].flags)
                self.assertIn("ocr_numeric_grid", doc.pages[0].flags)
                self.assertEqual(len(log.output), 1)
                self.assertEqual(list(self.cache.iterdir()), [])
                fetch.assert_called_once()

    def test_rejected_turn_does_not_leak_into_fallback(self):
        with patch("heocr.pdf.numeric_grid.reconstruct", return_value=None):
            doc, _ = self.read(turn=90, ocr_try_turns=False)
        self.assertNotIn("ocr_page_turned", doc.pages[0].flags)
        self.assertNotIn("ocr_page_turn_degrees", doc.pages[0].signals)


class ReleaseBundleTest(unittest.TestCase):
    def test_source_staging_checks_the_pin_before_replacing_a_bundle(self):
        from scripts import fetch_models

        expected = fetch_models.bundled_models()["numeric_lattice"]
        self.assertEqual(expected.sha256, numeric_lattice.SHA256)
        self.assertEqual(expected.suffix, ".json")
        self.assertEqual(expected.url, f"https://huggingface.co/HeOCR/heocr-table-models/resolve/"
                         f"{models.TABLE_MODELS_REVISION}/numeric_lattice.json")
        self.assertEqual(expected, models.other_files()["numeric_lattice"])
        data = json.dumps(linear()).encode()
        model = replace(expected, sha256=sha256(data).hexdigest(), size=len(data))
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / "numeric_lattice.json"
            target = folder / "package"
            args = ["--from", temp, "--model", model.name]
            with (
                patch.object(fetch_models, "TARGET", target),
                patch.object(fetch_models, "bundled_models", return_value={model.name: model}),
            ):
                source.write_bytes(data)
                self.assertEqual(fetch_models.main(args), 0)
                source.write_bytes(b"x" * len(data))
                with self.assertRaisesRegex(SystemExit, "pinned hash"):
                    fetch_models.main(args)
                self.assertEqual((target / source.name).read_bytes(), data)
                self.assertFalse((target / "numeric_lattice.json.part").exists())
