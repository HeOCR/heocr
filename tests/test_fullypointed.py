"""The optional reader changes recognition only after the usual pointed-print checks."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from heocr import cli, extract, models
from heocr.ocr import crnn, routes

FULL = models.FULLYPOINTED_LINE_READER
USUAL = models.POINTED_LINE_READER


def document(option="fullypointed"):
    return extract(b"An invented document", ocr_pointed=option)


def reader(model):
    return SimpleNamespace(sha256=model.sha256, convention_aware=True, min_confidence=0.80)


class FullyPointedTest(unittest.TestCase):
    def test_requested_separately_from_the_print_domain(self):
        ordinary, selected = document(True), document()
        self.assertEqual(ordinary._ocr_settings, selected._ocr_settings)
        self.assertTrue(selected._ocr_settings["detect_pointed"])
        self.assertNotIn("detect_pointed", document(False)._ocr_settings)
        self.assertNotIn("pointed_reader", ordinary.options["ocr"])
        self.assertEqual(selected.to_dict()["options"]["ocr"]["pointed_reader"], "fullypointed")
        with self.assertRaisesRegex(ValueError, "ocr_pointed"):
            document("full")

    def test_cli(self):
        parse = cli._parser().parse_args
        self.assertIs(parse([]).ocr_pointed, True)
        self.assertIs(parse(["--no-ocr-pointed"]).ocr_pointed, False)
        self.assertEqual(parse(["--ocr-pointed", "fullypointed"]).ocr_pointed, "fullypointed")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse(["--no-ocr-pointed", "--ocr-pointed", "fullypointed"])

    def test_optional_download_is_separate_from_auto(self):
        with patch.object(models, "download", return_value=Path("invented")) as download, \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(["--download-model", "auto"]), 0)
            self.assertNotIn(FULL.name, [call.args[0] for call in download.call_args_list])
            download.reset_mock()
            self.assertEqual(cli.main(["--download-model", "fullypointed"]), 0)
            self.assertEqual([call.args[0] for call in download.call_args_list], list(models.files_for("fullypointed")))

    def test_download_and_integrity(self):
        self.assertEqual(models.files_for("fullypointed"), (*models.files_for("pointed"), FULL.name))
        self.assertIs(models.other_files()[models.internal_model_name(FULL.public_id)], FULL)
        self.assertFalse(FULL.bundled)
        self.assertTrue(FULL.url.endswith(f"/resolve/{FULL.hf_revision}/{FULL.public_id}.onnx"))
        with tempfile.TemporaryDirectory() as tmp, patch.object(models, "cache_dir", return_value=Path(tmp)):
            (Path(tmp) / (FULL.public_id + ".onnx")).write_bytes(b"wrong bytes")
            with self.assertRaisesRegex(models.ModelError, "sha256"):
                models.locate(FULL)
            self.assertFalse(models.older_pointed_reader_here())
            self.assertFalse(routes.pointed_line_reader_here())

    def test_bare_page_keeps_its_model_and_negative_probe(self):
        doc = document()
        probe = reader(USUAL)
        probe.read_many = lambda crops, **kw: [crnn.LineReading("שורה בלי ניקוד") for _ in crops]
        with patch.object(routes, "pointed_evidence", return_value=None), \
                patch.object(routes, "pointed_line_reader_here", return_value=True), \
                patch.object(crnn, "_local_pointed_reader", return_value=probe), \
                patch.object(crnn, "_load_line_reader") as load:
            routes.detect_pointed(doc, 1, None)
            self.assertEqual(doc._ocr_settings["model"], routes.model_for(routes.DEFAULT_DOMAIN))
            self.assertTrue(doc._pointed_pass)
            self.assertIsNone(crnn.probe_page(doc, lambda i: i, ["שורה בלי ניקוד"]))
            self.assertIsNone(crnn.pointed_lines(doc, SimpleNamespace(sha256=models.LINE_READER.sha256),
                                                [crnn.LineReading("שורה בלי ניקוד")]))
            load.assert_not_called()

    def test_positive_probe_and_partial_lines_keep_their_selection(self):
        doc, full, probe = document(), reader(FULL), reader(USUAL)
        probe.read_many = lambda crops, **kw: [crnn.LineReading("בַּיִת גָּדוֹל") for _ in crops]
        with patch.object(crnn, "_local_pointed_reader", return_value=probe), \
                patch.object(crnn, "_load_line_reader", return_value=full) as load, \
                patch("heocr.ocr.nakdan.installed_prior", return_value=None):
            actual, signal = crnn.probe_page(doc, lambda i: i, ["בית גדול"] * 2)
            self.assertIs(actual, full)
            self.assertEqual(signal["probe_marked_lines"], 2)
            lines = [crnn.LineReading("בית"), crnn.LineReading("בַּיִת")]
            self.assertEqual(crnn.pointed_lines(doc, SimpleNamespace(sha256=models.LINE_READER.sha256), lines), (full, [1]))
            load.assert_called_once_with(doc, FULL)

    def test_selected_file_and_component_on_the_normal_pointed_route(self):
        for option, model in ((True, USUAL), ("fullypointed", FULL)):
            doc = document(option)
            with patch.object(crnn, "_load_line_reader", return_value=reader(model)) as load, \
                    patch("heocr.ocr.nakdan.installed_prior", return_value=None):
                actual = crnn.line_reader_for(doc, "heocr_pointed")
                self.assertEqual(actual.sha256, model.sha256)
                self.assertEqual(actual.min_confidence, 0.8)
                self.assertEqual(doc.components["line_reader:" + model.name], "sha256:" + model.sha256)
                self.assertIs(crnn.line_reader_for(doc, "heocr_pointed"), actual)
                load.assert_called_once_with(doc, model)

    def test_offline_falls_back_once_and_explains_how_to_install(self):
        doc = document()
        with patch.object(models, "locate", side_effect=[models.ModelError("missing"), Path("ordinary")]), \
                patch.object(models, "download") as download, \
                patch.object(crnn, "CrnnReader", return_value=reader(USUAL)), \
                patch("heocr.ocr.nakdan.installed_prior", return_value=None):
            self.assertEqual(crnn.line_reader_for(doc, "heocr_pointed").sha256, USUAL.sha256)
            self.assertIsNone(crnn._fullypointed_reader(doc))
            download.assert_not_called()
        self.assertEqual(doc.flags.count("fullypointed_line_reader_unavailable"), 1)
        self.assertIn({"name": FULL.public_id, "install": "heocr --download-model fullypointed"},
                      models.missing_readers(doc.flags))
