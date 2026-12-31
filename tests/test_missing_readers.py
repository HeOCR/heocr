"""A reader of table cells or of pointed print that is needed but unavailable: the record names it and gives the command."""
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import heocr
from heocr import models
from heocr.cli import main
from heocr.contract import Document
from heocr.ocr import crnn
from tests.test_ocr_tables import FAKE, LEVELS, TEXTS, scan, scanned_pdf

FLAG = "table_line_reader_unavailable"
TABLE = models.TABLE_LINE_READER
COMMAND = f"heocr --download-model {TABLE.public_id}"


def document(*flags):
    doc = Document(sha256="0" * 64, size=1, format="png", format_evidence="content")
    doc.flags.extend(flags)
    return doc


class MissingReadersTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cache = Path(folder.name)
        tessdata = self.cache / "tessdata"
        tessdata.mkdir()
        (tessdata / "heb.traineddata").write_bytes(b"fake heb model")
        cells = self.cache / "cells.json"
        cells.write_text(json.dumps({str(k): text for k, text in TEXTS.items()}), encoding="utf-8")
        env = patch.dict(os.environ, {"HEOCR_MODELS": folder.name, "HF_HUB_OFFLINE": "1", "HEOCR_NO_UPDATE_CHECK": "1",
                                      "FAKE_TESSDATA": str(tessdata), "FAKE_LOG": str(self.cache / "log"), "FAKE_CELLS": str(cells)})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("TESSDATA_PREFIX", None)

    def read_table(self, **options):
        # The stand-in Tesseract has only "heb"; the table reader goes with the default model's name.
        real = crnn.table_document

        def as_default_model(doc, engine):
            return real(doc, SimpleNamespace(lang="heocr_modern_measured"))

        with patch.object(crnn, "table_document", as_default_model):
            return heocr.extract(scanned_pdf(scan(LEVELS)), tesseract=FAKE, ocr_model="heb", ocr_line_reader=True, **options)

    def test_a_scanned_table_without_its_reader_names_it_and_the_command(self):
        with patch.object(models, "download") as download:
            doc = self.read_table()
        download.assert_not_called()
        self.assertTrue(any(block.kind == "table" for block in doc.blocks))
        self.assertEqual(doc.flags.count(FLAG), 1)
        record = json.loads(doc.to_json())
        self.assertEqual(record["producer"]["missing_readers"], [{"name": "heocr-reader-table-v1.2", "install": COMMAND}])
        self.assertEqual(heocr.validate(record), [])

    def test_an_earlier_version_of_the_table_reader_does_not_hide_the_missing_one(self):
        (self.cache / "heocr-reader-table-v1.0.onnx").write_bytes(b"older")
        self.assertIn(FLAG, self.read_table().flags)

    def test_a_time_limit_or_a_failed_download_is_named_too(self):
        for offline, deadline, failure in (("0", 1.0, None), ("0", None, TimeoutError()), ("0", None, models.ModelError("wrong sha256"))):
            doc = document()
            doc._deadline, doc._ocr_settings = deadline, {"line_reader": True}
            with (self.subTest(deadline=deadline, failure=failure), patch.dict(os.environ, HF_HUB_OFFLINE=offline),
                  patch.object(models, "download", side_effect=failure) as download):
                for _ in range(2):
                    self.assertIs(crnn.table_document(doc, SimpleNamespace(lang="heocr_modern_measured")), doc)
                self.assertEqual(download.call_count, 0 if failure is None else 1)
            self.assertEqual(doc.flags, [FLAG])

    def test_an_installed_reader_is_not_named(self):
        doc = document()
        doc._ocr_settings = {"line_reader": True}
        with patch.object(models, "locate", return_value=Path("installed.onnx")), patch.object(crnn, "CrnnReader"):
            crnn.table_document(doc, SimpleNamespace(lang="heocr_modern_measured"))
        self.assertEqual(doc.flags, [])
        self.assertNotIn("missing_readers", doc.to_dict()["producer"])

    def test_a_bad_table_file_and_a_failed_session_keep_the_same_table_and_warning(self):
        fallback = self.read_table()
        path = self.cache / (TABLE.public_id + TABLE.suffix)
        path.write_bytes(b"not an ONNX model")
        # A corrupt download fails the pin. Pin the invented bytes too, to reach the real ONNX loader.
        pinned = replace(TABLE, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        for model in (TABLE, pinned):
            with self.subTest(pin_matches=model is pinned), patch.object(models, "TABLE_LINE_READER", model):
                doc = self.read_table()
                self.assertEqual(doc.text, fallback.text)
                self.assertEqual(doc.flags.count(FLAG), 1)
                self.assertEqual(doc.to_dict()["producer"]["missing_readers"], [{"name": TABLE.public_id, "install": COMMAND}])
                self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_no_runtime_or_file_removed_after_lookup_is_reported_once(self):
        path = self.cache / (TABLE.public_id + TABLE.suffix)
        path.write_bytes(b"pinned bytes")
        pinned = replace(TABLE, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        for failure, file, modules in (("no runtime", path, {"onnxruntime": None}), ("file removed", self.cache / "gone.onnx", {})):
            doc = document()
            doc._ocr_settings = {"line_reader": True}
            with (self.subTest(failure=failure), patch.object(models, "TABLE_LINE_READER", pinned),
                  patch.object(models, "locate", return_value=file) as locate, patch.dict(sys.modules, modules),
                  patch.object(models, "download") as download):
                for _ in range(2):
                    self.assertIs(crnn.table_document(doc, SimpleNamespace(lang="heocr_modern_measured")), doc)
                locate.assert_called_once_with(pinned)
                download.assert_not_called()
                self.assertEqual(doc.flags, [FLAG])

    def test_the_pointed_reader_is_named_once(self):
        wanted = [{"name": "heocr-reader-pointed-v2.0", "install": "heocr --download-model pointed"}]
        for flags in (["pointed_line_reader_unavailable"], ["pointed_line_reader_outdated"],
                      ["pointed_line_reader_unavailable", "pointed_line_reader_outdated"]):
            with self.subTest(flags=flags):
                self.assertEqual(document(*flags).to_dict()["producer"]["missing_readers"], wanted)

    def test_each_command_downloads_the_reader_it_names(self):
        for item in models.missing_readers(["table_line_reader_unavailable", "pointed_line_reader_unavailable"]):
            program, option, name = item["install"].split()
            self.assertEqual((program, option), ("heocr", "--download-model"))
            files = [models.public_model_id(file) for file in models.files_for(name)]
            self.assertIn(item["name"], files)

    def test_the_command_line_says_it_once_for_many_files(self):
        files = [self.cache / name for name in ("a.pdf", "b.pdf")]
        for file in files:
            file.write_bytes(scanned_pdf(scan(LEVELS)))
        for quiet in ([], ["-q"]):
            err = io.StringIO()
            with (self.subTest(quiet=quiet), patch("heocr.cli.extract", lambda *a, **k: document(FLAG)), contextlib.redirect_stderr(err)):
                main([*map(str, files), "-o", str(self.cache / "out"), *quiet])
            self.assertEqual(err.getvalue().count(COMMAND), 1)
            self.assertIn("unavailable", err.getvalue())
            self.assertNotIn("not installed", err.getvalue())


if __name__ == "__main__":
    unittest.main()
