"""An earlier release's pointed line reader in the cache: its successor is fetched when a page needs it, or the user is told how."""
import contextlib
import io
import os
import tempfile
import unittest
from http.client import IncompleteRead
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from heocr import extract, models
from heocr.cli import main
from heocr.contract import Document
from heocr.ocr import crnn

CURRENT = models.POINTED_LINE_READER
FLAG = "pointed_line_reader_outdated"
OLDER = ("heocr-reader-pointed-v1.0.onnx", "heocr-reader-pointed-v1.1.onnx", "heocr_lines_pointed.onnx")


class PointedReaderUpdateTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cache = Path(folder.name)
        for item in (patch.dict(os.environ, {"HEOCR_MODELS": folder.name, "HF_HUB_OFFLINE": "0", "HEOCR_NO_UPDATE_CHECK": "1"}),
                     patch.object(crnn, "_pointed_update_failed", None),
                     patch.object(crnn, "CrnnReader", lambda path, sha256: SimpleNamespace(path=path, sha256=sha256)),
                     patch("heocr.ocr.nakdan.installed_prior", return_value=None)):
            item.start()
            self.addCleanup(item.stop)

    def document(self, deadline=None):
        doc = Document(sha256="0" * 64, size=1, format="png", format_evidence="")
        doc._deadline = deadline
        return doc

    def fetched(self, name, *, timeout):
        path = self.cache / "heocr-reader-pointed-v2.0.onnx"
        path.write_bytes(b"fetched")
        return path

    def older(self, name=OLDER[1]):
        (self.cache / name).write_bytes(b"older")

    def test_an_earlier_reader_is_followed_by_the_current_one(self):
        for name in OLDER:
            with self.subTest(name=name), patch.object(models, "download", side_effect=self.fetched) as download:
                self.older(name)
                doc = self.document()
                reader = crnn._local_pointed_reader(doc)
                self.assertEqual((reader.path.name, reader.sha256), ("heocr-reader-pointed-v2.0.onnx", CURRENT.sha256))
                self.assertIs(crnn._local_pointed_reader(doc), reader)
                download.assert_called_once_with(CURRENT.public_id, timeout=10)
                self.assertEqual(doc.flags, [])
                self.assertEqual((self.cache / name).read_bytes(), b"older")  # the user's file is left alone
            for path in self.cache.iterdir():
                path.unlink()

    def test_nothing_is_fetched_where_no_pointed_reader_was_installed(self):
        (self.cache / "heocr-reader-print-v1.0.onnx").write_bytes(b"another reader")
        doc = self.document()
        with patch.object(models, "download") as download:
            self.assertIsNone(crnn._local_pointed_reader(doc))
        download.assert_not_called()
        self.assertEqual(doc.flags, [])

    def test_offline_or_under_a_time_limit_the_document_is_flagged(self):
        self.older()
        for offline, deadline in (("1", None), ("yes", None), ("0", 1.0)):
            doc = self.document(deadline)
            with (self.subTest(offline=offline, deadline=deadline), patch.dict(os.environ, HF_HUB_OFFLINE=offline),
                  patch.object(models, "download") as download):
                self.assertIsNone(crnn._local_pointed_reader(doc))
                download.assert_not_called()
                self.assertEqual(doc.flags, [FLAG])

    def test_a_failed_download_is_flagged_and_not_tried_on_every_document(self):
        self.older()
        for failure in (TimeoutError(), IncompleteRead(b""), PermissionError(), models.ModelError("wrong sha256")):
            with (self.subTest(failure=failure), patch.object(crnn, "_pointed_update_failed", None),
                  patch.object(models, "download", side_effect=failure) as download):
                for _ in range(3):
                    doc = self.document()
                    self.assertIsNone(crnn._local_pointed_reader(doc))
                    self.assertEqual(doc.flags, [FLAG])
                self.assertEqual(download.call_count, 1)
                with patch.object(crnn, "POINTED_UPDATE_RETRY", 0.0):  # later it is tried again
                    crnn._local_pointed_reader(self.document())
                self.assertEqual(download.call_count, 2)

    def page(self):
        out = io.BytesIO()
        Image.new("L", (300, 200), 250).save(out, "PNG")
        return out.getvalue()

    def test_opening_a_document_fetches_nothing_and_keeps_the_page_probe(self):
        with patch("heocr.pdf.reader._ocr_page"), patch.object(models, "download") as download:
            self.assertFalse(extract(self.page())._pointed_pass)
            self.older()
            self.assertTrue(extract(self.page())._pointed_pass)
            self.assertFalse(extract(self.page(), ocr_pointed=False)._pointed_pass)
        download.assert_not_called()

    def test_the_command_line_says_once_how_to_update(self):
        files = []
        for name in ("a.png", "b.png"):
            files.append(self.cache / name)
            files[-1].write_bytes(self.page())
        out = self.cache / "out"

        def flagged(*args, **kwargs):
            doc = self.document()
            doc.flags.append(FLAG)
            return doc

        for quiet in ([], ["-q"]):
            err = io.StringIO()
            with self.subTest(quiet=quiet), patch("heocr.cli.extract", flagged), contextlib.redirect_stderr(err):
                main([*map(str, files), "-o", str(out), *quiet])
            self.assertEqual(err.getvalue().count("heocr --download-model pointed"), 1)


if __name__ == "__main__":
    unittest.main()
