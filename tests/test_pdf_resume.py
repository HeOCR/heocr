"""Invented PDF reads interrupted between and during pages."""
import io
import os
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from heocr import cli
from heocr.contract import Document
from heocr.pdf import reader, resume
from tests.synth.pdf import PdfPage, lines_block, make_pdf


def book(count=11, word="אור"):
    return make_pdf([PdfPage(lines_block(["ספר העננים", f"{word} בין העצים ביום {i}", "ומעליהם הירח"]))
                     for i in range(count)])


class ResumePDF(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "weather.pdf"
        self.path.write_bytes(book())
        self.cache = self.path.parent / "cache"
        local = patch.object(resume, "_root", return_value=self.cache)
        local.start()
        self.addCleanup(local.stop)

    def invoke(self, *options, stop=None, error=KeyboardInterrupt):
        self.seen = []
        output = io.StringIO()
        messages = io.StringIO()
        original = reader._read_page

        def page(doc, index, *args):
            self.seen.append(index)
            original(doc, index, *args)
            if index == stop:
                raise error()

        with (patch.object(reader, "_read_page", page), redirect_stdout(output), redirect_stderr(messages)):
            status = cli._main([str(self.path), "--no-ocr", "--format", "json", *options])
        self.assertEqual(status, 0 if stop is None else 130, messages.getvalue())
        self.messages = messages.getvalue()
        return output.getvalue()

    def saved(self):
        files = list(self.cache.glob("*.pages"))
        self.assertEqual(len(files), 1)
        return files[0]

    def test_resume_replays_raw_pages_before_finalizing(self):
        reference = self.invoke("--no-resume")
        self.assertTrue(reference)
        self.assertFalse(self.cache.exists())
        self.assertEqual(self.invoke(stop=4), "")
        path = self.saved()
        if os.name != "nt":
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(path.parent.stat().st_mode & 0o777, 0o700)
        self.assertIn("1–4", self.messages)
        self.assertIn(str(path), self.messages)
        self.assertIn("same command", self.messages)
        self.assertEqual(self.invoke(), reference)
        self.assertEqual(self.seen, list(range(4, 11)))
        self.assertFalse(path.exists())

    def test_crash_and_torn_tail(self):
        reference = self.invoke()
        with self.assertRaises(RuntimeError):
            self.invoke(stop=5, error=RuntimeError)
        with self.saved().open("r+b") as file:
            file.truncate(os.fstat(file.fileno()).st_size - 10)
        self.assertEqual(self.invoke(), reference)
        self.assertEqual(self.seen[0], 4)

    def test_expiry_and_opt_out(self):
        self.invoke(stop=2)
        path = self.saved()
        self.invoke("--no-resume")
        self.assertEqual(self.seen[0], 0)
        self.assertTrue(path.exists())
        old = time.time() - resume.LIFETIME - 60
        os.utime(path, (old, old))
        self.invoke("--max-pages", "3")
        self.assertFalse(path.exists())
        self.assertFalse(list(self.cache.iterdir()))

    def test_settings_and_source_are_part_of_identity(self):
        self.invoke(stop=2)
        path = self.saved()
        self.invoke("--no-repairs")
        self.assertEqual(self.seen[0], 0)
        self.path.write_bytes(book(word="גשם"))
        self.invoke()
        self.assertEqual(self.seen[0], 0)
        self.assertTrue(path.exists())

    def test_different_model_at_same_path_and_different_engine(self):
        doc = Document("abc", 123, "pdf", "signature")
        doc._ocr_settings = {"lang": "heb", "cmd": None}
        model = self.path.with_suffix(".traineddata")
        model.write_bytes(b"first")
        options = {"ocr_model": str(model)}
        with patch("heocr.ocr.tesseract.Tesseract.find", side_effect=reader.OcrUnavailable()):
            first = resume._key(doc, options)
            model.write_bytes(b"other")
            self.assertNotEqual(first, resume._key(doc, options))
            model.write_bytes(b"first")
            with patch("heocr.__version__", "changed"):
                self.assertNotEqual(first, resume._key(doc, options))

    def test_short_request_does_not_create_a_cache(self):
        self.invoke("--max-pages", "3", stop=1)
        self.path.write_bytes(book(4))
        self.invoke(stop=2)
        self.assertFalse(self.cache.exists())

    def test_deadline_retains_completed_prefix(self):
        options = ("--time-limit", "90")
        expected = self.invoke(*options)
        with patch.object(reader, "time_up", side_effect=lambda doc: len(doc.pages) >= 3):
            self.invoke(*options)
        self.saved()
        self.assertEqual(self.invoke(*options), expected)
        self.assertEqual(self.seen[0], 3)

    @unittest.skipIf(os.name == "nt", "POSIX modes")
    def test_public_directory_is_refused(self):
        self.cache.mkdir()
        self.cache.chmod(0o755)
        self.invoke(stop=2)
        self.assertIn("not private", self.messages)
        self.assertFalse(list(self.cache.iterdir()))

    def test_prefix_survives_output_failure(self):
        reference = self.invoke()
        destination = self.path.parent / "out.json"
        with patch.object(cli, "write_output", side_effect=OSError("disk full")):
            with redirect_stderr(io.StringIO()):
                self.assertEqual(cli._main([str(self.path), "--no-ocr", "--format", "json",
                                            "--output", str(destination)]), 1)
        path = self.saved()
        self.invoke("--output", str(destination))
        self.assertEqual(self.seen, [])
        self.assertEqual(destination.read_text(encoding="utf-8"), reference)
        self.assertFalse(path.exists())

    def test_in_use_stream_is_left_alone(self):
        reference = self.invoke()
        self.invoke(stop=4)
        path = self.saved()
        with resume._open(path, False):
            self.assertEqual(self.invoke(), reference)
            self.assertEqual(self.seen[0], 0)
            self.assertTrue(path.exists())
        self.assertEqual(self.invoke(), reference)
        self.assertEqual(self.seen[0], 4)

    def test_private_evidence_round_trip(self):
        from collections import Counter

        from heocr.ocr.note_marks import Raised
        from heocr.pdf import _page_data
        from heocr.pdf.fontdigits import DigitFont, DigitFonts

        digits = DigitFonts()
        font = DigitFont("Rain", {"6": (1., 2., 3.)}, checked={45, 46})
        font.by_glyph[("6", "9")] += 1
        digits.fonts[("Rain", "face")] = font
        digits.votes[("Rain", (5, 6, 7))] = Counter({"9": 2})
        evidence = [digits, Raised("עננים", "גשם", "9"), {2: "(", 4: ")"}]
        restored = _page_data.unpack(_page_data.pack(evidence))
        self.assertEqual(restored, evidence)
        self.assertEqual(restored[1].text, "9")
        self.assertEqual(restored[0].fonts[("Rain", "face")].by_glyph[("7", "8")], 0)
