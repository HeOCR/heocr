"""HeOCR's line reader is the default on scans, and only there (``heocr.pdf.reader._own_line_reader``)."""
from __future__ import annotations

import io
import os
import tempfile
import unittest
from http.client import IncompleteRead
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import heocr
from heocr import models
from heocr.contract import Document
from heocr.ocr.crnn import line_reader_for
from heocr.pdf import reader

SCAN = {"cmd": None, "lang": "heb", "psm": 3, "model": "heocr_modern_measured", "photo_pieces": True, "line_reader": True}


class WhereTest(unittest.TestCase):
    def reads(self, *, settings=None, photo=False, page_class="T5", signals=None, lang="heocr_modern_measured", psm=3, given=None, rtl=True):
        """The line model while the page is read, and after it."""
        doc = SimpleNamespace(_ocr_settings={**SCAN, **(settings or {})}, _crnn=given, _photo=photo, _rtl=rtl,
                              _hybrid=None, _handwriting=None, _table_proposer=None, options={})
        with mock.patch.object(reader, "engine_for", return_value=SimpleNamespace(lang=lang, psm=psm)), \
                mock.patch("heocr.ocr.crnn.line_reader_for", side_effect=lambda doc, model: f"ours for {model}"):
            with reader._own_line_reader(doc, page_class, signals or {}):
                inside = doc._crnn
        return inside, doc._crnn

    def test_a_scan_of_a_modern_document(self):
        self.assertEqual(self.reads(), ("ours for heocr_modern_measured", None))

    def test_number_warnings_keep_the_scan_line_reader(self):
        self.assertEqual(self.reads(settings={"flag_numbers": True}), self.reads())

    def test_official_folio_order_keeps_the_scan_line_reader(self):
        for punctuation in (False, True):
            with self.subTest(punctuation=punctuation):
                settings = {"official_order": True, "boundary_punctuation": punctuation}
                self.assertEqual(self.reads(settings=settings), ("ours for heocr_modern_measured", None))

    def test_print_that_is_named_also_where_it_looks_like_a_photo(self):
        for model in ("heocr_phist_measured", "heocr_literature", "heocr_pointed"):
            self.assertEqual(self.reads(lang=model), (f"ours for {model}", None))
            self.assertEqual(self.reads(lang=model, photo=True), (f"ours for {model}", None))
            self.assertEqual(self.reads(lang=model, page_class="T4", signals={"image_coverage": 1.0}), (f"ours for {model}", None))
            self.assertEqual(self.reads(lang=model, page_class="T3", signals={"image_coverage": 1.0}), (f"ours for {model}", None))
            self.assertEqual(self.reads(lang=model, page_class="T4", signals={"image_coverage": 0.4}), (None, None))

    def test_everything_else_is_left_as_it_was(self):
        for case in ({"photo": True}, {"page_class": "T1"}, {"page_class": "T4"}, {"lang": "heb"}, {"lang": "heocr_modern_v1"}, {"psm": 4},
                     {"rtl": False}, {"settings": {"line_reader": False}}, {"settings": {"model": "auto"}}, {"settings": {"layout": "v1"}}):
            with self.subTest(case):
                self.assertEqual(self.reads(**case), (None, None))

    def test_pointed_lines_stay_only_for_the_modern_reader_on_a_scan_with_hidden_text(self):
        behind = {"image_coverage": 1.0, "invisible_share": 1.0}
        for lang, signals, stay in (("heocr_modern_measured", behind, True), ("heocr_modern_measured", {}, False),
                                    ("heocr_literature", behind, False), ("heocr_pointed", behind, False)):
            doc = SimpleNamespace(_ocr_settings=SCAN, _crnn=None, _photo=False, _rtl=True, _hybrid=None, _handwriting=None,
                                  _table_proposer=None, _keep_points=False, options={})
            with self.subTest(lang=lang, signals=signals), \
                    mock.patch.object(reader, "engine_for", return_value=SimpleNamespace(lang=lang, psm=3)), \
                    mock.patch("heocr.ocr.crnn.line_reader_for", return_value="ours"):
                with reader._own_line_reader(doc, "T5", signals):
                    self.assertIs(doc._keep_points, stay)
                self.assertIs(doc._keep_points, False)

    def test_the_callers_own_line_model_stays(self):
        self.assertEqual(self.reads(given="theirs"), ("theirs", "theirs"))
        self.assertEqual(self.reads(given="theirs", photo=True), ("theirs", "theirs"))

    def test_the_model_is_put_away_when_reading_fails(self):
        doc = SimpleNamespace(_ocr_settings=SCAN, _crnn=None, _photo=False, _rtl=True, _hybrid=None, _handwriting=None, _table_proposer=None, options={})
        with mock.patch.object(reader, "engine_for", return_value=SimpleNamespace(lang="heocr_modern_measured", psm=3)), \
                mock.patch("heocr.ocr.crnn.line_reader_for", return_value="ours"), self.assertRaises(KeyError):
            with reader._own_line_reader(doc, "T5", {}):
                raise KeyError
        self.assertIsNone(doc._crnn)


class LoadTest(unittest.TestCase):
    def setUp(self):
        offline = mock.patch.dict(os.environ, HF_HUB_OFFLINE="1")
        offline.start()
        self.addCleanup(offline.stop)
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.cache = Path(cache.name)
        patch = mock.patch.object(models, "cache_dir", return_value=self.cache)
        patch.start()
        self.addCleanup(patch.stop)

    def test_first_pointed_page_upgrades_an_old_cache_once(self):
        current = models.POINTED_LINE_READER
        doc = Document(sha256="0" * 64, size=1, format="pdf", format_evidence="")
        old = self.cache / "heocr-reader-pointed-v1.1.onnx"
        old.write_bytes(b"old")
        path = self.cache / "heocr-reader-pointed-v2.0.onnx"
        with mock.patch.dict(os.environ, HF_HUB_OFFLINE="0"), \
                mock.patch.object(models, "download", return_value=path) as download, \
                mock.patch("heocr.ocr.crnn.CrnnReader", return_value=SimpleNamespace(sha256=current.sha256)) as load:
            reader = line_reader_for(doc, "heocr_pointed")
            self.assertIs(line_reader_for(doc, "heocr_pointed"), reader)
            download.assert_called_once_with(current.public_id, timeout=10)
            load.assert_called_once_with(path, current.sha256)
        self.assertEqual(old.read_bytes(), b"old")

    def test_an_older_pointed_reader_never_stands_in(self):
        for name in ("heocr-reader-pointed-v1.0.onnx", "heocr-reader-pointed-v1.1.onnx", "heocr_lines_pointed.onnx"):
            (self.cache / name).write_bytes(b"older")
        failures = [("YES", None, None, 0), ("0", 1, None, 0), ("0", None, TimeoutError(), 1), ("0", None, IncompleteRead(b""), 1)]
        for offline, deadline, failure, attempts in failures:
            with self.subTest(offline=offline, deadline=deadline, failure=failure):
                doc = Document(sha256="0" * 64, size=1, format="pdf", format_evidence="")
                doc._deadline = deadline
                with mock.patch.dict(os.environ, HF_HUB_OFFLINE=offline), \
                        mock.patch.object(models, "download", side_effect=failure) as download, \
                        mock.patch("heocr.ocr.crnn._print_reader_for_pointed", return_value="print reader"), \
                        mock.patch("heocr.ocr.crnn.CrnnReader") as load:
                    self.assertEqual(line_reader_for(doc, "heocr_pointed"), "print reader")
                self.assertEqual(download.call_count, attempts)
                load.assert_not_called()
                self.assertEqual(doc.flags, ["pointed_line_reader_unavailable"])

    def test_pointed_prefers_pinned_local_reader_and_records_its_version(self):
        doc = Document(sha256="0" * 64, size=1, format="pdf", format_evidence="")
        current = models.POINTED_LINE_READER
        path = self.cache / "heocr-reader-pointed-v2.0.onnx"
        path.write_bytes(b"fixture")
        (self.cache / "heocr-reader-pointed-v1.1.onnx").write_bytes(b"old")
        with mock.patch.object(models, "sha256_of", side_effect=lambda p: current.sha256 if p == path else "0" * 64), \
                mock.patch("heocr.ocr.crnn.CrnnReader", return_value=SimpleNamespace(sha256=current.sha256)) as load:
            pointed = line_reader_for(doc, "heocr_pointed")
            self.assertIs(line_reader_for(doc, "heocr_pointed"), pointed)
            load.assert_called_once_with(path, current.sha256)
        self.assertEqual(pointed.min_confidence, 0.80)
        self.assertFalse(pointed.settles_words)
        components = models.component_aliases(doc.components)
        for name in ("heocr_lines_pointed", "heocr-reader-pointed-v2.0"):
            self.assertEqual(components["line_reader:" + name], "sha256:" + current.sha256)
        self.assertNotIn("line_reader:heocr-reader-pointed-v1.1", components)

    def test_automatic_pointing_prior_is_loaded_only_without_deadline(self):
        current = models.POINTED_LINE_READER
        for deadline, enabled in [(None, True), (1, False)]:
            doc = Document(sha256="0" * 64, size=1, format="pdf", format_evidence="")
            doc._deadline = deadline
            reader = SimpleNamespace(sha256=current.sha256, pointing_prior=None)
            prior = SimpleNamespace(sha256="a" * 64)
            with mock.patch("heocr.ocr.crnn._load_line_reader", return_value=reader), \
                    mock.patch("heocr.ocr.nakdan.installed_prior", return_value=prior) as load:
                self.assertIs(line_reader_for(doc, "heocr_pointed"), reader)
                self.assertIs(line_reader_for(doc, "heocr_pointed"), reader)
                self.assertEqual(load.call_count, int(enabled))
                self.assertIs(reader.pointing_prior, prior if enabled else None)
                self.assertEqual("pointing_prior:dicta-menaked" in doc.components, enabled)

    def test_invalid_automatic_prior_leaves_the_pointed_reader_available(self):
        (self.cache / "dicta-menaked-4dfc20b9.onnx").write_bytes(b"invalid")
        doc = Document(sha256="0" * 64, size=1, format="pdf", format_evidence="")
        reader = SimpleNamespace(sha256=models.POINTED_LINE_READER.sha256, pointing_prior=None)
        with mock.patch("heocr.ocr.crnn._load_line_reader", return_value=reader):
            self.assertIs(line_reader_for(doc, "heocr_pointed"), reader)
        self.assertIsNone(reader.pointing_prior)
        self.assertEqual(doc.flags, [])

    def test_pointed_download_pins_the_published_revision(self):
        current = models.POINTED_LINE_READER
        self.assertEqual(models.files_for("pointed"), ("heocr_pointed", current.name))
        self.assertEqual(models.internal_model_name("heocr-reader-pointed-v2.0"), current.name)
        self.assertEqual(current.sha256, "03d83ac70f09017ae4d05502a6a24add2699e4ef7ee5d394edae01dd8113bfc1")
        self.assertEqual(current.size, 18_319_243)
        self.assertRegex(current.hf_revision, r"^[0-9a-f]{40}$")
        with mock.patch("urllib.request.urlopen", return_value=io.BytesIO(b"wrong")) as get:
            with self.assertRaisesRegex(models.ModelError, "pinned sha256"):
                models.download(current.name)
        self.assertEqual(get.call_args.args[0].full_url,
                         f"https://huggingface.co/HeOCR/heocr-reader-pointed/resolve/{current.hf_revision}/heocr-reader-pointed-v2.0.onnx")
        self.assertEqual(list(self.cache.iterdir()), [])
        for retired in ("heocr-reader-pointed-v1.0", "heocr-reader-pointed-v1.1"):
            with self.assertRaisesRegex(models.ModelError, "unknown model"):
                models.download(retired)

    def test_without_the_file_the_document_says_so_once(self):
        doc = Document(sha256="0" * 64, size=1, format="pdf", format_evidence="")
        with mock.patch.object(models, "locate", side_effect=models.ModelError("not here")):
            self.assertIsNone(line_reader_for(doc, "heocr_modern_measured"))
            self.assertIsNone(line_reader_for(doc, "heocr_modern_measured"))
            self.assertEqual(doc.flags, ["line_reader_unavailable"])
            self.assertIsNone(line_reader_for(doc, "heocr_pointed"))
            self.assertIsNone(line_reader_for(doc, "heocr_literature"))
        self.assertEqual(doc.flags, ["line_reader_unavailable", "pointed_line_reader_unavailable", "print_line_reader_unavailable"])

    def test_without_the_print_reader_old_print_gets_the_modern_one(self):
        doc = Document(sha256="0" * 64, size=1, format="pdf", format_evidence="")

        def locate(model):
            if model in (models.PRINT_LINE_READER, models.POINTED_LINE_READER):
                raise models.ModelError("not downloaded")
            return "file"

        with mock.patch.object(models, "locate", side_effect=locate), \
                mock.patch("heocr.ocr.crnn.CrnnReader", side_effect=lambda path, sha256: SimpleNamespace(min_confidence=None, sha256=sha256)):
            modern = line_reader_for(doc, "heocr_modern_measured")
            self.assertIs(line_reader_for(doc, "heocr_phist_measured"), modern)
            self.assertIsNone(line_reader_for(doc, "heocr_literature"))  # it read a modern sans worse than Tesseract there
            self.assertIsNone(line_reader_for(doc, "heocr_pointed"))  # it writes no vowel marks
        self.assertEqual(modern.sha256, models.LINE_READER.sha256)
        self.assertEqual(doc.flags, ["print_line_reader_unavailable", "modern_line_reader_for_print", "pointed_line_reader_unavailable"])
        self.assertEqual(list(doc.components), ["line_reader:" + models.LINE_READER.name])

    def test_without_the_pointed_reader_pointed_print_gets_the_print_one(self):
        doc = Document(sha256="0" * 64, size=1, format="pdf", format_evidence="")

        def locate(model):
            if model is models.POINTED_LINE_READER:
                raise models.ModelError("not downloaded")
            return "file"

        with mock.patch.object(models, "locate", side_effect=locate), \
                mock.patch("heocr.ocr.crnn.CrnnReader", side_effect=lambda path, sha256: SimpleNamespace(min_confidence=0.927, sha256=sha256)):
            pointed = line_reader_for(doc, "heocr_pointed")
            self.assertIs(line_reader_for(doc, "heocr_pointed"), pointed)
        self.assertEqual((pointed.sha256, pointed.min_confidence, pointed.canonical_marks, pointed.settles_words),
                         (models.PRINT_LINE_READER.sha256, 0.80, True, False))
        self.assertEqual(doc.flags, ["pointed_line_reader_unavailable"])
        self.assertEqual(list(doc.components), ["line_reader:" + models.PRINT_LINE_READER.name])

    def test_pointed_print_has_its_own_limit(self):
        doc = Document(sha256="0" * 64, size=1, format="pdf", format_evidence="")
        with mock.patch.object(models, "locate", return_value="file"), \
                mock.patch("heocr.ocr.crnn.CrnnReader", side_effect=lambda path, sha256: SimpleNamespace(min_confidence=0.927, sha256=sha256)):
            readers = {model: line_reader_for(doc, model) for model in models.LINE_READERS}
        self.assertEqual({model: r.min_confidence for model, r in readers.items()},
                         {"heocr_modern_measured": 0.927, "heocr_phist_measured": 0.927, "heocr_literature": 0.927, "heocr_pointed": 0.80})
        self.assertEqual([model for model, r in readers.items() if r.settles_words], ["heocr_modern_measured"])
        self.assertEqual(readers["heocr_pointed"].sha256, models.POINTED_LINE_READER.sha256)

    def test_the_switch(self):
        page = b"<p>\xd7\xa9\xd7\x9c\xd7\x95\xd7\x9d</p>"
        self.assertNotIn("line_reader", heocr.extract(page).options["ocr"])
        self.assertIs(heocr.extract(page, ocr_line_reader=False).options["ocr"]["line_reader"], False)
        self.assertNotIn("line_reader", heocr.extract(page, ocr_line_reader=False)._ocr_settings)
        with self.assertRaisesRegex(ValueError, "ocr_line_reader needs OCR"):
            heocr.extract(page, ocr=False, ocr_line_reader=True)

    def test_the_file_is_bundled_and_can_be_downloaded(self):
        self.assertTrue(models.LINE_READER.bundled)
        self.assertEqual(models.LINE_READER.suffix, ".onnx")
        self.assertIs(models.other_files()[models.LINE_READER.name], models.LINE_READER)
        self.assertTrue(models.PRINT_LINE_READER.bundled)  # since 0.4.10, the int8 v1.1
        self.assertIs(models.other_files()[models.PRINT_LINE_READER.name], models.PRINT_LINE_READER)
        self.assertFalse(models.POINTED_LINE_READER.bundled)  # a download; pointed print falls back to the print reader
        self.assertIs(models.other_files()[models.POINTED_LINE_READER.name], models.POINTED_LINE_READER)
        self.assertEqual(models.public_model_id(models.POINTED_LINE_READER.name), "heocr-reader-pointed-v2.0")


if __name__ == "__main__":
    unittest.main()
