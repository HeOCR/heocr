"""The optional reader of phone photos runs only when it is asked for, and only on the lines of a photo."""
import contextlib
import io
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from heocr import cli, extract, models
from heocr.ocr import crnn
from heocr.pdf import reader as pages

PHONE, USUAL = models.PHONE_LINE_READER, models.LINE_READER
ENGINE = SimpleNamespace(lang="heocr_modern_measured", psm=3)


def document(**options):
    doc = extract(b"An invented document", **options)
    doc._rtl = True
    doc._ocr_settings.pop("detect_pointed")  # as the page sample leaves it
    return doc


def load(doc, model):
    return SimpleNamespace(sha256=model.sha256, min_confidence=0.9, settles_words=False)


class PhoneReaderTest(unittest.TestCase):
    def test_only_when_asked_for(self):
        for asked, model in ((False, USUAL), (True, PHONE)):
            doc = document(ocr_phone_reader=asked)
            self.assertEqual("phone_reader" in doc.to_dict()["options"]["ocr"], asked)
            with patch.object(crnn, "_load_line_reader", side_effect=load) as loaded:
                reader = pages._photo_line_reader(doc, ENGINE)
                self.assertIs(pages._photo_line_reader(doc, ENGINE), reader)
                loaded.assert_called_once_with(doc, model)
            self.assertEqual(reader.sha256, model.sha256)
            self.assertTrue(reader.settles_words)
            self.assertEqual(doc.components, {"line_reader:" + model.name: "sha256:" + model.sha256})

    def test_a_scan_keeps_the_usual_reader(self):
        doc = document(ocr_phone_reader=True)
        with patch.object(crnn, "_load_line_reader", side_effect=load):
            self.assertEqual(crnn.line_reader_for(doc, ENGINE.lang).sha256, USUAL.sha256)

    def test_a_photo_outside_the_line_readers_route_stays_outside(self):
        for change in ({"ocr_line_reader": False}, {"ocr_phone_reader": True, "ocr_line_reader": False}):
            self.assertIsNone(pages._photo_line_reader(document(**change), ENGINE))
        other = SimpleNamespace(lang="heocr_pointed", psm=3)
        self.assertIsNone(pages._photo_line_reader(document(ocr_phone_reader=True), other))

    def test_unavailable_file_falls_back_once_and_says_how_to_get_it(self):
        doc = document(ocr_phone_reader=True)

        def missing(doc, model):
            if model is PHONE:
                raise models.ModelError("missing")
            return load(doc, model)

        with patch.object(crnn, "_load_line_reader", side_effect=missing) as loaded:
            for _ in range(2):
                self.assertEqual(pages._photo_line_reader(doc, ENGINE).sha256, USUAL.sha256)
            self.assertEqual(loaded.call_count, 2)
        self.assertEqual(doc.flags.count("phone_line_reader_unavailable"), 1)
        self.assertIn({"name": PHONE.public_id, "install": "heocr --download-model heocr-reader-phone-v1.0"},
                      models.missing_readers(doc.flags))

    def test_it_shares_the_pointed_and_table_steps(self):
        self.assertEqual(models.MODERN_READERS, {USUAL.sha256, PHONE.sha256})
        doc, cells, pointed = document(), SimpleNamespace(), SimpleNamespace()
        doc._crnn = load(doc, PHONE)
        with patch.object(crnn, "_specialist_path", return_value=Path("cells")), patch.object(crnn, "CrnnReader", return_value=cells):
            self.assertIs(crnn.table_document(doc, ENGINE)._crnn, cells)
        with patch.object(crnn, "_local_pointed_reader", return_value=pointed):
            lines = [crnn.LineReading("בית"), crnn.LineReading("בַּיִת")]
            self.assertEqual(crnn.pointed_lines(doc, doc._crnn, lines), (pointed, [1]))

    def test_cli_and_download(self):
        parse = cli._parser().parse_args
        self.assertFalse(parse([]).ocr_phone_reader)
        self.assertTrue(parse(["--ocr-phone-reader"]).ocr_phone_reader)
        self.assertFalse(PHONE.bundled)
        self.assertTrue(PHONE.url.endswith(f"/resolve/{PHONE.hf_revision}/{PHONE.public_id}.onnx"))
        with patch.object(models, "download", return_value=Path("invented")) as download, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(["--download-model", "auto"]), 0)
            self.assertNotIn(PHONE.name, [call.args[0] for call in download.call_args_list])
            download.reset_mock()
            self.assertEqual(cli.main(["--download-model", PHONE.public_id]), 0)
            download.assert_called_once_with(PHONE.name)


if __name__ == "__main__":
    unittest.main()
