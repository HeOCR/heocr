"""Two integration traps: a tessdata folder without ``configs/tsv``, and checksum pins written as records
write them (no Tesseract needed)."""

import hashlib
import os
import subprocess
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw

import heocr
from heocr.handwriting import HandwritingConfig
from heocr.models import pin_sha256
from heocr.ocr.crnn import CrnnReader
from heocr.ocr.phone_profile import model_pin
from heocr.ocr.specialists import load_config
from heocr.ocr.tesseract import OcrUnavailable, Tesseract

DIGEST = hashlib.sha256(b"invented model").hexdigest()


def exit_zero_without_tsv(command, timeout):
    """What Tesseract does without configs/tsv: exit code 0, plain text beside the output base, no TSV."""
    if "--version" in command:
        return subprocess.CompletedProcess(command, 0, b"tesseract 5.5.0\n", b"")
    Path(command[2]).with_suffix(".txt").write_text("plain text\n")
    return subprocess.CompletedProcess(command, 0, b"", b"read_params_file: Can't open tsv\n")


class TessdataFolderTest(unittest.TestCase):
    def folder(self, config=None):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        for language in ("heb", "eng"):
            (root / f"{language}.traineddata").write_bytes(b"invented " + language.encode())
        if config:
            (root / config).mkdir()
            (root / config / "tsv").write_text("tessedit_create_tsv 1\n")
        return root

    def failure(self, root, batch=False):
        page = Image.new("L", (600, 100), 255)
        with mock.patch("heocr.ocr.tesseract._run", side_effect=exit_zero_without_tsv):
            engine = Tesseract.find("tesseract-invented", tessdata=root)
            with self.assertRaises(OcrUnavailable) as raised:
                engine.recognize_batch([page], 300, psm=7) if batch else engine.recognize(page)
        return str(raised.exception)

    def test_the_missing_tsv_config_is_named_as_the_cause(self):
        for batch in (False, True):
            with self.subTest(batch=batch):
                self.assertIn("no configs/tsv", self.failure(self.folder(), batch))

    def test_no_cause_is_named_when_the_folder_has_the_config(self):
        for config in ("configs", "tessconfigs"):
            with self.subTest(config=config):
                self.assertEqual(self.failure(self.folder(config)), "tesseract produced no TSV output")

    def test_the_record_carries_the_flag_and_the_cause(self):
        page = Image.new("L", (600, 300), 255)
        ImageDraw.Draw(page).rectangle((100, 100, 500, 140), fill=0)
        body = BytesIO()
        page.save(body, "PNG")
        with mock.patch.dict(os.environ, {"TESSDATA_PREFIX": str(self.folder())}), \
             mock.patch("heocr.ocr.tesseract._run", side_effect=exit_zero_without_tsv):
            doc = heocr.extract(body.getvalue(), tesseract="tesseract-invented", ocr_model=None, check_numbers=False)
        record = doc.to_dict()
        self.assertEqual(heocr.validate(record), [])  # the cause holds no local path
        self.assertIn("ocr_failed", record["pages"][0]["flags"])
        (entry,) = [u for u in record["unread"] if u["reason"] == "ocr_failed"]
        self.assertIn("no configs/tsv", entry["detail"])


class ChecksumPinTest(unittest.TestCase):
    def test_a_pin_may_carry_the_records_prefix(self):
        for written in (DIGEST, f"sha256:{DIGEST}", DIGEST.upper(), f"sha256:{DIGEST.upper()}"):
            self.assertEqual(pin_sha256(written), DIGEST, written)
        for written in (None, "", "sha256:", DIGEST[:-1], f"sha256:sha256:{DIGEST}", f"md5:{DIGEST}", f"{DIGEST}0", 12):
            self.assertIsNone(pin_sha256(written), written)

    def test_the_phone_model_pin(self):
        for written in (DIGEST, f"sha256:{DIGEST}"):
            self.assertEqual(model_pin("phone-specialist", "m.traineddata", written)[1], DIGEST)
        with self.assertRaisesRegex(ValueError, "64-digit"):
            model_pin("phone-specialist", "m.traineddata", "sha256:abc")

    def test_a_specialist_routing_config(self):
        with tempfile.TemporaryDirectory() as temp:
            from heocr.ocr.specialists import CATEGORIES

            path = Path(temp) / "routes.json"
            path.write_text('{"schema": "heocr.specialists.v1", "routes": [{"category": "%s", "model": '
                            '{"path": "m.traineddata", "sha256": "sha256:%s"}}]}' % (sorted(CATEGORIES)[0], DIGEST))
            rules, _ = load_config(path)
        self.assertEqual([model.sha256 for model in rules.values()], [DIGEST])

    def test_the_crnn_pin_is_compared_without_the_prefix(self):
        with tempfile.TemporaryDirectory() as temp:
            model = Path(temp) / "line.onnx"
            model.write_bytes(b"other bytes")
            with self.assertRaisesRegex(ValueError, "mismatch"):  # the form is accepted; the bytes differ
                CrnnReader(model, f"sha256:{DIGEST}")
            with self.assertRaisesRegex(ValueError, "64-character"):
                CrnnReader(model, "sha256:nothex")

    def test_the_handwriting_pins_are_stored_without_the_prefix(self):
        config = HandwritingConfig("r.safetensors", f"sha256:{DIGEST}", mode="force",
                                   segmenter="s.safetensors", segmenter_sha256=f"sha256:{DIGEST}")
        self.assertEqual((config.sha256, config.segmenter_sha256), (DIGEST, DIGEST))
        self.assertEqual(config.provenance()["recognizer"], f"sha256:{DIGEST}")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            HandwritingConfig("r.safetensors", "sha256:nothex", mode="force")


if __name__ == "__main__":
    unittest.main()
