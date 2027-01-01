"""Instructions for a missing optional Office converter, using invented files."""

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import heocr
from heocr.cli import main
from tests.synth.cfb import make_cfb


class ConverterHintTest(unittest.TestCase):
    def test_missing_office_points_to_cli_option_and_matching_format(self):
        cases = (
            (b"{\\rtf1 Hello}", "docx"),
            (make_cfb(["WordDocument", "1Table"]), "docx"),
            (make_cfb(["Workbook"]), "xlsx"),
            (make_cfb(["PowerPoint Document"]), "pptx"),
        )
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"HEOCR_SOFFICE": ""}), \
                mock.patch("heocr.office_switches.MAC_TEXT", False), \
                mock.patch("heocr.convert.shutil.which", return_value=None), \
                mock.patch("heocr.convert._MAC_APP", str(Path(folder) / "absent")):
            path = Path(folder) / "input"
            for body, target in cases:
                with self.subTest(target=target):
                    path.write_bytes(body)
                    record = heocr.extract(body)
                    self.assertIn("soffice=", record.unread[0].detail)
                    error = self.run_cli(path)
                    self.assertIn("converter_unavailable", error)
                    self.assertIn("--soffice", error)
                    self.assertNotIn("soffice=", error)
                    self.assertIn("." + target, error)
            self.assertEqual(self.run_cli(path, "--quiet"), "")
            off = self.run_cli(path, "--no-convert")
            self.assertIn("conversion turned off", off)
            self.assertNotIn("--soffice", off)

    def run_cli(self, path, *args):
        error = io.StringIO()
        with contextlib.redirect_stderr(error), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main([str(path), *args]), 0)
        return error.getvalue()
