"""The optional system tool is simulated. These tests work without macOS."""
import contextlib
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from defusedxml import ElementTree

import heocr
from heocr.cli import main
from heocr.convert import ConversionError
from tests.synth.cfb import make_cfb


RTF = br"{\rtf1 Hello}"
DOC = make_cfb(["WordDocument", "1Table"])


class MacTextTest(unittest.TestCase):
    def setUp(self):
        for target, value in (("heocr.convert.sys.platform", "darwin"), ("heocr.convert._installed", lambda: None)):
            mode = patch(target, value)
            mode.start()
            self.addCleanup(mode.stop)
        tool = patch("heocr.mac_text.subprocess.run")
        self.run_tool = tool.start()
        self.addCleanup(tool.stop)
        self.run_tool.return_value.stdout = "שלום\t123\nעוד".encode()

    def test_sandbox_and_provenance(self):
        for body, fmt in ((RTF, "rtf"), (DOC, "doc")):
            doc = heocr.extract(body, ocr=False, convert_timeout=12)
            argv = self.run_tool.call_args.args[0]
            self.assertEqual(argv[0], "/usr/bin/sandbox-exec")
            self.assertIn("(deny network*)", argv[2])
            self.assertIn("-noload", argv)
            self.assertIn("-stdin", argv)
            self.assertIn(fmt, argv)
            self.assertEqual(self.run_tool.call_args.kwargs["input"], body)
            self.assertEqual(self.run_tool.call_args.kwargs["timeout"], 12)
            self.assertEqual(doc.text.strip(), "שלום\t123\nעוד")
            self.assertEqual(doc.options["convert"]["engine"], "textutil")
            self.assertEqual(doc.blocks[0].source, "textutil")
            self.assertIn("textutil_text_only", doc.flags)
            self.assertEqual([u.reason for u in doc.unread], ["office_text_only"])
            self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_picture_and_one_cli_warning(self):
        for body in (br"{\rtf1 text{\pict\pngblip 00}}", DOC + b"\x00\x6e\x1e\xf0\x03\0\0\0abc"):
            self.assertEqual([u.reason for u in heocr.extract(body).unread], ["image_not_read"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input"
            path.write_bytes(body)
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main([str(path), "--no-ocr"]), 0)
            self.assertEqual(len(err.getvalue().strip().splitlines()), 1)
            for hint in ("pictures", "Tables", "fields", "notes", "DOCX"):
                self.assertIn(hint, err.getvalue())

    def test_never_override_settings_or_retry_after_office_error(self):
        heocr.extract(DOC, convert=False)
        with patch("heocr.convert.LibreOffice.find", side_effect=ConversionError("conversion_failed", "failed")):
            heocr.extract(DOC, soffice="explicit")
            with patch("heocr.convert._installed", return_value="installed"):
                heocr.extract(RTF)
            with patch("heocr.convert.sys.platform", "linux"):
                heocr.extract(DOC)
            heocr.extract(make_cfb(["Workbook"]))
            heocr.extract(make_cfb(["PowerPoint Document"]))
        self.run_tool.assert_not_called()

    def test_fail_closed(self):
        for problem, reason in ((OSError(), "conversion_failed"), (subprocess.TimeoutExpired("tool", 1), "conversion_timeout")):
            self.run_tool.side_effect = problem
            doc = heocr.extract(RTF)
            self.assertEqual([u.reason for u in doc.unread], [reason])
            self.assertIn("not_read", doc.flags)
            self.assertFalse(doc.text)
        self.assertEqual(self.run_tool.call_count, 2)

    def test_empty_image(self):
        self.run_tool.return_value.stdout = "\ufffc".encode()
        doc = heocr.extract(RTF)
        self.assertFalse(doc.text)
        self.assertIn("not_read", doc.flags)
        self.assertEqual(doc.unread[0].reason, "image_not_read")

    def test_word_paragraphs_keep_tabs_and_skip_blank_lines(self):
        self.run_tool.return_value.stdout = "אחד\tשתיים\r\n \t\nשלוש\rארבע\n".encode()
        doc = heocr.extract(RTF)
        expected = ["אחד\tשתיים", "שלוש", "ארבע"]
        self.assertEqual([block.text for block in doc.blocks], expected)
        self.assertEqual(len(doc.unread), 1)
        with ZipFile(io.BytesIO(doc.to_docx())) as word:
            root = ElementTree.fromstring(word.read("word/document.xml"))
        ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        paragraphs = ["".join("\t" if part.tag == ns + "tab" else part.text or ""
                              for part in para.iter() if part.tag in (ns + "t", ns + "tab"))
                      for para in root.iter(ns + "p")]
        self.assertEqual(paragraphs, expected)
