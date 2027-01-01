"""An interrupted export must leave the previous result usable."""

import errno
import io
import os
import stat
import tempfile
import unittest
from contextlib import contextmanager, redirect_stderr
from pathlib import Path
from unittest.mock import patch

from heocr import Document, cli, write_docx, write_xlsx
from heocr._output import write_output
from heocr.contract import Block


class SaveTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.target = self.root / "book"
        self.doc = Document("a" * 64, 5, "pdf", "header", blocks=[Block("text", "שלום עולם", tool="fixture")])

    def test_complete_exports(self):
        for suffix, content in (("txt", self.doc.text), ("md", self.doc.markdown),
                                ("json", self.doc.to_json() + "\n"), ("docx", self.doc.to_docx())):
            with self.subTest(suffix=suffix), patch.object(cli, "extract", return_value=self.doc):
                path = self.target.with_suffix("." + suffix)
                expected = content if isinstance(content, bytes) else content.replace("\n", os.linesep).encode()
                self.assertEqual(cli.main(["input.pdf", "-o", str(path)]), 0)
                self.assertEqual(path.read_bytes(), expected)
                path.write_bytes(b"earlier")
                self.assertEqual(cli.main(["input.pdf", "-o", str(path)]), 0)
                self.assertEqual(path.read_bytes(), expected)
        self.assertEqual(len(list(self.root.iterdir())), 4)

    def test_full_disk_at_flush_keeps_old_file_and_reports_failure(self):
        for suffix in ("json", "docx"):
            with self.subTest(suffix=suffix), patch.object(cli, "extract", return_value=self.doc):
                target = self.target.with_suffix("." + suffix)
                target.write_bytes(b"earlier")
                errors = io.StringIO()
                with redirect_stderr(errors), patch("os.fsync", side_effect=OSError(errno.ENOSPC, "disk full")):
                    self.assertEqual(cli.main(["input.pdf", "-o", str(target)]), 1)
                self.assertIn("disk full", errors.getvalue())
                self.assertEqual(target.read_bytes(), b"earlier")
                target.unlink()
                self.assertEqual(list(self.root.iterdir()), [])

    def test_disk_full_after_partial_write(self):
        self.target.write_bytes(b"earlier")
        raw_open = io.open

        @contextmanager
        def full_disk(*args, **kwargs):
            with raw_open(*args, **kwargs) as stream:
                write = stream.write

                def short_write(content):
                    write(content[:3])
                    stream.flush()
                    raise OSError(errno.ENOSPC, "disk full")

                with patch.object(stream, "write", short_write):
                    yield stream

        for content in ("replacement", b"replacement"):
            with patch("io.open", full_disk), self.assertRaises(OSError) as caught:
                write_output(self.target, content)
            self.assertEqual(caught.exception.errno, errno.ENOSPC)
            self.assertEqual(caught.exception.filename, str(self.target))
            self.assertEqual(self.target.read_bytes(), b"earlier")
            self.assertEqual(list(self.root.iterdir()), [self.target])

    def test_interrupt_before_publication_leaves_no_partial_file(self):
        with patch("os.fsync", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            write_output(self.target, "שלום")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_failed_rename_leaves_the_previous_workbook_or_document_alone(self):
        self.target.write_bytes(b"earlier")
        for writer in (write_docx, write_xlsx):
            with self.subTest(writer=writer), patch.object(Path, "replace", side_effect=PermissionError), self.assertRaises(PermissionError):
                writer(self.doc, self.target)
            self.assertEqual(self.target.read_bytes(), b"earlier")
            self.assertEqual(list(self.root.iterdir()), [self.target])

    @unittest.skipUnless(os.name == "posix", "Unix modes and symlinks")
    def test_private_file_through_a_relative_symlink(self):
        self.target.write_bytes(b"earlier")
        self.target.chmod(0o600)
        link = self.root / "link"
        link.symlink_to(self.target.name)
        write_output(link, b"replacement\r\n")
        self.assertTrue(link.is_symlink())
        self.assertEqual(self.target.read_bytes(), b"replacement\r\n")
        self.assertEqual(stat.S_IMODE(self.target.stat().st_mode), 0o600)

    def test_unwritable_target_is_not_replaced(self):
        self.target.write_bytes(b"earlier")
        with patch("os.access", return_value=False), self.assertRaises(PermissionError):
            write_output(self.target, "replacement")
        self.assertEqual(self.target.read_bytes(), b"earlier")

    @unittest.skipUnless(os.name == "posix", "Unix device files")
    def test_device_is_not_replaced(self):
        with patch.object(Path, "write_bytes") as write:
            write_output(Path(os.devnull), b"test")
        write.assert_called_once_with(b"test")
