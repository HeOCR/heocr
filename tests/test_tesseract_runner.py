"""Public runner contract: synthetic local files only; no OCR executable needed."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

from heocr.ocr import tesseract


HEADER = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(tesseract.set_runner, tesseract.set_runner(None))
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        (self.folder / "heb.traineddata").write_bytes(b"synthetic model")
        self.calls = []
        self.markup = []

    def run_fixture(self, cmd, timeout):
        self.calls.append((list(cmd), timeout))
        if cmd[-1] == "--version":
            return subprocess.CompletedProcess(cmd, 0, b"tesseract 5.3.0\n", b"")
        if cmd[-1] == "--list-langs":
            out = f'List of available languages in "{self.folder}" (1):\nheb\n'
            return subprocess.CompletedProcess(cmd, 0, out.encode(), b"")
        self.assertEqual(cmd[0], sys.executable)
        source, base = map(Path, cmd[1:3])
        self.assertEqual(cmd[3:7], ["--tessdata-dir", str(self.folder), "-l", "heb"])
        self.assertEqual(cmd[-1], "tsv")
        self.assertTrue(source.is_file())
        images = [source]
        if source.suffix == ".txt":
            raw = source.read_bytes()
            self.assertTrue(raw.endswith(b"\n"))
            self.assertNotIn(b"\r", raw)
            images = [Path(line) for line in raw.decode("utf-8").splitlines()]
        rows = HEADER
        for number, path in enumerate(images, 1):
            with Image.open(path) as im:
                width, height = im.size
            rows += f"1\t{number}\t0\t0\t0\t0\t0\t0\t{width}\t{height}\t-1\t\n"
            rows += f"5\t{number}\t1\t1\t1\t1\t1\t1\t5\t5\t95\tword{number}\n"
        base.with_suffix(".tsv").write_text(rows, encoding="utf-8")
        if "tessedit_create_hocr=1" in cmd:
            self.assertIn("hocr_char_boxes=1", cmd)
            base.with_suffix(".hocr").write_text("<html><body></body></html>", encoding="utf-8")
            self.markup.append(base.with_suffix(".hocr"))
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    @unittest.skipIf(os.name == "nt", "a path on Windows is kept as given")
    def test_files_are_named_by_a_path_without_links(self):
        real = self.folder / "real"
        real.mkdir()
        link = self.folder / "link"
        link.symlink_to(real, target_is_directory=True)
        tesseract.set_runner(self.run_fixture)
        image = Image.new("L", (12, 12), 255)
        with mock.patch.dict(os.environ), mock.patch.object(tempfile, "tempdir", str(link)):
            os.environ.pop("TESSDATA_PREFIX", None)
            engine = tesseract.Tesseract.find(sys.executable, timeout=13)
            self.calls.clear()
            engine.recognize(image, psm=7)
            engine.recognize_line_batch([image, image], 300)
            configs = self.folder / "configs"
            configs.mkdir()
            data = tesseract._temporary_tessdata(self.folder / "heb.traineddata", configs, "heb")
        self.assertEqual(len(self.calls), 2)
        for cmd, _ in self.calls:
            for path in cmd[1:3]:
                self.assertTrue(path.startswith(os.path.realpath(real) + os.sep), path)
        self.assertEqual(os.path.realpath(data), str(data))

    def test_discovery_single_image_and_ordered_batch_use_hook(self):
        tesseract.set_runner(self.run_fixture)
        with mock.patch.dict(os.environ):
            os.environ.pop("TESSDATA_PREFIX", None)
            engine = tesseract.Tesseract.find(sys.executable, timeout=13)
        image = Image.new("L", (12, 12), 255)
        self.assertEqual(engine.recognize(image, psm=7).lines[0].text, "word1")
        engine.read_marks = True
        batch = engine.recognize_line_batch([image, Image.new("L", (20, 15), 255)], 300)
        self.assertEqual([r.lines[0].text for r in batch], ["word1", "word2"])
        self.assertEqual(len(self.calls), 4)
        self.assertTrue(all(timeout == 13 for _, timeout in self.calls))
        self.assertTrue(self.calls[-1][0][1].endswith("images.txt"))
        self.assertEqual(len(self.markup), 1)
        self.assertFalse(self.markup[0].exists())  # temporary output is cleaned up after reading

    def test_wrapper_can_delegate_and_restore_stock_runner(self):
        cmd = ["tesseract", "--version"]
        result = subprocess.CompletedProcess(cmd, 0, b"version", b"")
        seen = []

        def wrapper(args, timeout):
            seen.append((args, timeout))
            return previous(args, timeout)

        with mock.patch.object(tesseract.subprocess, "run", return_value=result) as stock:
            previous = tesseract.set_runner(wrapper)
            engine = tesseract.Tesseract.find
            # Use discovery with the synthetic model folder; it must delegate to stock.
            result.stdout = b"tesseract 5.3.0\n"
            engine(sys.executable, tessdata=self.folder, timeout=8)
            self.assertEqual(seen, [([sys.executable, "--version"], 8)])
            self.assertEqual(stock.call_args.kwargs["timeout"], 8)
            self.assertTrue(stock.call_args.kwargs["capture_output"])
            self.assertFalse(stock.call_args.kwargs["check"])
            for key, value in tesseract.THREAD_ENV.items():
                self.assertEqual(stock.call_args.kwargs["env"][key], value)
            self.assertIs(tesseract.set_runner(None), wrapper)
            engine(sys.executable, tessdata=self.folder, timeout=9)
            self.assertEqual(len(seen), 1)
            self.assertEqual(stock.call_count, 2)

    def test_hook_errors_keep_existing_discovery_diagnostics(self):
        for exc, message in (
            (FileNotFoundError(), "tesseract not found"),
            (subprocess.TimeoutExpired("tesseract", 1), "tesseract timed out"),
            (PermissionError(13, "denied"), "could not start tesseract"),
        ):
            with self.subTest(message=message):
                hook = mock.Mock(side_effect=exc)
                tesseract.set_runner(hook)
                with self.assertRaisesRegex(tesseract.OcrUnavailable, message):
                    tesseract.Tesseract.find(sys.executable, tessdata=self.folder)
                hook.assert_called_once()

    def test_invalid_hook_does_not_replace_current_runner(self):
        tesseract.set_runner(self.run_fixture)
        with self.assertRaises(TypeError):
            tesseract.set_runner(42)
        engine = tesseract.Tesseract.find(sys.executable, tessdata=self.folder)
        self.assertEqual(engine.lang, "heb")
        self.assertEqual(len(self.calls), 1)
