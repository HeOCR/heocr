"""Independent CLI image files, with no external OCR program or network."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from heocr import cli
from heocr._image_batch import current, parallel, photo_session


class ImageWorkers(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.files = []
        for index, name in enumerate(("z", "a", "b")):
            image = Image.new("L", (250 + index * 20, 180), 255)
            ImageDraw.Draw(image).text((10, 40), f"Example {index}", fill=0)
            path = self.root / (name + ".png")
            image.save(path)
            self.files.append(str(path))

    def run_cli(self, folder, options, files=None):
        err = io.StringIO()
        with redirect_stderr(err), patch.dict(os.environ, HEOCR_NO_UPDATE_CHECK="1"):
            status = cli.main([*(self.files if files is None else files), "-o", str(self.root / folder), *options])
        return status, err.getvalue()

    def test_serial_and_parallel_views(self):
        for fmt in ("text", "markdown", "json"):
            with self.subTest(fmt=fmt):
                args = ["--no-ocr", "-f", fmt]
                before = self.run_cli(fmt + "-serial", args)
                after = self.run_cli(fmt + "-parallel", args + ["--workers", "2"])
                self.assertEqual(before, after)
                self.assertEqual(after[0], 0)
                serial = list((self.root / (fmt + "-serial")).iterdir())
                self.assertEqual(len(serial), len(self.files))
                for file in serial:
                    self.assertEqual(file.read_bytes(), (self.root / (fmt + "-parallel") / file.name).read_bytes())

    def test_bad_middle_file(self):
        files = [self.files[0], str(self.root / "absent.png"), self.files[2]]
        code, err = self.run_cli("mixed", ["--no-ocr", "--workers", "2", "-f", "json"], files)
        self.assertEqual(code, 1)
        self.assertIn("absent.png", err)
        self.assertEqual({p.name for p in (self.root / "mixed").iterdir()}, {"z.json", "b.json"})

    def test_decoder_error_keeps_later_files(self):
        from heocr.api import _extract_image

        def read(source, **options):
            if source.name == "a.png":
                raise RuntimeError("decoder failed")
            return _extract_image(source, **options)

        with patch("heocr.api._extract_image", read):
            code, err = self.run_cli("failed", ["--no-ocr", "--workers", "2"])
        self.assertEqual(code, 1)
        self.assertIn("decoder failed", err)
        self.assertEqual({p.name for p in (self.root / "failed").iterdir()}, {"z.txt", "b.txt"})

    def test_time_limit_stays_per_document(self):
        from itertools import count

        # Expire between starting a document and checking its first frame,
        # even when the platform clock would return the same tick twice.
        with patch("heocr.contract._now", side_effect=count(step=2)):
            code, _ = self.run_cli("timed", ["--workers", "2", "-f", "json", "--time-limit", "1"])
        records = [json.loads(p.read_text()) for p in (self.root / "timed").glob("*.json")]
        self.assertEqual(len(records), 3)
        for record in records:
            self.assertIn("time_limit_reached", record["flags"])

    def test_bounded_wait_and_failure_order(self):
        done = threading.Event()
        started = []

        def read(name):
            started.append(name)
            if name == "first":
                self.assertTrue(done.wait(5))
            if name == "second":
                done.set()
                raise ValueError("unreadable")
            return name

        with parallel(read, [(k, None) for k in ("first", "second", "third")]) as take:
            self.assertTrue(done.wait(5))
            self.assertCountEqual(started, ["first", "second"])
            self.assertEqual(take("first"), "first")
            with self.assertRaisesRegex(ValueError, "unreadable"):
                take("second")
            self.assertEqual(take("third"), "third")
        self.assertIsNone(current.get())

    def test_interrupt_reaps_children_and_stops_queue(self):
        from heocr.ocr.tesseract import _default_runner

        started = threading.Event()
        children = []
        real = subprocess.Popen

        def launch(*args, **kwargs):
            children.append(real(*args, **kwargs))
            if len(children) == 2:
                started.set()
            return children[-1]

        def read(name):
            return _default_runner([sys.executable, "-c", "import time; time.sleep(12)"], 15)

        with patch("heocr._image_batch.subprocess.Popen", launch), self.assertRaises(KeyboardInterrupt):
            with parallel(read, [(k, None) for k in self.files]):
                self.assertTrue(started.wait(5))
                raise KeyboardInterrupt
        self.assertEqual(len(children), 2)
        self.assertTrue(all(child.poll() is not None for child in children))
        self.assertTrue(all(child.returncode != 0 for child in children))

    def test_photo_session_releases_buffers_and_reloads(self):
        from unittest.mock import Mock

        runtime = Mock()
        runtime.InferenceSession.return_value.run.return_value = [42]

        def read(_):
            session = photo_session(runtime.InferenceSession)
            self.assertEqual(session.run(None, {}), [42])
            self.assertIsNone(session.session)
            session.get_inputs()
            return session.run(None, {})

        with parallel(read, [("left", None), ("right", None)]) as take:
            self.assertEqual(take("left"), [42])
            self.assertEqual(take("right"), [42])
        self.assertEqual(runtime.InferenceSession.call_count, 4)
