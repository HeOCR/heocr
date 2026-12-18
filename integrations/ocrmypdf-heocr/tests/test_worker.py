"""Offline checks for the standalone and Paperless subprocess boundary."""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from ocrmypdf.exceptions import SubprocessOutputError

from ocrmypdf_heocr import HeOcrEngine


def options(seconds):
    return SimpleNamespace(tesseract=SimpleNamespace(timeout=seconds))


class WorkerTests(unittest.TestCase):
    @patch("ocrmypdf_heocr._worker_python", "/opt/heocr/bin/python")
    @patch("ocrmypdf_heocr.subprocess.run")
    def test_isolated_worker_gets_cache_and_locale_but_no_secrets(self, run):
        paths = (Path("שלום 1.png"), Path("one.hocr"), Path("one.txt"))
        allowed = {
            "OMP_THREAD_LIMIT": "1",
            "HEOCR_MODELS": "/models",
            "XDG_CACHE_HOME": "/cache",
            "LC_CTYPE": "C.UTF-8",
            "LC_ALL": "C",
        }
        with patch.dict(
            os.environ,
            {
                **allowed,
                "PAPERLESS_SECRET_KEY": "example",
                "HEOCR_PRIVATE_KEY": "example",
                "HF_TOKEN": "example",
                "OCRMYPDF_HEOCR_PYTHON": "/opt/heocr/bin/python",
                "HF_HUB_OFFLINE": "0",
            },
            clear=True,
        ):
            HeOcrEngine.generate_hocr(*paths, options(4.5))
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "0")
        run.assert_called_once_with(
            [
                "/opt/heocr/bin/python",
                "-I",
                "-m",
                "ocrmypdf_heocr.worker",
                *paths,
                "4.5",
            ],
            env={**allowed, "HEOCR_NO_UPDATE_CHECK": "1", "HF_HUB_OFFLINE": "1"},
            check=True,
            timeout=4.5,
            stdout=subprocess.PIPE,
            text=True,
        )

    @patch("ocrmypdf_heocr._worker_python", None)
    def test_standalone_does_not_mutate_parent_during_recognition(self):
        def check(args, **kwargs):
            self.assertEqual(args[0], sys.executable)
            self.assertEqual(kwargs["timeout"], 180)
            for name in ("HF_HUB_OFFLINE", "HEOCR_NO_UPDATE_CHECK"):
                self.assertNotIn(name, os.environ)
                self.assertEqual(kwargs["env"][name], "1")
            return SimpleNamespace(stdout="")

        with (
            patch.dict(os.environ, {}, clear=True),
            patch("ocrmypdf_heocr.subprocess.run", side_effect=check) as run,
        ):
            HeOcrEngine.generate_hocr("in.png", "page.hocr", "page.txt", None)
            run.assert_called_once()

    def test_skip_and_expiry_match_ocrmypdf_and_clear_partial_results(self):
        for seconds in (0, 0.01):
            with (
                self.subTest(seconds=seconds),
                TemporaryDirectory() as folder,
                patch(
                    "ocrmypdf_heocr.subprocess.run",
                    side_effect=subprocess.TimeoutExpired("worker", seconds),
                ) as run,
            ):
                hocr = Path(folder) / "page.hocr"
                text = Path(folder) / "page.txt"
                for f in (hocr, text):
                    f.write_bytes(b"partial")
                if seconds:
                    with self.assertLogs("ocrmypdf_heocr", "WARNING"):
                        HeOcrEngine.generate_hocr(
                            "in.png", hocr, text, options(seconds)
                        )
                    self.assertEqual(run.call_args.kwargs["timeout"], seconds)
                else:
                    HeOcrEngine.generate_hocr("in.png", hocr, text, options(seconds))
                    run.assert_not_called()
                self.assertEqual(hocr.read_bytes(), b"")
                self.assertEqual(text.read_bytes(), b"[skipped page]")

    def test_worker_failure_stops_conversion(self):
        for error in (FileNotFoundError(), subprocess.CalledProcessError(1, "worker")):
            with (
                patch("ocrmypdf_heocr.subprocess.run", side_effect=error),
                self.assertRaises(SubprocessOutputError),
            ):
                HeOcrEngine.generate_hocr("in.png", "page.hocr", "page.txt", None)
