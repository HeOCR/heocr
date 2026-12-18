"""Offline checks for the optional Paperless subprocess boundary."""

import os
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from ocrmypdf.exceptions import SubprocessOutputError

from ocrmypdf_heocr import HeOcrEngine


@patch("ocrmypdf_heocr._worker_python", "/opt/heocr/bin/python")
class WorkerTests(unittest.TestCase):
    @patch("ocrmypdf_heocr.subprocess.run")
    def test_only_paths_and_runtime_settings_cross_boundary(self, run):
        paths = (Path("שלום 1.png"), Path("one.hocr"), Path("one.txt"))
        with patch.dict(
            os.environ,
            {
                "PAPERLESS_SECRET_KEY": "example",
                "OCRMYPDF_HEOCR_PYTHON": "/opt/heocr/bin/python",
                "OMP_THREAD_LIMIT": "1",
            },
            clear=True,
        ):
            HeOcrEngine.generate_hocr(*paths, None)
        run.assert_called_once_with(
            ["/opt/heocr/bin/python", "-I", "-m", "ocrmypdf_heocr.worker", *paths],
            env={"OMP_THREAD_LIMIT": "1"},
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )

    def test_worker_failure_stops_conversion(self):
        for error in (FileNotFoundError(), subprocess.CalledProcessError(1, "worker")):
            with (
                patch("ocrmypdf_heocr.subprocess.run", side_effect=error),
                self.assertRaises(SubprocessOutputError),
            ):
                HeOcrEngine.generate_hocr("in.png", "page.hocr", "page.txt", None)
