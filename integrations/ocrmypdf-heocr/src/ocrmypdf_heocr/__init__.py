"""Load with --plugin ocrmypdf_heocr. Installing the package alone changes no engine."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

from ocrmypdf import hookimpl
from ocrmypdf.builtin_plugins.tesseract_ocr import TesseractOcrEngine
from ocrmypdf.exceptions import BadArgsError, SubprocessOutputError
from ocrmypdf.pluginspec import OcrEngine

_log = logging.getLogger(__name__)
_worker_python = os.environ.get("OCRMYPDF_HEOCR_PYTHON")


def _worker(*args, timeout):
    # Paperless needs a separate venv for its barcode library. Standalone
    # installs can include the user's site-packages. Neither needs the cwd.
    command = [_worker_python, "-I"] if _worker_python else [sys.executable, "-P"]
    allowed = (
        "PATH",
        "HOME",
        "TMPDIR",
        "TEMP",
        "TMP",
        "SYSTEMROOT",
        "USERPROFILE",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "LD_LIBRARY_PATH",
        "TESSDATA_PREFIX",
        "OMP_THREAD_LIMIT",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "HEOCR_MODELS",
        "XDG_CACHE_HOME",
        "LOCALAPPDATA",
    )
    env = {key: os.environ[key] for key in allowed if key in os.environ}
    env.update(HEOCR_NO_UPDATE_CHECK="1", HF_HUB_OFFLINE="1")
    try:
        # Leave stderr connected to the caller for worker diagnostics.
        return subprocess.run(
            [*command, "-m", "ocrmypdf_heocr.worker", *args],
            env=env,
            check=True,
            timeout=timeout,
            stdout=subprocess.PIPE,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SubprocessOutputError("HeOCR worker failed") from exc


class HeOcrEngine(OcrEngine):
    @staticmethod
    @lru_cache(maxsize=1)
    def version():
        if not _worker_python:
            return version("heocr")
        try:
            return _worker("--version", timeout=30)
        except subprocess.TimeoutExpired as exc:
            raise SubprocessOutputError("HeOCR version check timed out") from exc

    @staticmethod
    def creator_tag(options):
        return f"HeOCR {HeOcrEngine.version()}"

    def __str__(self):
        return self.creator_tag(None)

    @staticmethod
    def languages(options):
        return {"heb"}

    # Use OCRmyPDF's existing preprocessing when requested. HeOCR receives
    # the resulting upright raster and must preserve that coordinate frame.
    get_orientation = staticmethod(TesseractOcrEngine.get_orientation)
    get_deskew = staticmethod(TesseractOcrEngine.get_deskew)

    @staticmethod
    def generate_hocr(input_file, output_hocr, output_text, options):
        # OCRmyPDF 17 maps the CLI and API option into this namespace.
        timeout = getattr(getattr(options, "tesseract", None), "timeout", 180.0)
        if timeout:
            try:
                _worker(
                    input_file, output_hocr, output_text, str(timeout), timeout=timeout
                )
                return
            except subprocess.TimeoutExpired:
                _log.warning("HeOCR exceeded %s seconds, skipping page", timeout)
        # Match OCRmyPDF's Tesseract hOCR timeout convention, including
        # clearing any partial files left by an interrupted worker.
        Path(output_hocr).write_bytes(b"")
        Path(output_text).write_text("[skipped page]", encoding="utf-8")

    @staticmethod
    def generate_pdf(input_file, output_pdf, output_text, options):
        raise BadArgsError(
            "HeOCR produces hOCR. Use --pdf-renderer auto or fpdf2 instead of sandwich."
        )


@hookimpl(tryfirst=True)
def get_ocr_engine(options):
    if (
        options is not None
        and getattr(options, "ocr_engine", "auto") == "auto"
        and set(options.languages) == {"heb"}
    ):
        return HeOcrEngine()
    return None
