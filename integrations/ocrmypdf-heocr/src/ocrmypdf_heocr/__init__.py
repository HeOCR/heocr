"""Load with --plugin ocrmypdf_heocr. Installing the package alone changes no engine."""

from __future__ import annotations

import logging
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from threading import Lock

from ocrmypdf import hookimpl
from ocrmypdf.builtin_plugins.tesseract_ocr import TesseractOcrEngine
from ocrmypdf.exceptions import BadArgsError, SubprocessOutputError
from ocrmypdf.pluginspec import OcrEngine
from PIL import Image

from .layout import render

_log = logging.getLogger(__name__)
_lock = Lock()
_worker_python = os.environ.get("OCRMYPDF_HEOCR_PYTHON")
if not _worker_python:
    import heocr


def _worker(*args):
    # Paperless and HeOCR need different native barcode libraries. Pass only
    # paths and runtime settings, never the web app's secrets or this switch.
    allowed = ("PATH", "HOME", "TMPDIR", "LANG", "TESSDATA_PREFIX", "OMP_THREAD_LIMIT")
    try:
        return subprocess.run(
            [_worker_python, "-I", "-m", "ocrmypdf_heocr.worker", *args],
            env={key: os.environ[key] for key in allowed if key in os.environ},
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SubprocessOutputError("HeOCR worker failed") from exc


def _read(path):
    # OCRmyPDF normally runs in page processes. Protect restoration for its
    # threaded mode too, including when a caller already set either variable.
    offline = {"HEOCR_NO_UPDATE_CHECK": "1", "HF_HUB_OFFLINE": "1"}
    with _lock:
        old = {k: os.environ.get(k) for k in offline}
        try:
            os.environ.update(offline)
            return heocr.extract(
                path,
                ocr_lang="heb",
                vlm=None,
                ocr_try_turns=False,
                ocr_straighten_photos=False,
                ocr_photo_pieces=False,
            )
        finally:
            for key, value in old.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


class HeOcrEngine(OcrEngine):
    @staticmethod
    @lru_cache(maxsize=1)
    def version():
        return _worker("--version") if _worker_python else heocr.__version__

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
        if _worker_python:
            _worker(input_file, output_hocr, output_text)
            return
        with Image.open(input_file) as image:
            size = image.size
            dpi = image.info.get("dpi", (300, 300))
        doc = _read(Path(input_file))
        if len(doc.pages) != 1:
            raise SubprocessOutputError("HeOCR expected exactly one raster page")
        for item in doc.unread:
            if item.reason in {
                "ocr_failed",
                "ocr_call_failed",
                "ocr_route_unavailable",
                "time_limit",
            }:
                raise SubprocessOutputError(
                    f"HeOCR could not read the page ({item.reason})"
                )
            _log.warning("HeOCR reported an unread region (%s)", item.reason)
        xml, text = render(doc, size, dpi)
        Path(output_hocr).write_bytes(xml)
        Path(output_text).write_text(text, encoding="utf-8")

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
