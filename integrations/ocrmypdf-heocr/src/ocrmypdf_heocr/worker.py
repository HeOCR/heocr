"""Recognize one page with offline settings in place before HeOCR imports."""

import logging
import sys
from importlib.metadata import version
from pathlib import Path

import heocr
from ocrmypdf.exceptions import SubprocessOutputError
from PIL import Image

from .layout import render

_log = logging.getLogger(__name__)


def recognize(input_file, output_hocr, output_text, timeout):
    with Image.open(input_file) as image:
        size = image.size
        dpi = image.info.get("dpi")
    doc = heocr.extract(
        Path(input_file),
        time_limit=timeout,
        ocr_lang="heb",
        vlm=None,
        ocr_try_turns=False,
        ocr_straighten_photos=False,
        ocr_photo_pieces=False,
    )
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
    try:
        xml, text = render(doc, size, dpi)
    except ValueError as exc:
        raise SubprocessOutputError(f"Invalid HeOCR page geometry: {exc}") from exc
    Path(output_hocr).write_bytes(xml)
    Path(output_text).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:] == ["--version"]:
        print(version("heocr"))
    else:
        source, hocr, sidecar, timeout = sys.argv[1:]
        recognize(source, hocr, sidecar, float(timeout))
