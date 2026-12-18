"""Docling external OCR engine for local Hebrew recognition."""

from .engine import HeOcrModel, HeOcrOptions

__all__ = ["HeOcrModel", "HeOcrOptions", "ocr_engines"]


def ocr_engines():
    return {"ocr_engines": [HeOcrModel]}
