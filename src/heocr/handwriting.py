"""Optional Kraken 7.2 OCR for explicitly identified handwritten scan pages."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from importlib.metadata import version
from importlib.resources import as_file, files
from pathlib import Path
from statistics import mean
from typing import Literal

from heocr.contract import Block, Document, Line, Page, Unread, time_up
from heocr.ocr.regions import MAX_RENDER_PIXELS, has_ink, short_for_ink
from heocr.ocr.tesseract import OcrLine, OcrResult

KRAKEN_VERSION = "7.2"
BUNDLED_SEGMENTER_SHA256 = (
    "a3ccc7309fe8df62d1cbd372706edc73db6a2a32806e3758522ed8528a734073"
)
RTL = "horizontal-rl"
HANDWRITING_TAGS = frozenset(("handwriting", "handwritten"))
SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class HandwritingConfig:
    """Local pinned recognizer, optional segmenter, and automatic page gate."""

    model: str | Path
    sha256: str
    mode: Literal["auto", "force"] = "auto"
    segmenter: str | Path | None = None
    segmenter_sha256: str | None = None
    detector: Literal["tags", "geometry"] = "tags"

    def __post_init__(self):
        if self.mode not in ("auto", "force"):
            raise ValueError("handwriting mode must be auto or force")
        if self.detector not in ("tags", "geometry"):
            raise ValueError("handwriting detector must be tags or geometry")
        if self.detector == "geometry" and self.mode != "auto":
            raise ValueError(
                "the geometry detector requires automatic handwriting mode"
            )
        for name in ("sha256", "segmenter_sha256"):  # the record's "sha256:" prefix is accepted on a pin
            value = getattr(self, name)
            if isinstance(value, str):
                object.__setattr__(self, name, value.removeprefix("sha256:"))
        if (
            not SHA256.fullmatch(self.sha256)
            or Path(self.model).suffix != ".safetensors"
        ):
            raise ValueError(
                "handwriting requires a local .safetensors model and a lowercase SHA-256"
            )
        if (self.segmenter is None) != (self.segmenter_sha256 is None):
            raise ValueError(
                "handwriting segmenter and its SHA-256 must be provided together"
            )
        if self.segmenter is not None and (
            Path(self.segmenter).suffix != ".safetensors"
            or not SHA256.fullmatch(self.segmenter_sha256)
        ):
            raise ValueError(
                "handwriting requires a local .safetensors segmenter and a lowercase SHA-256"
            )
        if self.mode == "auto" and self.detector == "tags" and self.segmenter is None:
            raise ValueError(
                "automatic handwriting requires a handwriting-tagging segmenter"
            )

    def provenance(self):
        pins = {
            "mode": self.mode,
            "recognizer": f"sha256:{self.sha256}",
            "segmenter": f"sha256:{self.segmenter_sha256 or BUNDLED_SEGMENTER_SHA256}",
        }
        if self.detector == "geometry":
            pins["detector"] = "geometry-v1"
        return pins


def _check_pin(path, expected):
    with Path(path).open("rb") as data:
        if hashlib.file_digest(data, "sha256").hexdigest() != expected:
            raise ValueError("Kraken checkpoint checksum mismatch")


@dataclass
class _Kraken:
    segmenter: object
    recognizer: object
    segment_config: object
    recognition_config: object

    def segment(self, image):
        return self.segmenter.predict(image, self.segment_config)

    def recognize(self, image, segmentation):
        return self.recognizer.predict(image, segmentation, self.recognition_config)


def _load(config):
    if version("kraken") != KRAKEN_VERSION:
        raise ValueError("unsupported Kraken version")
    _check_pin(config.model, config.sha256)
    from kraken.configs import RecognitionInferenceConfig, SegmentationInferenceConfig
    from kraken.tasks import RecognitionTaskModel, SegmentationTaskModel

    if config.segmenter is None:
        with as_file(files("kraken").joinpath("blla.mlmodel")) as bundled:
            _check_pin(bundled, BUNDLED_SEGMENTER_SHA256)
            segmenter = SegmentationTaskModel.load_model(bundled)
    else:
        _check_pin(config.segmenter, config.segmenter_sha256)
        segmenter = SegmentationTaskModel.load_model(config.segmenter)
    return _Kraken(
        segmenter,
        RecognitionTaskModel.load_model(config.model),
        SegmentationInferenceConfig(
            accelerator="cpu", text_direction=RTL, raise_on_error=True
        ),
        RecognitionInferenceConfig(
            accelerator="cpu",
            num_line_workers=0,
            raise_on_error=True,
            bidi_reordering="R",
            text_direction=RTL,
        ),
    )


def _tagged(line):
    types = {tag.get("type") for tag in (line.tags or {}).get("type", ())}
    return bool(types) and types <= HANDWRITING_TAGS


def _detect_geometry(image):
    from heocr.handwriting_geometry import is_handwritten

    return is_handwritten(image)


def _box(record, size):
    if getattr(record, "bbox", None) is not None:
        x0, y0, x1, y1 = record.bbox
    else:
        xs, ys = zip(*record.boundary)
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        raise ValueError("invalid Kraken line geometry")
    w, h = size
    bbox = [max(0, x0), max(0, y0), min(w, x1), min(h, y1)]
    if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        raise ValueError("empty Kraken line geometry")
    return bbox


@dataclass
class HandwritingReader:
    """Keep an initialized backend, or its load failure, for one document."""

    config: HandwritingConfig
    engine: _Kraken | None = None
    load_failed: bool = False
    lines_unread: int = 0  # segmented lines of the last successful forced read that gave no text

    def read(self, doc, image):
        self.lines_unread = 0
        wide = image.width > image.height
        if wide and image.width**2 > MAX_RENDER_PIXELS:
            return "handwriting_input_too_wide", []
        if time_up(doc):
            return "handwriting_time_limit", []
        if self.config.detector == "geometry":
            try:
                detected = _detect_geometry(image)
            except Exception:
                return "handwriting_detector_unavailable", []
            if not detected:
                return "handwriting_not_detected", []
            if time_up(doc):
                return "handwriting_time_limit", []
        if self.engine is None and not self.load_failed:
            try:
                self.engine = _load(self.config)
            except Exception:
                # Backend import, version and weight errors must preserve the ordinary OCR fallback.
                self.load_failed = True
        if self.engine is None:
            return "handwriting_backend_unavailable", []
        if time_up(doc):
            return "handwriting_time_limit", []
        try:
            # The bundled segmenter scales to a fixed height. Padding wide inputs
            # limits that resize's width without moving any original pixels.
            view = image
            if wide:
                from PIL import ImageOps

                view = ImageOps.expand(
                    image, (0, 0, 0, image.width - image.height), fill="white"
                )
            segmentation = self.engine.segment(view)
            lines = segmentation.lines
            if not lines:
                return "handwriting_no_lines", []
            if (
                self.config.mode == "auto"
                and self.config.detector == "tags"
                and not all(_tagged(line) for line in lines)
            ):
                return "handwriting_not_detected", []
            if time_up(doc):
                return "handwriting_time_limit", []
            expected = [line.id for line in lines]
            if len(set(expected)) != len(expected):
                return "handwriting_incomplete", []
            # Forced pages are handwritten by declaration: a whole page has dozens of segmented lines, and a few of
            # them (a rule, a stain, a margin mark) read as nothing. Those lines are counted, not allowed to void the
            # page. Automatic mode keeps the strict rule, so a doubtful page keeps its ordinary OCR.
            force = self.config.mode == "force"
            reads = {}
            for record in self.engine.recognize(view, segmentation):
                text = record.prediction
                if force and isinstance(text, str):
                    text = " ".join(text.split())
                    if not text and record.id not in reads:
                        continue
                if (
                    record.id in reads
                    or not text.strip()
                    or "\n" in text
                    or "\r" in text
                ):
                    return "handwriting_incomplete", []
                conf = [
                    float(value) * 100
                    for value in record.confidences
                    if math.isfinite(value) and 0 <= value <= 1
                ]
                reads[record.id] = OcrLine(text, _box(record, image.size), conf)
            if not set(reads) <= set(expected) or not reads or (not force and set(reads) != set(expected)):
                return "handwriting_incomplete", []
            self.lines_unread = len(expected) - len(reads)
            return "handwriting_kraken", [reads[key] for key in expected if key in reads]
        except Exception:
            # Do not include backend messages, which can contain paths or document text.
            return "handwriting_backend_failed", []


FORCED_UNREAD = "handwriting_forced_unread"


def _forced_unread(doc: Document, page: Page, status: str) -> bool:
    """A forced page the handwriting route could not read: reported unread, never read by print OCR instead."""
    page.route = "none"
    page.flags.append(FORCED_UNREAD)
    page.coverage.update(chars_read=0, status="unread")
    doc.pages.append(page)
    if FORCED_UNREAD not in doc.flags:
        doc.flags.append(FORCED_UNREAD)
    doc.unread.append(
        Unread(
            scope="page",
            reason=FORCED_UNREAD,
            page=page.index,
            detail=f"{status}: handwriting mode is force, so the page is not read with print OCR instead",
        )
    )
    return True


def read_page(doc: Document, image, page: Page, scale: float) -> bool:
    """Populate an OCR page on success. Otherwise annotate the ordinary fallback (automatic mode), or report the
    page unread with the reason (force mode: a forced route never falls back to print OCR in silence)."""
    force = doc._handwriting.config.mode == "force"
    gray = image.convert("L")
    if not has_ink(gray):
        page.flags.append("handwriting_no_ink")
        return _forced_unread(doc, page, "handwriting_no_ink") if force else False
    status, readings = doc._handwriting.read(doc, image)
    page.flags.append(status)
    if not readings:
        if force and not time_up(doc):
            return _forced_unread(doc, page, status)
        if time_up(doc):
            page.route = "none"
            page.coverage.update(chars_read=0, status="unread")
            doc.pages.append(page)
            doc.flags.append("time_limit_reached")
            doc.unread.append(
                Unread(scope="page", reason="time_limit", page=page.index)
            )
            return True
        return False
    short, outside = short_for_ink(gray, OcrResult(readings))
    doc.components["kraken"] = f"kraken {KRAKEN_VERSION}"
    pins = doc._handwriting.config.provenance()
    doc.components["kraken:recognizer"] = pins["recognizer"]
    doc.components["kraken:segmenter"] = pins["segmenter"]
    dpi = round(scale * 72, 1)
    for read in readings:
        x0, y0, x1, y1 = (v / scale for v in read.bbox)
        bbox = [x0, y0, min(x1, page.width), min(y1, page.height)]
        ocr = {
            "status": "unverified",
            "engine": "kraken",
            "lang": "heb",
            "dpi": dpi,
            "words": len(read.text.split()),
        }
        if read.confidences:
            ocr["mean_confidence"] = round(mean(read.confidences), 2)
        doc.blocks.append(
            Block(
                kind="text",
                source="ocr",
                tool=f"kraken {KRAKEN_VERSION}",
                page=page.index,
                text=read.text,
                bbox=bbox,
                direction="rtl",
                lines=[Line(read.text, bbox)],
                ocr=ocr,
                flags=["ocr_unverified", "handwriting_kraken"],
            )
        )
    if short:
        page.flags.append("ocr_short_for_ink")
        doc.unread.append(
            Unread(
                scope="page",
                reason="ocr_short_for_ink",
                page=page.index,
                detail=f"{outside:.0%} of the ink lies outside every OCR line",
            )
        )
    page.signals.update(render_dpi=dpi, ocr_engine="kraken")
    if doc._handwriting.lines_unread:
        page.flags.append("handwriting_lines_unread")
        page.signals["handwriting_lines_unread"] = doc._handwriting.lines_unread
    page.coverage.update(
        chars_read=0,
        chars_ocr=sum(len(line.text) for line in readings),
        ink_outside_ocr_share=outside,
        status="partial" if short else "ocr",
    )
    doc.pages.append(page)
    return True
