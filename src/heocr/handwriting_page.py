"""Whole handwritten pages, line by line: a line segmenter, crops cut as the handwriting reader's training crops were
cut, and HeOCR's handwriting line reader (heocr-reader-handwriting v1.2) on each line. Opt-in only.

Whole handwritten pages read through the ordinary page OCR lose most of their lines: Tesseract finds little of the ink
of a handwritten page. This path finds the lines first and reads each with the handwriting line reader:

1. **Segmentation** (``Segmenter``): page image -> text lines, each a baseline and a boundary polygon in page pixels,
   in reading order (right to left, top to bottom for Hebrew). Available backends:

   - ``"kraken-blla"``: Kraken's bundled ``blla`` baseline segmenter through Kraken's API (the optional
     ``[handwriting]`` extra, Kraken 7.2, the same checksum-pinned weights as the experimental Kraken route). Its lines
     come in Kraken's own reading order for ``horizontal-rl`` text. A probe option only: its weights were trained on
     data that include a non-commercial set, so it is never a default and automatic mode never uses it; it runs only
     when the user selects it in force mode.
   - ``"kraken-own"``: the same Kraken code path (loader and inference settings) with a
     segmentation model of our own, a local Kraken ``.safetensors`` file (as ``ketos`` 7.2 writes it) pinned by
     SHA-256 and checked before it is loaded. The adapter repairs clipped masks and reads margin notes after the body.
   - ``"ruled"``: response bands on ruled worksheets. Follow the writing guides across the page, then flatten
     the bands before reading. The printed prompts are outside the target.
   - ``"heocr"``: a segmenter from a local ONNX file pinned by SHA-256 (``HeocrSegmenter``). Its input and output
     contract is provisional.

2. **Line crops** (``crop_line``): the greyscale page cut to the integer bounding box of the line's polygon (the far
   edges one pixel past the last polygon pixel), white outside the polygon, at the page's own resolution. This is how
   the handwriting reader's training lines were cut.

3. **Reading**: each crop is read with ``heocr.ocr.handwriting_reader.HandwritingLineReader``, the bundled model by
   default, or a local ONNX line reader with the same inputs and outputs (for example a smaller model for phones),
   pinned by SHA-256. The lines are joined in reading order.

It behaves as the forced Kraken route does (``heocr.handwriting``). A line that reads as nothing is left out and
counted (page flag ``handwriting_lines_unread``); it never voids the page. ``mode="force"`` (the default) reads every
image-only page this way, and a page where no line reads is reported unread (``handwriting_forced_unread``), never
read by print OCR instead. ``mode="auto"`` routes page by page (``gate``, ``print_weak``, ``reconsider``): every
page is read as it is without this option, and a page is read again line by line only when the geometry gate
(``heocr.handwriting_geometry``) finds it handwritten and its print reading is weak; that reading replaces the print
reading when at least one line reads. Confident mode checks the readings instead of the geometry gate.
Guarded mode also protects codes and strong print. All automatic modes use only our own segmenters (``AUTO_SEGMENTERS``).

Use it with ``extract(..., handwriting=HandwritingPageConfig("kraken-blla"))`` or ``heocr --hw-page-path kraken-blla``.
Ordinary Hebrew OCR compares ruled responses by default. Other page segmenters are explicit.
"""

from __future__ import annotations

import copy
import hashlib
import math
import re
import statistics
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Callable, Literal, Protocol, Sequence

from heocr import progress
from heocr.contract import Block, Document, Line, Page, Unread, time_up

SEGMENTERS = ("kraken-blla", "kraken-own", "heocr", "ruled")
# Segmenters automatic mode may use. kraken-blla is a probe option only: its weights were trained on data that
# include a non-commercial set, so nothing selects it but an explicit force-mode request.
AUTO_SEGMENTERS = ("kraken-own", "heocr", "ruled")
SHA256 = re.compile(r"[0-9a-f]{64}")
SEGMENTER_FILE = "heocr_seg_handwriting.safetensors"  # the default route's segmenter, fetched on first need
SEGMENTER_ONNX_FILE = "heocr_seg_handwriting.onnx"  # the same without Kraken and PyTorch


@dataclass(frozen=True)
class PhoneRuntime:
    """What the phone apps register: they have NumPy and Pillow but no Python ONNX Runtime, so they serve the segmenter
    network (``session``: ``run(None, {"image": array})`` like an ``onnxruntime.InferenceSession``, from the reduced
    native runtime) and the line reader (``reader``: ``read(crop) -> (text, confidence)``) themselves.
    ``segmenter_model`` and ``reader_model`` are the bundled graphs with their SHA-256 pins."""

    segmenter_model: Path
    segmenter_sha256: str
    session: "Callable[[Path], object]"
    reader_model: Path
    reader_sha256: str
    reader: "Callable[[], object]"
    segmenter_height: int = 1800  # the network's input height: lower costs less memory and time (see handwriting_seg_onnx)


_phone: PhoneRuntime | None = None


def register_phone_runtime(runtime: "PhoneRuntime | None") -> None:
    """Make the default manuscript route available without ONNX Runtime for Python (``None`` takes it away)."""
    global _phone
    _phone = runtime
TOOL = "heocr-reader-handwriting v1.2"
ENGINE = "heocr-reader-handwriting"
LOCAL_TOOL = "local handwriting line reader"

Point = tuple[float, float]


@dataclass(frozen=True)
class TextLine:
    """One text line of a page: its baseline and its boundary polygon, in page pixels."""

    baseline: tuple[Point, ...]
    boundary: tuple[Point, ...]

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        xs, ys = zip(*(self.boundary or self.baseline))
        return min(xs), min(ys), max(xs), max(ys)


class Segmenter(Protocol):
    """Page image -> text lines in reading order. ``name`` and ``sha256`` are recorded in the output."""

    name: str
    sha256: str | None

    def segment(self, image) -> list[TextLine]: ...


def reading_order(lines: Sequence[TextLine]) -> list[TextLine]:
    """Read top to bottom and RTL within rows, followed by distinct margin notes."""
    return _manuscript_order(lines, preserve_columns=False)


def _row_order(lines: Sequence[TextLine]) -> list[TextLine]:
    rows = []
    entries = [(line.bbox, line) for line in lines]
    for box, line in sorted(entries, key=lambda item: item[0][1] + item[0][3]):
        # A tall fragment must not connect two consecutive lines into one
        # RTL row. Require every pair in a row to be side by side.
        if not rows or not all(_side_by_side(box, other) for other, _ in rows[-1]):
            rows.append([])
        rows[-1].append((box, line))
    return [line for row in rows for _, line in sorted(row, key=lambda item: -item[0][2])]


def _side_by_side(a, b) -> bool:
    across = min(a[2], b[2]) - max(a[0], b[0])
    down = min(a[3], b[3]) - max(a[1], b[1])
    return (across <= .1 * min(a[2] - a[0], b[2] - b[0])
            and down > .5 * min(a[3] - a[1], b[3] - b[1]))


def _manuscript_order(lines: Sequence[TextLine], *, preserve_columns: bool) -> list[TextLine]:
    """Only infer margins when a dominant column can be established.

    A short line ending a paragraph can be as narrow as a note. Require
    a note to lie outside the usual body edges and beside the writing,
    so headings, indents and signatures remain in the main sequence.
    """
    from statistics import median

    if not lines or any(not (line.boundary or line.baseline) for line in lines):
        return list(lines)
    boxes = [line.bbox for line in lines]
    span = max(b[2] for b in boxes) - min(b[0] for b in boxes)
    wide = [b for b in boxes if b[2] - b[0] >= .55 * span]
    if span <= 0 or len(wide) < max(5, len(lines) / 4):
        # On sparse pages or columns keep Kraken's region order. ONNX
        # regions have no layout order of their own.
        return list(lines) if preserve_columns else _row_order(lines)

    left = median(b[0] for b in wide)
    right = median(b[2] for b in wide)
    top = min(b[1] for b in wide)
    bottom = max(b[3] for b in wide)
    body, notes = [], []
    for line, (x0, y0, x1, y1) in zip(lines, boxes, strict=True):
        outside = x1 <= left or x0 >= right
        if outside and x1 - x0 <= .2 * span and top < (y0 + y1) / 2 < bottom:
            notes.append(line)
        else:
            body.append(line)
    return _row_order(body) + _row_order(notes)


def crop_line(gray, polygon: Sequence[Point]):
    """The line as the handwriting reader's training crops were cut (hw-x ``pinkas_line_crops.py``): integer bounding
    box of the polygon, the far edges one past the last pixel, white outside the polygon. ``gray`` is the page in
    grey ("L"). None for a polygon of fewer than three distinct points."""
    from PIL import Image, ImageDraw

    width, height = gray.size
    points = [(min(max(int(x), 0), width - 1), min(max(int(y), 0), height - 1)) for x, y in polygon]
    if len(set(points)) < 3:
        return None
    x0, y0 = min(x for x, _ in points), min(y for _, y in points)
    x1, y1 = max(x for x, _ in points) + 1, max(y for _, y in points) + 1
    crop = gray.crop((x0, y0, x1, y1))
    mask = Image.new("L", crop.size)
    ImageDraw.Draw(mask).polygon([(x - x0, y - y0) for x, y in points], fill=255)
    masked = Image.new("L", crop.size, 255)
    masked.paste(crop, mask=mask)
    return masked


def _sha256(path) -> str:
    with Path(path).open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def _check_pin(path, expected: str) -> None:
    if _sha256(path) != expected:
        raise ValueError("model checksum mismatch")


# --- backend 1: Kraken (blla, probe only; or our own Kraken weights) ----------------------------------------------------

class KrakenBllaSegmenter:
    """Kraken's baseline segmenter (Kraken 7.2, the ``[handwriting]`` extra), CPU, one thread: the bundled ``blla``
    weights, or with ``model`` and ``sha256`` a local ``.safetensors`` segmentation model of our own (``kraken-own``),
    checked against its pin before it is loaded, as ``heocr.handwriting`` checks a custom segmenter."""

    def __init__(self, model=None, sha256: str | None = None):
        from importlib.metadata import version
        from importlib.resources import as_file, files

        from heocr.handwriting import BUNDLED_SEGMENTER_SHA256, KRAKEN_VERSION, RTL, _check_pin as check_kraken_pin

        if version("kraken") != KRAKEN_VERSION:
            raise ValueError("unsupported Kraken version")
        from kraken.configs import SegmentationInferenceConfig
        from kraken.tasks import SegmentationTaskModel

        if model is None:
            self.name = "kraken-blla"
            with as_file(files("kraken").joinpath("blla.mlmodel")) as bundled:
                _check_pin(bundled, BUNDLED_SEGMENTER_SHA256)
                self.model = SegmentationTaskModel.load_model(bundled)
            self.sha256 = BUNDLED_SEGMENTER_SHA256
        else:
            self.name = "kraken-own"
            check_kraken_pin(model, sha256)
            self.model = SegmentationTaskModel.load_model(model)
            self.sha256 = sha256
        self.version = f"kraken {KRAKEN_VERSION}"
        # As the board's Kraken row and the line-reader probe ran it: a line whose polygon cannot be made is kept
        # without one (and skipped here, counted) rather than failing the page.
        self.config = SegmentationInferenceConfig(accelerator="cpu", device=1, precision="32-true", batch_size=1,
                                                  num_threads=1, raise_on_error=False, text_direction=RTL)

    def segment(self, image) -> list[TextLine]:
        view = image
        if image.width > image.height:
            # The segmenter scales to a fixed height: white padding below bounds the width without moving a pixel.
            from PIL import ImageOps

            view = ImageOps.expand(image, (0, 0, 0, image.width - image.height), fill="white")
        lines = self.model.predict(view.convert("RGB"), self.config).lines or []
        detected = [TextLine(tuple(map(tuple, line.baseline or ())), tuple(map(tuple, line.boundary or ())))
                    for line in lines]
        if self.name == "kraken-own":
            return _manuscript_order(_separate_manuscript_lines(detected, image.size), preserve_columns=True)
        return detected


def _separate_manuscript_lines(lines: list[TextLine], size: tuple[int, int]) -> list[TextLine]:
    """Repair collapsed short masks and keep adjacent rows out of one another's crops.

    The detector follows the baseline even when its polygon runs through the
    word. Estimate the usual ascent from long rows. Only compare overlapping
    boxes and bound the pairwise work on pathological pages.
    """
    import numpy as np

    if not 4 <= len(lines) <= 512:
        return lines
    valid = {}
    ascents = []
    for i, line in enumerate(lines):
        if len(line.boundary) < 3 or len(line.baseline) < 2:
            continue
        x, y = np.asarray(line.baseline).T
        if (np.any(np.diff(x) <= 0) or x[0] < 0 or x[-1] >= size[0]
                or y.min() < 0 or y.max() >= size[1]):
            continue
        left, top, right, bottom = line.bbox
        if not (0 <= left < right < size[0] and 0 <= top < bottom < size[1]):
            continue
        valid[i] = ((left, top, right, bottom), x, y)
        if right - left >= 6 * (bottom - top):
            ascents.append(float(np.median(y)) - top)
    if len(ascents) < 3:
        return lines
    height = float(np.median(ascents))
    if height < 4:
        return lines

    result = lines.copy()
    for i, ((left, top, right, bottom), bx, by) in valid.items():
        line = lines[i]
        points = line.boundary
        # Long rows already have a contour following the script. Restrict
        # repair to short runs, where an errant edge can hide a whole word.
        if right - left > 5 * height or bottom - top > 2 * height:
            continue
        if right - left >= height:
            points = _short_line_mask(line, height, size)
            if points is not line.boundary:
                left, top, right, bottom = TextLine(line.baseline, points).bbox
        x, y = np.asarray(points).T
        baseline = np.interp(x, bx, by)
        for j, ((a, b, c, d), ox, oy) in valid.items():
            if i == j or a >= right or c <= left or b > bottom or d < top:
                continue
            gap = np.interp(x, ox, oy) - baseline
            shared = (x >= a) & (x <= c) & (abs(gap) > .5 * height) & (abs(gap) < 2 * height)
            # At a shared x, leave about a quarter pitch for descenders
            # and the remainder for the body of the lower line.
            y = np.where(shared & (gap > 0), np.minimum(y, baseline + .24 * gap), y)
            y = np.where(shared & (gap < 0), np.maximum(y, baseline + .76 * gap), y)
        boundary = tuple(zip(map(int, x), map(round, y)))
        if boundary != line.boundary and len(set(boundary)) >= 3:
            result[i] = TextLine(line.baseline, boundary)
    return result


def _short_line_mask(line: TextLine, height: float, size: tuple[int, int]) -> tuple[Point, ...]:
    """Rebuild a short line only when most columns lack room above the baseline."""
    import numpy as np
    from PIL import Image, ImageDraw

    left, top, right, bottom = map(int, line.bbox)
    mask = Image.new("1", (right - left + 1, bottom - top + 1))
    ImageDraw.Draw(mask).polygon([(x - left, y - top) for x, y in line.boundary], 1)
    baseline = np.interp(np.arange(left, right + 1), *np.asarray(line.baseline).T)
    ascent = baseline - (top + np.asarray(mask).argmax(0))
    if np.median(ascent) >= .6 * height:
        return line.boundary
    upper = [(x, max(0, int(y - .85 * height))) for x, y in line.baseline]
    lower = [(x, min(size[1] - 1, int(y + .25 * height))) for x, y in reversed(line.baseline)]
    return tuple(upper + lower)


# --- backend 2: an ONNX segmenter (provisional hook) ---------------------------------------------------------------

LONG_EDGE = 1280  # the page is scaled down (never up) to this long edge for the ONNX segmenter
STRIDE = 32  # ... and padded with paper on the right and bottom to a multiple of this
LINE_THRESHOLD = 0.5
MIN_LINE_PIXELS = 24  # line regions smaller than this (at the model's scale) are noise
POLYGON_STEP = 8  # boundary and baseline points every this many columns (model scale)


def _runs(row) -> list[tuple[int, int]]:
    import numpy as np

    edges = np.flatnonzero(np.diff(np.concatenate(([0], row.astype(np.int8), [0]))))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def line_regions(mask) -> list[dict[int, tuple[int, int]]]:
    """Connected line regions of a boolean mask (8-connected, by runs): each as {column: (top, bottom)}, bottom
    exclusive. No SciPy: the core install has none."""
    parent: list[int] = []

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    runs = []  # (y, start, end, id)
    previous: list[tuple[int, int, int]] = []
    for y in range(mask.shape[0]):
        current = []
        for start, end in _runs(mask[y]):
            ident = len(parent)
            parent.append(ident)
            for p_start, p_end, p_id in previous:
                if p_start <= end and start <= p_end:  # 8-connected: touching diagonally counts
                    a, b = find(ident), find(p_id)
                    if a != b:
                        parent[max(a, b)] = min(a, b)
            current.append((start, end, ident))
            runs.append((y, start, end, ident))
        previous = current
    regions: dict[int, dict[int, tuple[int, int]]] = {}
    sizes: dict[int, int] = {}
    for y, start, end, ident in runs:
        root = find(ident)
        columns = regions.setdefault(root, {})
        sizes[root] = sizes.get(root, 0) + end - start
        for x in range(start, end):
            top, bottom = columns.get(x, (y, y + 1))
            columns[x] = (min(top, y), max(bottom, y + 1))
    return [columns for root, columns in regions.items() if sizes[root] >= MIN_LINE_PIXELS]


def _line_from_region(columns: dict[int, tuple[int, int]], factor: float) -> TextLine:
    xs = sorted(columns)
    picked = xs[::POLYGON_STEP] + ([xs[-1]] if (len(xs) - 1) % POLYGON_STEP else [])
    top = [(x / factor, columns[x][0] / factor) for x in picked]
    bottom = [((x + 1) / factor, columns[x][1] / factor) for x in picked]
    return TextLine(tuple(bottom), tuple(top + bottom[::-1]))


class HeocrSegmenter:
    """HeOCR's own line segmenter from a local ONNX file pinned by SHA-256. Provisional contract (version 0):

    - input ``pixels``: float32 ``[1, 1, H, W]``, the page in grey with ink high (``1 - grey / 255``), scaled down to
      a long edge of at most ``LONG_EDGE`` and padded with paper (0) on the right and bottom to a multiple of
      ``STRIDE``;
    - output ``lines``: float32 ``[1, 1, H, W]``, the probability that a pixel lies in a text line's body.

    Each connected region above ``LINE_THRESHOLD`` is a line: its boundary follows the region's top and bottom per
    column, its baseline the bottom. The lines are put in Hebrew reading order (``reading_order``).
    """

    name = "heocr"

    def __init__(self, model, sha256: str):
        from heocr._onnx import runtime

        ort = runtime()

        _check_pin(model, sha256)
        self.sha256 = sha256
        options = ort.SessionOptions()
        options.log_severity_level = 3  # errors only: its warnings are about the model file, not the document
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
        names = ([i.name for i in self.session.get_inputs()], [o.name for o in self.session.get_outputs()])
        if names != (["pixels"], ["lines"]):
            raise ValueError("expected an ONNX segmenter with input 'pixels' and output 'lines'")

    def segment(self, image) -> list[TextLine]:
        import numpy as np
        from PIL import Image

        gray = image.convert("L")
        factor = min(1.0, LONG_EDGE / max(gray.size))
        if factor < 1.0:
            gray = gray.resize((max(1, round(gray.width * factor)), max(1, round(gray.height * factor))),
                               Image.Resampling.BILINEAR)
        width, height = gray.size
        pixels = np.zeros((1, 1, -(-height // STRIDE) * STRIDE, -(-width // STRIDE) * STRIDE), np.float32)
        pixels[0, 0, :height, :width] = 1 - np.asarray(gray, dtype=np.float32) / 255
        probability, = self.session.run(["lines"], {"pixels": pixels})
        if probability.shape != pixels.shape:
            raise ValueError("the segmenter's output differs in shape from its input")
        mask = probability[0, 0, :height, :width] > LINE_THRESHOLD
        return reading_order([_line_from_region(region, factor) for region in line_regions(mask)])


# --- configuration and reading -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class HandwritingPageConfig:
    """Opt into the whole-page handwriting path on image-only pages.

    ``segmenter`` is ``"kraken-blla"`` (Kraken's bundled blla, the ``[handwriting]`` extra; probe only),
    ``"kraken-own"`` (the same Kraken path with a local ``.safetensors`` segmentation model, ``segmenter_model`` pinned
    by ``segmenter_sha256``), ``"ruled"`` (only handwritten responses on ruled worksheets),
    or ``"heocr"`` (a local ONNX segmenter, pinned the same way; provisional contract). ``mode`` is ``"force"`` (every image-only
    page is handwritten) or ``"auto"`` (page by page: handwritten-looking pages whose print reading is weak; our own
    segmenter only), ``"confident"`` (prefer a sufficiently confident handwritten reading), or
    ``"guarded"`` (require geometry, code screening, weak print and confident lines), or
    ``"competing"`` (compare ordinary OCR and handwriting, including response bands). ``reader_model`` and ``reader_sha256``
    replace the bundled line reader with a local ONNX file of the same inputs and outputs. ``reader_nc`` (opt-in)
    replaces it with the non-commercial line reader instead: ``True`` for heocr-reader-handwriting-nc (CC BY-NC-SA
    4.0), or the folder of a local NC bundle (``heocr.ocr.handwriting_nc.load``).
    ``rectify=True`` asks the local sheet flattener to straighten bent pages before detecting lines.
    Returned OCR boxes stay in the original page coordinates.
    ``reader_nc_half_char_lm=True`` halves the character language model's contribution for that reader.
    The NC manuscript path (kraken-own) already uses this setting.
    """

    segmenter: Literal["kraken-blla", "kraken-own", "heocr", "ruled"]
    mode: Literal["force", "auto", "confident", "guarded", "competing"] = "force"
    segmenter_model: str | Path | None = None
    segmenter_sha256: str | None = None
    reader_model: str | Path | None = None
    reader_sha256: str | None = None
    reader_nc: bool | str | Path | None = None
    reader_nc_half_char_lm: bool = False
    rectify: bool = False

    def __post_init__(self):
        if self.segmenter not in SEGMENTERS:
            raise ValueError(f"the handwriting page segmenter must be one of {', '.join(SEGMENTERS)}")
        if self.mode not in ("force", "auto", "confident", "guarded", "competing"):
            raise ValueError("choose force or auto for the handwriting page mode, or confident, guarded or competing "
                             "for reader-based routing")
        for name in ("segmenter_sha256", "reader_sha256"):  # the record's "sha256:" prefix is accepted on a pin
            value = getattr(self, name)
            if isinstance(value, str):
                object.__setattr__(self, name, value.removeprefix("sha256:"))
        if self.segmenter == "kraken-own":
            if (self.segmenter_model is None or Path(self.segmenter_model).suffix not in (".safetensors", ".onnx", ".ort")
                    or not SHA256.fullmatch(self.segmenter_sha256 or "")):
                raise ValueError("the kraken-own segmenter needs a local .safetensors (or .onnx) model and its lowercase SHA-256")
        elif self.segmenter == "heocr":
            if self.segmenter_model is None or not SHA256.fullmatch(self.segmenter_sha256 or ""):
                raise ValueError("the heocr segmenter needs a local model file and its lowercase SHA-256")
        elif self.segmenter_model is not None or self.segmenter_sha256 is not None:
            if self.segmenter == "ruled":
                raise ValueError("ruled does not take a segmenter model")
            raise ValueError("kraken-blla uses Kraken's bundled weights: give no segmenter model")
        if (self.reader_model is None) != (self.reader_sha256 is None) or (
                self.reader_model is not None and not SHA256.fullmatch(self.reader_sha256)):
            raise ValueError("a local handwriting line reader needs its model file and its lowercase SHA-256 together")
        if self.reader_nc and self.reader_model is not None:
            raise ValueError("give either a local handwriting line reader or the NC reader, not both")
        if self.reader_nc_half_char_lm and not self.reader_nc:
            raise ValueError("reader_nc_half_char_lm requires an NC handwriting reader")

    @property
    def _use_half_char_lm(self) -> bool:
        # The full character prior suppresses visible letters and marks in manuscripts.
        return self.reader_nc_half_char_lm or (self.segmenter == "kraken-own" and bool(self.reader_nc))

    def provenance(self) -> dict:
        from heocr.models import HANDWRITING_READER

        pins = {"path": "page_lines", "mode": self.mode, "segmenter": self.segmenter}
        if self.rectify:
            pins["rectify"] = True
        if self.segmenter_sha256:
            pins["segmenter_sha256"] = f"sha256:{self.segmenter_sha256}"
        if self.reader_nc:
            from heocr.models import HANDWRITING_NC, HANDWRITING_NC_FILES, HANDWRITING_NC_VERSION

            if self.reader_nc is True:
                pins["reader"] = f"{HANDWRITING_NC}-{HANDWRITING_NC_VERSION}"
                pins["reader_sha256"] = f"sha256:{HANDWRITING_NC_FILES['backbone.fp16.onnx'].sha256}"
            else:
                pins["reader"] = "local-nc"
            pins["reader_licence"] = "CC-BY-NC-SA-4.0"
            if self._use_half_char_lm:
                pins["reader_nc_half_char_lm"] = True
        elif self.reader_model is None and _phone is not None:  # load_line_reader(None) is the phone's reader
            pins["reader"] = "local"
            pins["reader_sha256"] = f"sha256:{_phone.reader_sha256}"
        elif self.reader_model is None:
            pins["reader"] = HANDWRITING_READER.public_id
            pins["reader_sha256"] = f"sha256:{HANDWRITING_READER.sha256}"
        else:
            pins["reader"] = "local"
            pins["reader_sha256"] = f"sha256:{self.reader_sha256}"
        return pins


def load_segmenter(config: HandwritingPageConfig) -> Segmenter:
    if config.segmenter == "ruled":
        from heocr.handwriting_ruled import RuledSegmenter

        return RuledSegmenter()
    if config.segmenter == "kraken-blla":
        return KrakenBllaSegmenter()
    if config.segmenter == "kraken-own":
        if Path(config.segmenter_model).suffix == ".ort" and _phone is not None:  # the phone apps' native runtime
            from heocr.handwriting_seg_onnx import OnnxBllaSegmenter

            return OnnxBllaSegmenter(config.segmenter_model, config.segmenter_sha256,
                                     session=_phone.session(Path(config.segmenter_model)),
                                     height=_phone.segmenter_height)
        if Path(config.segmenter_model).suffix == ".onnx":
            from heocr.handwriting_seg_onnx import OnnxBllaSegmenter

            return OnnxBllaSegmenter(config.segmenter_model, config.segmenter_sha256)
        return KrakenBllaSegmenter(config.segmenter_model, config.segmenter_sha256)
    return HeocrSegmenter(config.segmenter_model, config.segmenter_sha256)


def load_line_reader(model=None, sha256: str | None = None):
    """The bundled handwriting line reader (v1.2), or a local ONNX line reader with the same contract.

    Where a phone runtime is registered, no model means the phone's own reader: phones ship no ONNX Runtime for
    Python, so the bundled reader cannot load there."""
    from heocr.models import HANDWRITING_READER, bundled_dir, locate
    from heocr.ocr.handwriting_lines import ALPHABET_SHA256, PRIORS_SHA256
    from heocr.ocr.handwriting_reader import HandwritingLineReader

    if _phone is not None and (model is None or Path(model) == _phone.reader_model):
        return _phone.reader()
    if model is None:
        model, sha256 = locate(HANDWRITING_READER), HANDWRITING_READER.sha256
    data = bundled_dir()
    return HandwritingLineReader(model, data / "heocr_lines_handwriting.alphabet.json",
                                 data / "heocr_lines_handwriting.priors.json.gz", model_sha256=sha256,
                                 alphabet_sha256=ALPHABET_SHA256, priors_sha256=PRIORS_SHA256)


def manuscript_config(reader_nc: bool | str | Path | None = None) -> "HandwritingPageConfig | None":
    """The default page route for manuscript pages: HeOCR's own segmenter (``heocr.models.HANDWRITING_SEGMENTER``, fetched
    the first time a page needs it), ``guarded`` mode (geometry gate, code screening, weak print reading and confident
    lines all required). ``reader_nc`` selects the opt-in NC line reader. With Kraken (the ``handwriting`` extra) the
    segmenter runs in Kraken; without it, as the same network in ONNX Runtime when NumPy is
    installed (the ``handwriting-lite`` extra); with neither, None: pages then read as print."""
    from importlib.util import find_spec

    from heocr.models import HANDWRITING_SEGMENTER, HANDWRITING_SEGMENTER_ONNX

    if _phone is not None and find_spec("numpy") is not None and reader_nc in (None, False):
        return HandwritingPageConfig("kraken-own", mode="guarded", segmenter_model=_phone.segmenter_model,
                                     segmenter_sha256=_phone.segmenter_sha256, reader_model=_phone.reader_model,
                                     reader_sha256=_phone.reader_sha256)
    if find_spec("kraken") is not None:
        return HandwritingPageConfig("kraken-own", mode="guarded", segmenter_model=Path(SEGMENTER_FILE),
                                     segmenter_sha256=HANDWRITING_SEGMENTER.sha256, reader_nc=reader_nc or None)
    if all(find_spec(name) is not None for name in ("numpy", "onnxruntime")):
        return HandwritingPageConfig("kraken-own", mode="guarded", segmenter_model=Path(SEGMENTER_ONNX_FILE),
                                     segmenter_sha256=HANDWRITING_SEGMENTER_ONNX.sha256, reader_nc=reader_nc or None)
    return None


def _fetch_segmenter(doc, onnx: bool = False) -> Path:
    """The released segmenter: from the cache, else downloaded once. Offline mode and a time limit disable the download."""
    import os

    from heocr import models

    model = models.HANDWRITING_SEGMENTER_ONNX if onnx else models.HANDWRITING_SEGMENTER
    try:
        return models.locate(model)
    except models.ModelError:
        offline = os.environ.get("HF_HUB_OFFLINE", "").upper() in {"1", "YES", "TRUE", "ON"}
        if offline or getattr(doc, "_deadline", None) is not None:
            raise
        return models.download(model.public_id, timeout=20)


@dataclass
class LineReading:
    line: TextLine
    text: str
    confidence: float


@dataclass
class PageReading:
    """The lines of one page, in reading order, and what became of each line the segmenter found."""

    lines: list[LineReading] = field(default_factory=list)  # every line cut and read, empty readings included
    lines_detected: int = 0
    lines_skipped: list[TextLine] = field(default_factory=list)  # no usable polygon
    lines_failed: list[TextLine] = field(default_factory=list)  # the reader raised
    lines_unread_time: list[TextLine] = field(default_factory=list)  # left when the time limit came
    seconds_segment: float = 0.0
    seconds_read: float = 0.0

    @property
    def read(self) -> list[LineReading]:
        return [reading for reading in self.lines if reading.text]

    @property
    def text(self) -> str:
        return "\n".join(reading.text for reading in self.read)

    @property
    def lines_unread(self) -> int:
        """Lines the segmenter found that gave no text, for any reason."""
        return self.lines_detected - len(self.read)

    def counts(self) -> dict:
        return {"lines_detected": self.lines_detected, "lines_read": len(self.read),
                "lines_unread": self.lines_unread, "lines_empty": len(self.lines) - len(self.read),
                "lines_skipped": len(self.lines_skipped), "lines_failed": len(self.lines_failed),
                "lines_unread_time_limit": len(self.lines_unread_time),
                "chars": sum(len(reading.text) for reading in self.read)}


_line_listener: "Callable[[int, int, str], None] | None" = None


def register_line_listener(listener: "Callable[[int, int, str], None] | None") -> None:
    """Call ``listener(done, total, text)`` while a page is read line by line: once with ``(0, total, "")`` when the
    segmenter has found ``total`` lines, then after each line is read with the lines handled so far and that line's
    text (logical order, possibly empty). The apps use it to show lines as they appear and to count progress. What is
    shown is a preview: the route may still reject the page after reading it (``None`` removes the listener). An
    exception in the listener is ignored."""
    global _line_listener
    _line_listener = listener


def _notify(done: int, total: int, text: str) -> None:
    if _line_listener is not None:
        try:
            _line_listener(done, total, text)
        except Exception:  # a display problem must never cost a reading
            pass


def lines_at_once(reader) -> int:
    """How many lines ``reader`` reads side by side: what its class says, or the class of the reader it wraps
    (``reads_with``), else one."""
    return getattr(type(getattr(reader, "reads_with", reader)), "lines_at_once", 1)


def _line_vote(line: LineReading) -> tuple[bool, int]:
    length = len(line.text)
    return length >= 4 and line.confidence >= .85, max(4, min(64, length))


def read_lines(image, segmenter: Segmenter, reader, *, stop=lambda: False, count=lambda total: None,
               retry=False) -> PageReading:
    """Segment one page image and read each line with ``reader`` (``read(image) -> (text, confidence)``). ``count(total)`` gives
    what to call with the number of lines handled so far, or None (``heocr.progress.lines``). A reader whose
    ``lines_at_once`` is above 1 is called from that many threads; the lines are still taken, and reported, in order."""
    started = time.perf_counter()
    lines = segmenter.segment(image)
    page = PageReading(lines_detected=len(lines), seconds_segment=time.perf_counter() - started)
    _notify(0, len(lines), "")
    tell = count(len(lines))
    gray = image.convert("L")
    started = time.perf_counter()
    # A guided segmenter can sample along a curved baseline instead of masking a box.
    custom_crop = getattr(segmenter, "crop", None)
    read = reader.read
    if getattr(segmenter, "name", None) == "kraken-own" and hasattr(type(reader), "read_manuscript"):
        read = reader.read_manuscript

    def reading(line: TextLine):
        """What reads the line's crop, or None when it has no usable polygon."""
        if len(line.boundary) < 3:
            return None
        crop = custom_crop(gray, line) if custom_crop else crop_line(gray, line.boundary)
        return None if crop is None else pool.submit(read, crop) if pool else partial(read, crop)

    ahead = min(lines_at_once(reader), len(lines))
    pool = ThreadPoolExecutor(ahead, "heocr-line") if ahead > 1 else None
    waiting = deque()  # the readings of the lines from ``index`` on: the one taken next and those read meanwhile
    confident = support = weight = 0
    try:
        for index, line in enumerate(lines):
            if retry:
                # Even perfect, full-length lines from here on cannot save this trial.
                left = len(lines) - index
                if not _retry_enough(confident + left, support + 64 * left, weight + 64 * left):
                    break
                weight += 4  # includes failed crops and empty lines
            if tell is not None:
                tell(index)
            if stop():
                page.lines_unread_time.extend(lines[index:])
                break
            while len(waiting) < max(ahead, 1) and index + len(waiting) < len(lines):
                waiting.append(reading(lines[index + len(waiting)]))
            found = waiting.popleft()
            if found is None:
                page.lines_skipped.append(line)
                _notify(index + 1, len(lines), "")
                continue
            try:
                text, confidence = found.result() if pool else found()
            except Exception:
                page.lines_failed.append(line)
                _notify(index + 1, len(lines), "")
                continue
            page.lines.append(LineReading(line, " ".join(text.split()), confidence))
            if retry:
                strong, length = _line_vote(page.lines[-1])
                weight += length - 4
                if strong:
                    confident += 1
                    support += length
            _notify(index + 1, len(lines), page.lines[-1].text)
        else:
            if tell is not None:
                tell(len(lines))
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
    page.seconds_read = time.perf_counter() - started
    return page


def _gate_score(image) -> tuple[float | None, float]:
    """The geometry gate's score of a page and its threshold (SciPy: the handwriting extra)."""
    from heocr.handwriting_geometry import MIN_HANDWRITING_SCORE, handwriting_score

    return handwriting_score(image), MIN_HANDWRITING_SCORE


def _bbox(line: TextLine, size) -> list[float]:
    x0, y0, x1, y1 = line.bbox
    return [max(0.0, x0), max(0.0, y0), min(float(size[0]), x1 + 1), min(float(size[1]), y1 + 1)]


@dataclass
class HandwritingPageReader:
    """Keep the loaded segmenter and line reader, or their load failure, for one document. ``read`` has the shape of
    ``heocr.handwriting.HandwritingReader.read``: ``(status, OcrLine readings in reading order)``, an empty list when
    the route failed; ``lines_unread`` counts the lines of the last reading that gave no text, ``last`` holds it."""

    config: HandwritingPageConfig
    segmenter: Segmenter | None = None
    reader: object | None = None
    load_failed: bool = False
    lines_unread: int = 0
    last: PageReading | None = None
    nc_tool: str | None = None
    nc_pins: dict | None = None
    rectification: str | None = None
    load_error: int = 0
    memo: tuple | None = field(default=None, repr=False)  # (image key, lines) from ``segmenter_turn``, used once

    def _flat_read(self, doc, image) -> tuple[PageReading, list[list[float]]] | None:
        """Try the pinned sheet model. Reject a bad map for the entire page, never drop individual lines."""
        from heocr.ocr.flatsheet import flattener_for
        from heocr.ocr.regions import MAX_RENDER_PIXELS

        self.rectification = "fallback"
        flattener = flattener_for(doc)
        if flattener is None:
            self.rectification = "unavailable"
            return None
        if time_up(doc):
            return None
        sheet = flattener.flat(image, max_pixels=MAX_RENDER_PIXELS)
        if sheet is None:
            self.rectification = "flat_enough"
            return None
        if time_up(doc) or (sheet.image.width > sheet.image.height and sheet.image.width ** 2 > MAX_RENDER_PIXELS):
            return None
        reading = read_lines(sheet.image, self.segmenter, self.reader, stop=lambda: time_up(doc),
                             count=lambda total: progress.lines(doc, total))
        if not reading.read:
            return None
        boxes = []
        for result in reading.read:
            box = sheet.box_back(_bbox(result.line, sheet.image.size))
            if not all(math.isfinite(v) for v in box):
                return None
            left, top, right, bottom = box
            clipped = [max(0.0, left), max(0.0, top), min(float(image.width), right), min(float(image.height), bottom)]
            if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
                return None
            boxes.append(clipped)
        self.rectification = "applied"
        return reading, boxes

    def _load(self, doc=None) -> None:
        if self.segmenter is None and not self.load_failed:
            try:
                if self.config.segmenter_model in (Path(SEGMENTER_FILE), Path(SEGMENTER_ONNX_FILE)):  # fetched on need
                    self.config = replace(self.config, segmenter_model=_fetch_segmenter(
                        doc, onnx=self.config.segmenter_model == Path(SEGMENTER_ONNX_FILE)))
                self.segmenter = load_segmenter(self.config)
                if self.config.reader_nc:
                    from heocr.ocr.handwriting_nc import load

                    self.reader, self.nc_tool, self.nc_pins = load(
                        None if self.config.reader_nc is True else self.config.reader_nc,
                        half_char_lm=self.config._use_half_char_lm)
                else:
                    self.reader = load_line_reader(self.config.reader_model, self.config.reader_sha256)
            except Exception as exc:
                from heocr.models import ModelError

                # Remember only the category, never paths or backend messages.
                if isinstance(exc, (ModelError, FileNotFoundError)):
                    self.load_error = 1
                elif isinstance(exc, ImportError):
                    self.load_error = 2
                else:
                    self.load_error = 3
                self.segmenter, self.reader, self.load_failed = None, None, True

    def read(self, doc, image, *, mapped_only=False) -> tuple[str, list]:
        """Read a page. While ``doc._hw_kept`` holds a dictionary, a finished reading is kept there, and the same image asked
        for again with the same settings is answered from it."""
        kept = getattr(doc, "_hw_kept", None)
        if kept is None:
            return self._read(doc, image, mapped_only=mapped_only)
        page = _image_key(image)
        noted = getattr(self.reader, "entropy", None)  # what a competing reading notes of each line (``handwriting_compete``)
        found = kept.get((page, self.config, mapped_only))
        if found is not None and not time_up(doc):
            status, readings, self.last, self.lines_unread, self.rectification, self.segmenter, notes = found
            if noted is not None:
                noted.extend(notes)
            return status, copy.deepcopy(readings)
        status, readings = self._read(doc, image, mapped_only=mapped_only)
        if not time_up(doc):  # loading the models can have changed ``config``
            kept[page, self.config, mapped_only] = (status, copy.deepcopy(readings), self.last, self.lines_unread,
                                                    self.rectification, self.segmenter, list(noted or ()))
        return status, readings

    def _read(self, doc, image, *, mapped_only=False, retry=False) -> tuple[str, list]:
        from heocr.ocr.regions import MAX_RENDER_PIXELS
        from heocr.ocr.tesseract import OcrLine

        self.lines_unread, self.last, self.rectification = 0, None, None
        if image.width > image.height and image.width ** 2 > MAX_RENDER_PIXELS:
            return "hw_page_input_too_wide", []
        if time_up(doc):
            return "hw_page_time_limit", []
        self._load(doc)
        if self.segmenter is None:
            return "hw_page_segmenter_unavailable", []
        if time_up(doc):
            return "hw_page_time_limit", []
        flat = None
        if self.config.rectify:
            try:
                flat = self._flat_read(doc, image)
            except Exception:
                # Rectification is optional. Keep paths and backend diagnostics out of the document.
                self.rectification = "fallback"
            if flat is None and mapped_only:
                return "hw_page_no_map", []
            if flat is None and time_up(doc):
                return "hw_page_time_limit", []
        try:
            if flat is None:
                memo, self.memo = self.memo, None
                segmenter = (_Segmented(self.segmenter, memo[1]) if memo is not None and memo[0] == _image_key(image)
                             else self.segmenter)
                reading = read_lines(image, segmenter, self.reader, stop=lambda: time_up(doc),
                                     count=lambda total: progress.lines(doc, total), retry=retry)
                boxes = [_bbox(r.line, image.size) for r in reading.read]
            else:
                reading, boxes = flat
        except Exception:
            # Do not include backend messages, which can contain paths or document text.
            return "hw_page_failed", []
        self.last = reading
        if not reading.lines_detected:
            return "hw_page_no_lines", []
        if not reading.read:
            return "hw_page_no_text", []
        self.lines_unread = reading.lines_unread
        return "hw_page_lines", [OcrLine(r.text, box, [round(100 * r.confidence, 2)])
                                 for r, box in zip(reading.read, boxes, strict=True)]


TURN_LONG_SHARE = .25  # a long line spans at least a quarter of the page's width, and four times its height
TURN_MIN_LONG = 5  # a page with this many long lines as it stands is taken as upright
TURN_LOOK_SHARE = .15  # a look at the page on its side, made small, counts the lines over this share of its width ...
TURN_LOOK_LINES = 4  # ... and fewer than this many settle that the page stands: a turn needs ``TURN_MIN_LONG`` longer ones
TURN_SMALL = .0125  # of the page's long edge: the small look can miss lines whose letters are smaller than this, and ...
TURN_FILL = .5  # ... there the marks, end to end, must be too short to fill this share of ``TURN_MIN_LONG`` long lines
TURN_PLENTY = 2.0  # times the ink of those lines: a page with so much writing is no short list, whatever the look finds
TURN_JOINED, TURN_LOOSE = .12, 15  # a mark over this share of the long edge is ruling, joined to the writing it crosses: then
# at least so many loose marks have to be left to tell the writing's size by
TURN_ASIDE = .1  # words standing on end, this much of the length of those lying level, say that the page may lie on its side: ...
TURN_FEWER = 1.2  # ... it does when a small look finds this many times as many lines on it turned as on it as it stands
TURN_PROBE_LINES = 5  # the longest lines read to tell a quarter turn from three quarters


def _image_key(image) -> tuple:
    return image.mode, image.size, hashlib.blake2b(image.tobytes(), digest_size=16).digest()


class _Segmented:
    """A segmenter whose lines for one image are known already (``segmenter_turn``): the page is not segmented twice."""

    def __init__(self, segmenter, lines):
        self._segmenter, self._lines = segmenter, lines

    def segment(self, image) -> list[TextLine]:
        return list(self._lines)

    def __getattr__(self, name):
        return getattr(self._segmenter, name)


def _long_lines(lines: Sequence[TextLine], size) -> int:
    count = 0
    for line in lines:
        if not (line.boundary or line.baseline):
            continue
        x0, y0, x1, y1 = line.bbox
        count += x1 - x0 >= TURN_LONG_SHARE * size[0] and x1 - x0 >= 4 * (y1 - y0)
    return count


def _probe_confidence(reader: "HandwritingPageReader", image, lines) -> float:
    """Mean line-reader confidence on the longest lines of one turn of the page."""
    longest = sorted((line for line in lines if len(line.boundary) >= 3),
                     key=lambda line: line.bbox[0] - line.bbox[2])[:TURN_PROBE_LINES]
    crops = [crop for crop in (crop_line(image, line.boundary) for line in longest) if crop is not None]
    return _mean_confidence(reader, crops)


def _mean_confidence(reader: "HandwritingPageReader", crops) -> float:
    """The line reader's mean confidence on some pieces of the page, read side by side where the reader allows."""
    read = reader.reader.read
    if getattr(reader.segmenter, "name", None) == "kraken-own" and hasattr(type(reader.reader), "read_manuscript"):
        read = reader.reader.read_manuscript

    def score(crop) -> float | None:
        try:
            return float(read(crop)[1])
        except Exception:
            return None

    ahead = min(lines_at_once(reader.reader), len(crops))
    if ahead > 1:
        with ThreadPoolExecutor(ahead, "heocr-line") as pool:
            scores = list(pool.map(score, crops))
    else:
        scores = list(map(score, crops))
    scores = [value for value in scores if value is not None]
    return sum(scores) / len(scores) if scores else 0.0


def _turn_unchecked(doc: Document) -> None:
    """Say in the output that a page's turn could not be checked, for want of the segmenter or because it failed: a page
    of handwriting lying on its side may have been read as it stands."""
    if "hw_page_turn_unchecked" not in doc.flags:
        doc.flags.append("hw_page_turn_unchecked")


def _words_lie(doc: Document, gray) -> tuple[bool, list]:
    """What the photo detector's pieces say of the page: whether they clearly run across it (``heocr.ocr.pieces.clearly_level``),
    and those that stand on end, the longest first, where there are enough that the page may lie on its side. It costs a few
    seconds at most and also tells for a few lines of writing, which show ``orientation.lines_run_across`` too little ink.
    Neither when the detector cannot run."""
    from heocr.ocr import pieces

    detector = pieces.detector_for(doc, flag=False)
    if detector is None:
        return False, []
    try:
        found = detector.find(gray.convert("RGB"))
        level, standing = pieces._lengths(found)
        on_end = sorted((piece for piece in found if piece.height > 1.5 * piece.width), key=lambda piece: -piece.height)
        return pieces.clearly_level(found, gray.width), on_end if standing > TURN_ASIDE * level else []
    except Exception:  # the full check then decides
        return False, []


def _words_turn(reader: "HandwritingPageReader", gray, on_end) -> int:
    """The quarter turn of a page some of whose words stand on end, or 0 when that is not clear. Small looks count its lines as
    it stands and turned (``lines_across``): a list in narrow columns on its side shows more of them turned. An upright
    column of single figures does not, though its figures stand on end too. The line reader's mean confidence on the longest of those words, turned
    each way, decides between the two turns. It costs a fifth of the full check."""
    from heocr.ocr.orientation import turned

    look = getattr(reader.segmenter, "lines_across", None)
    if look is None:
        return 0
    try:
        aside = look(turned(gray, 90), 0)
        if aside is None or aside < TURN_MIN_LONG or aside < TURN_FEWER * look(gray, 0):
            return 0
        words = []
        for piece in on_end[:TURN_PROBE_LINES]:
            x0, y0, x1, y1 = piece.bbox()
            edge = .15 * piece.width
            words.append(gray.crop((max(0, int(x0 - edge)), max(0, int(y0 - edge)),
                                    min(gray.width, int(x1 + edge)), min(gray.height, int(y1 + edge)))))
        sure = {degrees: _mean_confidence(reader, [turned(word, degrees) for word in words]) for degrees in (90, 270)}
    except Exception:  # the full check then decides
        return 0
    return 0 if sure[90] == sure[270] else max(sure, key=sure.get)


def _marks(gray) -> list[float]:
    """The longer side of each mark of ink (a letter, or some joined ones), as a share of the page's long edge."""
    import numpy as np
    from PIL import Image, ImageFilter

    from heocr.handwriting_geometry import _find_boxes, _label8

    scale = min(1, 1600 / max(gray.size))
    view = gray.convert("L").resize(tuple(max(1, round(side * scale)) for side in gray.size), Image.Resampling.BOX)
    ink = np.asarray(view.filter(ImageFilter.MaxFilter(9)), dtype=np.int16) - np.asarray(view) >= 40
    labels, count = _label8(ink)
    if not count:
        return []
    sizes = np.bincount(labels.ravel(), minlength=count + 1)[1:]
    return [float(max(y1 - y0, x1 - x0)) / max(view.size)
            for (y0, y1, x0, x1), size in zip(_find_boxes(labels, count), sizes) if size >= 8]


def _stands(segmenter, gray) -> bool:
    """Whether a cheap look settles that the full check would not turn the page: a short list in a narrow column says too
    little to the other looks. The segmenter looks at the page turned on its side and made small (``lines_across``, where it
    has one), and finds too few lines there; the two quarter turns segment alike, so one is looked at. Small writing is lost
    to that look: it is settled only when all its ink would not fill the long lines a turn needs. A page with far more ink
    than those lines is left to the full check."""
    from heocr.ocr.orientation import turned

    look = getattr(segmenter, "lines_across", None)
    if look is None:
        return False
    try:
        marks = _marks(gray)
        loose = [mark for mark in marks if mark <= TURN_JOINED]
        joined = len(loose) < len(marks)
        if not loose or joined and len(loose) < TURN_LOOSE:
            return False
        filled = sum(loose) / (TURN_MIN_LONG * TURN_LONG_SHARE * gray.height / max(gray.size))
        if statistics.median(loose) < TURN_SMALL:
            return not joined and filled < TURN_FILL
        if filled >= TURN_PLENTY:
            return False
        found = look(turned(gray, 90), TURN_LOOK_SHARE)
    except Exception:  # the full check then decides
        return False
    return found is not None and found < TURN_LOOK_LINES


def segmenter_turn(doc: Document, reader: "HandwritingPageReader", gray) -> int:
    """The counter-clockwise quarter turn (0, 90 or 270) a page is read in when print has not chosen one: print
    abstained, or did not read the page (force mode). A page whose ink runs across it (``orientation.lines_run_across``),
    or else whose words do (``_words_lie``), stays as it is and is not segmented: segmenting it can cost more than
    all the rest of its reading. So does a page on which a small look finds too few lines when it lies on its side
    (``_stands``), and one whose segmentation as it stands finds ``TURN_MIN_LONG`` long lines.
    Otherwise a quarter or three-quarter turn is taken only when its segmentation finds at least that many long lines and
    more than twice as many as the page as it stands; the two turns segment alike, so the line reader's mean confidence on
    their longest lines decides between them. Half turns are left to print. The lines of a list in narrow columns are never
    long: where words stand on end, two small looks and those words tell first (``_words_turn``)."""
    from heocr.ocr.orientation import lines_run_across, turned

    doc._hw_turned_by_words = False
    if lines_run_across(gray):
        return 0
    across, on_end = _words_lie(doc, gray)
    if across:
        return 0
    reader._load(doc)
    if reader.segmenter is None:
        _turn_unchecked(doc)
        return 0
    if on_end and not time_up(doc) and (degrees := _words_turn(reader, gray, on_end)):
        doc._hw_turned_by_words = True
        return degrees
    if time_up(doc) or _stands(reader.segmenter, gray):
        return 0
    try:
        here = reader.segmenter.segment(gray)
    except Exception:
        _turn_unchecked(doc)
        return 0
    reader.memo = (_image_key(gray), here)
    standing = _long_lines(here, gray.size)
    if standing >= TURN_MIN_LONG:
        return 0
    found = {}
    for degrees in (90, 270):
        if time_up(doc):
            return 0
        image = turned(gray, degrees)
        try:
            lines = reader.segmenter.segment(image)
        except Exception:
            _turn_unchecked(doc)
            continue
        if _long_lines(lines, image.size) >= max(TURN_MIN_LONG, 2 * standing + 1):
            found[degrees] = image, lines
    if not found or time_up(doc):
        return 0
    chosen = next(iter(found)) if len(found) == 1 else max(found, key=lambda d: _probe_confidence(reader, *found[d]))
    image, lines = found[chosen]
    reader.memo = (_image_key(image), lines)
    return chosen


def quarter_check(doc: Document, reader: "HandwritingPageReader", gray, degrees: int) -> int:
    """Print's quarter turn of a handwritten page, checked against the opposite quarter turn. Print chooses between
    them by how well each reads as print, which on handwriting can leave the page upside down; the two segment
    alike, so the line reader's mean confidence on their longest lines decides, and print's turn is kept unless the
    other reads strictly more confidently. Half turns and pages print left as they stand are not checked."""
    if degrees not in (90, 270):
        return degrees
    reader._load(doc)
    if reader.segmenter is None:
        _turn_unchecked(doc)
        return degrees
    if time_up(doc):
        return degrees
    from heocr.ocr.orientation import turned

    found = {}
    for turn in (degrees, 360 - degrees):
        if time_up(doc):
            return degrees
        image = turned(gray, turn)
        try:
            found[turn] = image, reader.segmenter.segment(image)
        except Exception:
            _turn_unchecked(doc)
            return degrees
    other = 360 - degrees
    chosen = other if _probe_confidence(reader, *found[other]) > _probe_confidence(reader, *found[degrees]) else degrees
    image, lines = found[chosen]
    reader.memo = (_image_key(image), lines)
    return chosen


def read_page(doc: Document, image, page: Page, scale: float) -> bool:
    """Force mode: read an image-only page line by line and append it. When nothing is read the page is reported
    unread (``heocr.handwriting._forced_unread``), never read by print OCR."""
    from heocr.handwriting import _forced_unread
    from heocr.ocr.regions import has_ink

    reader: HandwritingPageReader = doc._handwriting
    force = reader.config.mode == "force"
    gray = image.convert("L")
    if not has_ink(gray):
        page.flags.append("hw_page_no_ink")
        return _forced_unread(doc, page, "hw_page_no_ink") if force else False
    status, readings = reader.read(doc, gray)
    page.flags.append(status)
    if reader.rectification:
        page.signals["hw_page_rectification"] = reader.rectification
    if reader.last is not None:
        page.signals["handwriting_page"] = {"segmenter": reader.config.segmenter, **reader.last.counts()}
    if not readings:
        if force and not time_up(doc):
            return _forced_unread(doc, page, status)
        if time_up(doc):
            page.route = "none"
            page.coverage.update(chars_read=0, status="unread")
            doc.pages.append(page)
            doc.flags.append("time_limit_reached")
            doc.unread.append(Unread(scope="page", reason="time_limit", page=page.index))
            return True
        return False
    _append(doc, page, gray, scale, reader, readings)
    return True


def _append(doc: Document, page: Page, gray, scale: float, reader: HandwritingPageReader, readings) -> None:
    """Append the page read line by line: one block per line, the counts in the page's signals."""
    from heocr.ocr.regions import short_for_ink
    from heocr.ocr.tesseract import OcrResult

    config, segmenter = reader.config, reader.segmenter
    responses_only = config.segmenter == "ruled" and segmenter.name != "notebook"
    if segmenter.sha256 is not None:
        doc.components[f"handwriting_segmenter:{segmenter.name}"] = f"sha256:{segmenter.sha256}"
    if responses_only:
        page.flags.append("handwriting_responses_only")
    if getattr(segmenter, "version", None):
        doc.components["onnxruntime" if getattr(segmenter, "runtime", None) == "onnx" else "kraken"] = segmenter.version
    if config.reader_nc:
        from heocr.ocr.handwriting_nc import primary_pin

        doc.components[f"handwriting_reader:{reader.nc_tool}"] = primary_pin(reader.nc_pins)
        doc.components["handwriting_reader_licence"] = "CC-BY-NC-SA-4.0"
        tool = reader.nc_tool
    elif config.reader_model is None:
        from heocr.models import HANDWRITING_READER

        doc.components[f"handwriting_reader:{HANDWRITING_READER.public_id}"] = f"sha256:{HANDWRITING_READER.sha256}"
        tool = TOOL
    else:
        doc.components["handwriting_reader:local"] = f"sha256:{config.reader_sha256}"
        tool = LOCAL_TOOL
    dpi = round(scale * 72, 1)
    right, bottom = page.width, page.height
    if abs(gray.width / scale - right) > abs(gray.width / scale - bottom):
        right, bottom = bottom, right  # read on its side: these boxes are in the turned page until they are turned back
    for read in readings:
        x0, y0, x1, y1 = (v / scale for v in read.bbox)
        bbox = [x0, y0, min(x1, right), min(y1, bottom)]
        doc.blocks.append(Block(
            kind="text", source="ocr", tool=tool, page=page.index, text=read.text, bbox=bbox, direction="rtl",
            lines=[Line(read.text, bbox)],
            ocr={"status": "unverified", "engine": ENGINE, "lang": "heb", "dpi": dpi, "words": len(read.text.split()),
                 "mean_confidence": read.confidences[0]},
            flags=["ocr_unverified", "hw_page_lines"]))
    if reader.lines_unread:
        page.flags.append("handwriting_lines_unread")
        page.signals["handwriting_lines_unread"] = reader.lines_unread
    if reader.last.lines_unread_time and "time_limit_reached" not in doc.flags:
        doc.flags.append("time_limit_reached")
    short, outside = short_for_ink(gray, OcrResult(readings))
    if responses_only:
        doc.unread.append(Unread(scope="page", page=page.index, reason="handwriting_responses_only",
                                 detail="Only response bands were read. Check other content outside the guides."))
    if short:
        page.flags.append("ocr_short_for_ink")
        doc.unread.append(Unread(scope="page", reason="ocr_short_for_ink", page=page.index,
                                 detail=f"{outside:.0%} of the ink lies outside every OCR line"))
    page.signals.update(render_dpi=dpi, ocr_engine=ENGINE)
    page.coverage.update(chars_read=0, chars_ocr=sum(len(read.text) for read in readings),
                         ink_outside_ocr_share=outside, status="partial" if short or responses_only else "ocr")
    page.route = "ocr"
    doc.pages.append(page)


# --- page-level routing (mode="auto") -----------------------------------------------------------------------------------

PRINT_SURE = "ocr_photo_print_confidence"  # signal: how sure the print reading of a photo is that HeOCR's line reader read
PRINT_WEAK_CONFIDENCE = 50.0  # a print reading whose Tesseract words average under this confidence (0-100) is weak


def _contains_code(gray) -> bool:
    """Veto the whole page, including the margins. Never use or retain a decoded payload."""
    from heocr.handwriting_geometry import has_finder_pattern

    try:
        import zxingcpp
    except ImportError:  # the phone apps carry no zxing-cpp: the finder-pattern check alone keeps print on a code
        return has_finder_pattern(gray)

    # Include failed checksums on linear symbols. Spurious undecodable
    # matrix candidates in pen strokes need independent finder evidence.
    for symbol in zxingcpp.read_barcodes(gray, return_errors=True):
        if symbol.valid or symbol.format.value & zxingcpp.BarcodeFormat.LinearCodes.value:
            return True
    return has_finder_pattern(gray)


def _guarded_print(page: Page, blocks, *, ruled: bool) -> bool:
    """Protect tables, unscored text and substantial print even if ink coverage is poor.

    Ruled response sheets can have a column of confidently read prompts.
    On those sheets only, tolerate mixed evidence below the dominance cut.
    """
    total = strong = weighted = 0
    for block in blocks:
        if block.kind == "table" or block.cells:
            return True
        n = len(block.text or "")
        if not n:
            continue
        confidence = (block.ocr or {}).get("mean_confidence")
        if confidence is None and PRINT_SURE in page.signals:
            confidence = (block.ocr or {}).get("layout_confidence")
        if confidence is None or not 0 <= confidence <= 100:
            return True
        total += n
        weighted += n * confidence
        if confidence >= 80:
            strong += n
    return total > 0 and (weighted >= (75 if ruled else PRINT_WEAK_CONFIDENCE) * total
                          or strong * 5 >= 3 * total)


def _guarded_votes(count: int, support: int, total: int, *, ruled: bool) -> bool:
    # Demand near-unanimity on response sheets. On long manuscripts allow
    # a few more difficult lines only with at least a dozen confident ones.
    percent = 90 if ruled else 60 if count >= 12 else 70
    return count >= 5 and total > 0 and 100 * support >= percent * total


def gate(doc: Document, image, signals: dict) -> bool:
    """The first test of automatic routing, before the page is read: the geometry gate (``heocr.handwriting_geometry``:
    stroke widths, baseline regularity, glyph-shape novelty) finds the page handwritten. Recorded in
    ``signals.hw_page_auto``. Confident mode defers the choice to the line readings."""
    if doc._hw_page_auto is not None and doc._hw_page_auto.config.mode == "confident":
        # A confident print reading can come entirely from printed prompts.
        # Decide after the handwriting reader has seen the detected lines.
        signals["hw_page_auto"] = {"gate": "confident"}
        return True
    try:
        # Only manuscript hypotheses in competing mode use geometry. Ruled
        # responses are judged on guide agreement and reading support.
        config = doc._hw_page_auto.config if doc._hw_page_auto is not None else None
        if config and config.mode == "competing" and config.segmenter == "ruled":
            score, threshold = None, 0.0
        else:
            score, threshold = _gate_score(image.convert("L"))
    except Exception:
        if "hw_page_detector_unavailable" not in doc.flags:
            doc.flags.append("hw_page_detector_unavailable")
        signals["hw_page_auto"] = {"gate": None, "handwritten": False}
        return False
    if doc._hw_page_auto is not None and doc._hw_page_auto.config.mode in ("guarded", "competing"):
        competing = doc._hw_page_auto.config.mode == "competing"
        ruled = doc._hw_page_auto.config.segmenter == "ruled"
        threshold = max(threshold, 1.75 if ruled else 2.0)
        if score is not None and not math.isfinite(score):
            score = None
        decision = {"gate": None if score is None else round(score, 3), "threshold": threshold,
                    "handwritten": False, "routed": False}
        signals["hw_page_auto"] = decision
        if competing:
            decision.pop("threshold")
        elif score is None or score < threshold:
            decision["veto"] = "geometry"
            return False
        try:
            if _contains_code(image.convert("L")):
                decision["veto"] = "code"
                return False
        except Exception:
            decision["veto"] = "code_check_unavailable"
            return False
        decision["handwritten"] = not competing
        return True
    handwritten = score is not None and score >= threshold
    signals["hw_page_auto"] = {"gate": None if score is None else round(score, 3), "handwritten": handwritten}
    return handwritten


def print_weak(page: Page, blocks) -> tuple[bool, float | None]:
    """The second test, after the print reading: it holds no text, leaves much of the page's ink outside every line
    it read (``ocr_short_for_ink``), or its Tesseract words average under ``PRINT_WEAK_CONFIDENCE``. Blocks read by
    the print line reader carry no Tesseract confidence and count only through the first two, but on a photo the page
    says what it was (``PRINT_SURE``)."""
    texts = [block for block in blocks if block.text and block.text.strip()]
    scored = [(len(block.text), (block.ocr or {}).get("mean_confidence")) for block in texts]
    scored = [(n, c) for n, c in scored if c is not None]
    confidence = sum(n * c for n, c in scored) / sum(n for n, _ in scored) if scored else page.signals.get(PRINT_SURE)
    weak = (not texts or "ocr_short_for_ink" in page.flags
            or (confidence is not None and confidence < PRINT_WEAK_CONFIDENCE))
    return weak, None if confidence is None else round(confidence, 1)


def _confidence_votes(reading: PageReading) -> tuple[int, int, int]:
    """Count confident lines and their share of bounded character evidence.

    A short fragment should carry less weight than a full response. Charge
    four characters even for skipped, empty or failed detections, and cap
    each line so a single overlong hallucination cannot dominate the page.
    """
    count = supported = 0
    total = 4 * reading.lines_detected
    for line in reading.lines:
        strong, length = _line_vote(line)
        total += length - 4
        if strong:
            count += 1
            supported += length
    return count, supported, total


def _notebook_support_percent(evidence, confident, read):
    # Faint ruling can leave difficult crops even when the writing itself
    # follows the guides. Accept a smaller character majority only if every
    # projected row was read and a majority of lines are confident.
    if (evidence["projection"] and evidence["blue_share"] >= .85
            and evidence["agreement"] >= .9 and evidence["score"] >= .9
            and read == evidence["ink_rows"] and confident >= 10 and 2 * confident > read):
        return 55
    return 60 if confident >= 12 else 70


def read_notebook(doc: Document, image, page: Page, scale: float, reader: HandwritingPageReader) -> bool:
    """Commit only a supported notebook reading. Otherwise leave print and worksheet routing intact."""
    if time_up(doc):
        return False
    from heocr.handwriting_notebook import NotebookSegmenter, notebook_lines

    metrics = doc._hw_diagnostics.get(page.index, {}) if doc._hw_diagnostics is not None else {}
    metrics.update(tried=1, confidence_min=.85, confident_min=5)
    lines = notebook_lines(image, metrics)
    if not lines:
        return False
    gray = image.convert("L")
    # Only the ordinary image-only route already checked codes in gate().
    if reader.config.reader_nc or page.page_class != "T5":
        try:
            if _contains_code(gray):
                metrics["code"] = 1
                return False
        except Exception:
            metrics["code_unavailable"] = 1
            return False
    reader._load()
    metrics.update(model_loaded=int(reader.reader is not None), load_error=reader.load_error)
    if reader.reader is None:
        if "handwriting_reader_unavailable" not in doc.flags:
            doc.flags.append("handwriting_reader_unavailable")
        return False
    # Share the model, never the page-specific guides or last reading.
    trial = replace(reader, config=replace(reader.config, rectify=False), segmenter=NotebookSegmenter(lines))
    status, readings = trial.read(doc, gray)
    metrics.update(read=len(readings), timeout=int(time_up(doc)))
    if not readings or time_up(doc) or trial.last.lines_unread_time:
        return False
    count, supported, total = _confidence_votes(trial.last)
    percent = _notebook_support_percent(metrics, count, len(readings))
    metrics.update(confident=count, support=supported / max(total, 1),
                   strong_projection=int(percent == 55), support_min=percent / 100)
    if count < metrics["confident_min"] or total <= 0 or 100 * supported < percent * total:
        return False
    page.flags.extend([status, "handwriting_notebook"])
    page.signals["hw_page_auto"] = {"gate": "notebook", "handwritten": True, "routed": True,
                                   "confident_lines": count, "confident_weight": supported, "total_weight": total}
    page.signals["handwriting_page"] = {"segmenter": "notebook", **trial.last.counts()}
    _append(doc, page, gray, scale, trial, readings)
    return True


def print_settles(page: Page, blocks, reader: "HandwritingPageReader") -> bool:
    """Whether ``reconsider`` keeps the print reading of ``page`` whatever ``reader`` would find on it: its tests that
    look at the print reading only, asked before the page is segmented to find its turn (``segmenter_turn``,
    ``quarter_check``), which costs far more than an ordinary page's reading."""
    mode = reader.config.mode
    if mode == "confident":
        return False
    weak, confidence = print_weak(page, blocks)
    if mode == "competing":
        from heocr.handwriting_compete import print_confidence, print_stands

        turned = "ocr_page_turned" in page.flags  # then it is judged in a turned view (``reader._hw_page_turn``)
        return print_stands(page, blocks, print_confidence(blocks, confidence, turned), turned)
    return not weak or mode == "guarded" and _guarded_print(page, blocks, ruled=reader.config.segmenter == "ruled")


def reconsider(doc: Document, image, scale: float, first: tuple[int, int, int], before: tuple[dict, list],
               chars_total: int, turned: int = 0) -> None:
    """Replace print only when the requested policy accepts a handwriting reading. ``turned``: the page ``image`` is
    already turned the way print read it (or ``segmenter_turn`` chose), so a turned print reading is no veto.

    Auto uses page geometry and weak print. Confident checks the count and
    share of confident lines, including failures in the denominator.
    """
    first_block, first_unread, first_page = first
    if len(doc.pages) != first_page + 1 or doc.pages[-1].route != "ocr" or time_up(doc):
        return
    printed = doc.pages[-1]
    weak, confidence = print_weak(printed, doc.blocks[first_block:])
    decision = {**printed.signals.get("hw_page_auto", {}), "print_weak": weak, "print_confidence": confidence}
    printed.signals["hw_page_auto"] = {**decision, "routed": False}
    reader: HandwritingPageReader = doc._hw_page_auto
    by_confidence = reader.config.mode == "confident"
    guarded = reader.config.mode == "guarded"
    ruled = reader.config.segmenter == "ruled"
    if guarded and (not weak or "ocr_page_turned" in printed.flags and not turned
                    or _guarded_print(printed, doc.blocks[first_block:], ruled=ruled)):
        printed.signals["hw_page_auto"]["veto"] = "print"
        return
    competing = reader.config.mode == "competing"
    if not weak and not (by_confidence or competing):
        return
    gray = image.convert("L")
    if competing:
        from heocr.handwriting_compete import compete

        try:
            winner = compete(doc, gray, reader, printed, doc.blocks[first_block:], decision, turned)
        except Exception:
            decision["veto"] = "competition_unavailable"
            winner = None
        if winner is None:
            printed.signals["hw_page_auto"].update(decision)
            return
        reader, status, readings = winner
        decision["handwritten"] = True
    else:
        status, readings = reader.read(doc, gray)
    if reader.rectification:
        printed.signals["hw_page_rectification"] = reader.rectification
    if not readings:
        printed.flags.append(status)
        if reader.last is not None:
            printed.signals["handwriting_page"] = {"segmenter": reader.config.segmenter, **reader.last.counts()}
        return
    if by_confidence or guarded:
        confident, supported, total = _confidence_votes(reader.last)
        decision.update(confident_lines=confident, confident_weight=supported, total_weight=total)
        printed.signals["hw_page_auto"].update(decision)
        enough = (_guarded_votes(confident, supported, total, ruled=ruled) if guarded
                  else confident >= 3 and 10 * supported >= 7 * total)
        if time_up(doc) or reader.last.lines_unread_time or not enough:
            if guarded:
                printed.signals["hw_page_auto"]["veto"] = "line_confidence"
            printed.flags.append("handwriting_page_uncertain")
            return
    _keep_handwriting(doc, printed, gray, scale, first, before, chars_total, decision, reader, status, readings)


def _keep_handwriting(doc, printed, gray, scale, first, before, chars_total, decision, reader, status, readings):
    first_block, first_unread, first_page = first
    del doc.blocks[first_block:]
    # a number or a tick in a box that print could not read stays reported: the handwriting reader does not read those
    doc.unread[first_unread:] = [entry for entry in doc.unread[first_unread:]
                                 if entry.reason in ("digit_boxes_unsure", "checkbox_state_unsure")]
    del doc.pages[first_page:]
    signals, flags = before
    page = Page(printed.index, printed.width, printed.height, printed.page_class, "ocr", signals,
                {"chars_total": chars_total}, flags + [status])
    page.signals["hw_page_auto"] = {**decision, "routed": True}
    if reader.rectification:
        page.signals["hw_page_rectification"] = reader.rectification
    if reader.last is not None:
        page.signals["handwriting_page"] = {"segmenter": reader.config.segmenter, **reader.last.counts()}
    _append(doc, page, gray, scale, reader, readings)


def with_page_reader(doc: Document, reader: "HandwritingPageReader", function, *args):
    """Run ``gate`` or ``reconsider`` with ``reader`` as the document's page-level reader."""
    saved = doc._hw_page_auto
    doc._hw_page_auto = reader
    try:
        return function(doc, *args)
    finally:
        doc._hw_page_auto = saved


def reconsider_manuscript(doc: Document, image, scale: float, first, before, chars_total: int, decision: dict,
                          turned: int = 0) -> None:
    """The default manuscript route (``doc._hw_manuscript``): after the ordinary reading and any notebook reading, a page
    the gate found handwritten is read again when the guarded rules accept it. Its decision is recorded in
    ``signals.hw_page_manuscript``; ``signals.hw_page_auto`` keeps the notebook route's decision unless this one routed."""
    if len(doc.pages) != first[2] + 1 or doc.pages[-1].route != "ocr" or doc.pages[-1].signals.get("hw_page_auto", {}).get("routed"):
        return
    kept = doc.pages[-1].signals.get("hw_page_auto")
    doc.pages[-1].signals["hw_page_auto"] = decision
    with_page_reader(doc, doc._hw_manuscript, reconsider, image, scale, first, before, chars_total,
                     *((turned,) if turned else ()))
    page = doc.pages[-1]
    if not page.signals.get("hw_page_auto", {}).get("routed"):
        page.signals["hw_page_manuscript"] = page.signals.pop("hw_page_auto", decision)
        if kept is not None:
            page.signals["hw_page_auto"] = kept


def _retry_enough(confident: int, support: int, total: int) -> bool:
    return confident >= 12 and total > 0 and 100 * support >= 70 * total


def _retry_reason(page: Page, blocks, geometry) -> str | None:
    """Only weak scored print or a single empty row can lose a second decision."""
    auto = page.signals.get("hw_page_auto", {})
    manuscript = page.signals.get("hw_page_manuscript", auto)
    if geometry is None or auto.get("veto") in ("code", "code_check_unavailable"):
        return None
    tables = [b for b in blocks if b.kind == "table" or b.cells]
    if tables:
        if (geometry >= 2 and len(tables) == 1 and len(tables[0].cells or ()) == 1
                and "ocr_found_no_text" in page.flags and not any((b.text or "").strip() for b in blocks)
                and not any(c.text.strip() for c in tables[0].cells[0])):
            return "empty_row"
        return None
    if any(d.get("veto") in ("code", "code_check_unavailable", "print") for d in (auto, manuscript)):
        return None
    # print_settles() can protect a reading before the geometry gate prevents
    # reconsider() from writing a print veto to the page signals.
    if _guarded_print(page, blocks, ruled=False):
        return None
    confidence = manuscript.get("print_confidence", auto.get("print_confidence"))
    if "print_confidence" not in manuscript and "print_confidence" not in auto:
        _, confidence = print_weak(page, blocks)
    return "weak_print" if confidence is not None and confidence < PRINT_WEAK_CONFIDENCE else None


def _response_ink(image) -> bool:
    """On sheets vetoed before line OCR, look for ink just above repeated response guides."""
    try:
        from heocr.handwriting_ruled import RuledSegmenter

        # Bound the work even on large photos. Exclude the guide itself and
        # the printed prompt above the answer band.
        gray = image.convert("L")
        gray.thumbnail((1000, 1400))
        segmenter = RuledSegmenter()
        lines = segmenter.segment(gray)
        if len(lines) < 5:
            return False
        marked = 0
        for line in lines:
            crop = segmenter.crop(gray, line)
            if crop is None or crop.height < 8:
                continue
            strip = crop.crop((0, crop.height // 4, crop.width, crop.height // 2))
            ink = sum(strip.histogram()[:160]) / (strip.width * strip.height)
            if .01 < ink < .35:
                marked += 1
                if marked >= 3:
                    return True
    except Exception:
        # The optional response detector must not affect the print reading.
        return False
    return False


def _notice(doc, page, blocks, image, geometry, votes):
    auto = page.signals.get("hw_page_auto", {})
    scores = auto.get("scores", {})
    responses = max(scores.get("forced", 0), scores.get("rectified", 0)) >= .7
    if (not responses and not any(b.kind == "table" or b.cells for b in blocks)
            and (auto.get("veto") == "code" or auto.get("veto") == "print" and auto.get("print_weak"))):
        responses = _response_ink(image)
    count, support, total = votes
    manuscript = (count >= 5 and total > 0 and support * 10 >= 4 * total
                  or geometry is not None and geometry >= 2 and count >= 3)
    if not (responses or manuscript):
        return
    option = "ruled" if responses else "kraken-own and a pinned segmenter"
    doc.unread.append(Unread(scope="page", page=page.index, reason="handwriting_page_uncertain",
                             detail="Possible handwriting was left out. To read this page as handwriting, "
                                    f"use --hw-page-mode force with --hw-page-path {option}."))
    page.coverage["status"] = "partial"


def retry_manuscript(doc, image, upright, scale, first, before, chars_total, initial_gate, last_gate):
    """A final trial on the original image, as in force mode. No print or code veto is relaxed."""
    start, _, prior = first
    if time_up(doc) or len(doc.pages) != prior + 1:
        return
    page = doc.pages[-1]
    auto = page.signals.get("hw_page_auto", {})
    if (page.page_class != "T5" or page.route != "ocr" or "form_registration" in page.signals
            or auto.get("routed") or doc._hw_manuscript.config.reader_nc):
        return
    blocks = doc.blocks[start:]
    geometry = max((g["gate"] for g in (initial_gate, last_gate) if g.get("gate") is not None), default=None)
    reason = _retry_reason(page, blocks, geometry)
    previous = page.signals.get("hw_page_manuscript", {})
    votes = tuple(previous.get(key, 0) for key in ("confident_lines", "confident_weight", "total_weight"))
    # A full manuscript trial in this same view already failed a weaker
    # confidence requirement. It cannot pass the retry.
    tried = (previous if image is upright else initial_gate).get("veto") == "line_confidence"
    if (reason and not tried and not any(g.get("veto") in ("code", "code_check_unavailable")
                                         for g in (initial_gate, last_gate))):
        reader = doc._hw_manuscript
        gray = image.convert("L")
        # This is the final attempt. Never cache a deliberately shortened
        # reading for the ordinary routes or for another page.
        status, readings = reader._read(doc, gray, retry=True)
        if reader.last is not None:
            votes = _confidence_votes(reader.last)
        if (readings and not time_up(doc) and not reader.last.lines_unread_time and _retry_enough(*votes)):
            decision = dict(gate=geometry, handwritten=True, retry=reason, confident_lines=votes[0],
                            confident_weight=votes[1], total_weight=votes[2])
            _keep_handwriting(doc, page, gray, scale, first, before, chars_total, decision, reader, status, readings)
            return
    if not time_up(doc):
        _notice(doc, page, blocks, upright, geometry, votes)
