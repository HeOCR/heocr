"""CPU recognition for already segmented Hebrew print lines."""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

from heocr.models import pin_sha256

SCHEMA = "heocr.crnn.line.v1"
HEIGHT = 32          # the default and the first models' input height
HEIGHTS = (32, 48)   # input heights a model may declare (its ONNX input shape)
STRIDE = 4
MAX_WIDTH = 2048
CROP_MARGIN_X = 0.15  # of the line's height, added at both ends of Tesseract's tight box (it can clip end glyphs)
CROP_MARGIN_Y = 0.05  # and above and below it (less: neighbouring lines' ascenders and descenders)
BATCH_LINES = 16      # lines read in one run by a model with a dynamic batch axis
BATCH_SPREAD = 1.15   # the widest line of a run is at most this many times the narrowest (padding stays small)


def line_box(image, bbox, scale: float, margin_x: float = 0.0, margin_y: float = 0.0) -> tuple[int, int, int, int]:
    """Convert a working-raster box from points to clipped pixel bounds, grown by shares of its height."""
    x0, y0, x1, y1 = bbox
    full = x1 > x0 and y1 > y0   # an empty box stays empty
    grow_x, grow_y = (margin_x * (y1 - y0), margin_y * (y1 - y0)) if full else (0.0, 0.0)
    return (
        max(0, math.floor((x0 - grow_x) * scale)),
        max(0, math.floor((y0 - grow_y) * scale)),
        min(image.width, math.ceil((x1 + grow_x) * scale)),
        min(image.height, math.ceil((y1 + grow_y) * scale)),
    )


def input_width(width: int, height: int, target: int = HEIGHT) -> int:
    proportional = (width * target + height - 1) // height
    return min(MAX_WIDTH, max(STRIDE, ((proportional + STRIDE - 1) // STRIDE) * STRIDE))


_ZERO_IN_WORD = re.compile(r"(?<=[א-ת])0(?=[א-ת])")
_FIGURE = re.compile(r"\d(?:[\d.,:/]*\d)?")
_CONTROLS = "\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
NUMBER_FLAG = "number_readers_differ"
NIQQUD_LINE = 3  # marks in Tesseract's line: fewer are specks, and the line counts as printed without niqqud


def samekh_in_words(text: str) -> str:
    """A zero between two Hebrew letters is a samekh: no Hebrew word holds one, and in small print the two look alike."""
    return _ZERO_IN_WORD.sub("ס", text)


def unwritable(text: str, alphabet) -> bool:
    """Whether a line holds print the model has no character for: niqqud, or a letter outside its alphabet."""
    missing = [c for c in text if c not in alphabet and not c.isspace() and c not in _CONTROLS]
    marks = sum(unicodedata.category(c) == "Mn" for c in missing)
    return marks >= NIQQUD_LINE or any(c.isalpha() for c in missing)


def figures_differ(first: str, second: str) -> bool:
    """Whether two readings of a line hold different figures, in whatever order."""
    return Counter(_FIGURE.findall(first)) != Counter(_FIGURE.findall(second))


def number_readers_differ(doc, page: int, bbox, first: str, second: str) -> None:
    """Report a line whose two readings hold different figures. The text keeps the model's; the entry gives both."""
    from heocr.contract import Unread

    doc.unread.append(Unread(scope="part_line", reason=NUMBER_FLAG, page=page, bbox=list(bbox),
                             readings=[{"model": "tesseract", "text": first}, {"model": "crnn", "text": second}]))


def ctc_characters(tokens, alphabet: tuple[str, ...]) -> str:
    """Collapse adjacent repeats before removing CTC's blank (class zero)."""
    letters = []
    previous = 0
    for token in tokens:
        if token and token != previous:
            letters.append(alphabet[token - 1])
        previous = token
    return "".join(letters)


class CrnnReader:
    """A local SHA-256-pinned CRNN model with a dynamic-width, batch-one interface."""

    def __init__(self, model, sha256: str):
        expected = pin_sha256(sha256)
        if expected is None:
            raise ValueError("CRNN needs a 64-character model SHA-256")
        data = Path(model).read_bytes()
        self.sha256 = hashlib.sha256(data).hexdigest()
        if self.sha256 != expected:
            raise ValueError("CRNN model SHA-256 mismatch")
        try:
            import numpy as np
            import onnxruntime as ort
            from bidi.algorithm import get_display
        except ImportError as exc:
            raise ValueError("CRNN needs the optional heocr[crnn] dependencies") from exc

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        try:
            self._session = ort.InferenceSession(data, sess_options=options, providers=["CPUExecutionProvider"])
        except Exception as exc:
            # ORT exposes different exception classes for invalid model formats and graphs.
            raise ValueError("Cannot load the supplied CRNN ONNX model") from exc
        metadata = self._session.get_modelmeta().custom_metadata_map
        alphabet = json.loads(metadata.get("heocr.crnn.alphabet", "null"))
        if (metadata.get("heocr.crnn.schema") != SCHEMA or not isinstance(alphabet, list)
                or not alphabet or any(not isinstance(char, str) or len(char) != 1 for char in alphabet)
                or len(set(alphabet)) != len(alphabet)):
            raise ValueError("CRNN ONNX model has invalid line-reader metadata")
        inputs, outputs = self._session.get_inputs(), self._session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("CRNN ONNX model needs one image input and one logits output")
        image, logits = inputs[0], outputs[0]
        # The batch axis is either fixed to 1 or dynamic on both the image and the logits (a model that declares
        # it can read many lines of a page in one run; ``recognize_many`` uses that, ``recognize`` never needs it).
        batch_in, batch_out = image.shape[0] if len(image.shape) == 4 else None, logits.shape[0] if len(logits.shape) == 3 else None
        fixed, dynamic = (batch_in == 1 and batch_out == 1), (not isinstance(batch_in, int) and not isinstance(batch_out, int))
        if (image.type != "tensor(float)" or logits.type != "tensor(float)"
                or len(image.shape) != 4 or not (fixed or dynamic) or image.shape[1] != 1 or image.shape[2] not in HEIGHTS
                or isinstance(image.shape[3], int) or len(logits.shape) != 3
                or isinstance(logits.shape[1], int)
                or logits.shape[2] != len(alphabet) + 1):
            raise ValueError("CRNN ONNX model has incompatible image or logits dimensions")
        declared = metadata.get("heocr.crnn.height")
        if declared is not None and declared != str(image.shape[2]):
            raise ValueError("CRNN ONNX model metadata height differs from its input height")
        self.height = image.shape[2]
        self.batchable = dynamic
        # A model may declare the lowest mean confidence at which it trusts a line: the optional metadata
        # ``heocr.crnn.min_confidence``, a number in (0, 1]. Without it nothing is gated.
        gate = metadata.get("heocr.crnn.min_confidence")
        self.min_confidence = None
        if gate is not None:
            try:
                self.min_confidence = float(gate)
            except ValueError:
                pass
            if self.min_confidence is None or not 0 < self.min_confidence <= 1:
                raise ValueError("CRNN ONNX model has an invalid minimum-confidence metadata value")
        self.alphabet = tuple(alphabet)
        self._input, self._output = image.name, logits.name
        self._np = np
        self._get_display = get_display
        self.version = f"onnxruntime {ort.__version__}"

    def recognize(self, crop) -> str | None:
        """The line's text in logical order, or None when the model declares a minimum confidence and
        the line falls below it (a CRNN writes text for rules and specks; the caller keeps Tesseract's)."""
        return self.recognize_many([crop])[0]

    def _tensor(self, crop):
        from PIL import Image

        width = input_width(*crop.size, self.height)
        image = crop.convert("L").resize((width, self.height), Image.Resampling.BILINEAR)
        return width, (1.0 - self._np.asarray(image, dtype=self._np.float32) / 255.0)

    def _text(self, frames) -> str | None:
        tokens = frames.argmax(axis=-1)
        if self.min_confidence is not None:
            # Mean best-class probability over the frames that emit a character; a line that emits none is empty.
            best = self._np.exp(frames - frames.max(axis=-1, keepdims=True))
            best = (best.max(axis=-1) / best.sum(axis=-1))[tokens != 0]
            if best.size and float(best.mean()) < self.min_confidence:
                return None
        return samekh_in_words(self._get_display(ctc_characters(tokens, self.alphabet), base_dir="R"))

    def recognize_many(self, crops) -> list[str | None]:
        """Read many line crops; one result per crop, as ``recognize`` gives for one.

        A model with a dynamic batch axis reads lines of nearly the same width together (sorted by width, at most
        ``BATCH_LINES`` per run, the widest at most ``BATCH_SPREAD`` times the narrowest, the shorter ones padded
        with blank paper at the end); any other model reads one line per run."""
        tensors = [self._tensor(crop) for crop in crops]
        results: list[str | None] = [None] * len(tensors)
        order = sorted(range(len(tensors)), key=lambda i: tensors[i][0])
        groups, current = [], []
        for i in order:
            if current and (len(current) >= (BATCH_LINES if self.batchable else 1)
                            or tensors[i][0] > BATCH_SPREAD * tensors[current[0]][0]):
                groups.append(current)
                current = []
            current.append(i)
        if current:
            groups.append(current)
        for group in groups:
            widest = max(tensors[i][0] for i in group)
            batch = self._np.zeros((len(group), 1, self.height, widest), dtype=self._np.float32)
            for row, i in enumerate(group):
                batch[row, 0, :, :tensors[i][0]] = tensors[i][1]
            try:
                logits, = self._session.run([self._output], {self._input: batch})
            except Exception as exc:
                raise ValueError("CRNN ONNX line inference failed") from exc
            if logits.shape != (len(group), widest // STRIDE, len(self.alphabet) + 1):
                raise ValueError("CRNN ONNX model returned incompatible line logits")
            for row, i in enumerate(group):
                results[i] = self._text(logits[row, :tensors[i][0] // STRIDE])
        return results


def read_page_lines(doc, blocks, image, scale: float) -> int:
    """Read the existing prose boxes in order. Return the change in character count."""
    from heocr.contract import time_up
    from heocr.textflags import text_flags

    reader = doc._crnn
    difference = 0
    work = []                                   # (block, boxes) of the blocks that can be read
    for block in blocks:
        if not block.lines or block.source != "ocr" or block.kind != "text":
            continue
        boxes = [line_box(image, line.bbox, scale, CROP_MARGIN_X, CROP_MARGIN_Y) for line in block.lines]
        if time_up(doc) or any(x0 >= x1 or y0 >= y1 for x0, y0, x1, y1 in boxes):
            block.flags.append("crnn_line_read_skipped")
            continue
        work.append((block, boxes))
    everything = reader.recognize_many([image.crop(box) for _, boxes in work for box in boxes])   # one pass over the page's lines
    position = 0
    for block, boxes in work:
        readings = everything[position:position + len(boxes)]
        position += len(boxes)
        original = block.text
        kept = [reading is not None and unwritable(line.text, reader.alphabet)
                for line, reading in zip(block.lines, readings, strict=True)]
        doubtful = any(reading is None for reading in readings)
        if any(kept):  # Tesseract's line stays: the model has no character for what is printed there
            block.flags.append("crnn_characters_missing")
            readings = [None if keep else reading for keep, reading in zip(kept, readings, strict=True)]
        if all(reading is None for reading in readings):
            if doubtful:
                block.flags.append("crnn_low_confidence")
            continue
        for line, reading in zip(block.lines, readings, strict=True):
            if reading is not None:
                if figures_differ(line.text, reading):
                    number_readers_differ(doc, block.page, line.bbox, line.text, reading)
                    if NUMBER_FLAG not in block.flags:
                        block.flags.append(NUMBER_FLAG)
                line.text = reading
        block.text = "\n".join(line.text for line in block.lines)
        difference += sum(not c.isspace() for c in block.text) - sum(not c.isspace() for c in original)
        stale = set(text_flags(original)) | {"numbers_from_second_reading", "latin_from_second_reading"}
        block.flags[:] = [flag for flag in block.flags if flag not in stale] + text_flags(block.text)
        if doubtful:
            block.flags.append("crnn_low_confidence_lines")
        if any(reading is not None and not reading.strip() for reading in readings):
            block.flags.append("crnn_empty_line")
        found = block.ocr or {}
        block.ocr = {"engine": "crnn", "layout_engine": "tesseract", "dpi": round(scale * 72, 1),
                     "model_sha256": reader.sha256, "status": "unverified"}
        if found.get("mean_confidence") is not None:  # of the reading whose lines these are; whether the page stands is judged by it
            block.ocr |= {"layout_words": found.get("words", 0), "layout_confidence": found["mean_confidence"]}
        block.tool = reader.version
        block.checks = None
    return difference


def reread_lines(doc, image, lines) -> list[str] | None:
    """Read OCR lines (boxes in pixels of ``image``) with the CRNN; None when any line cannot be read.

    Used for table cells, where Tesseract found the lines. A line Tesseract read as blank stays blank (a CRNN
    invents text for rules and specks), a line below the model's minimum confidence or with print the model has no
    character for keeps Tesseract's text,
    and a group where the CRNN read no line, a line whose box is empty, or an expired time limit leaves the
    whole group to Tesseract.
    """
    from heocr.contract import time_up

    reader = doc._crnn
    boxes = []
    for line in lines:
        box = line_box(image, line.bbox, 1.0, CROP_MARGIN_X, CROP_MARGIN_Y)
        if box[0] >= box[2] or box[1] >= box[3] or time_up(doc):
            return None
        boxes.append(box)
    to_read = [k for k, line in enumerate(lines) if line.text.strip()]
    found = dict(zip(to_read, reader.recognize_many([image.crop(boxes[k]) for k in to_read])))
    readings = []
    read_any = False
    for k, line in enumerate(lines):
        reading = found[k] if k in found else ""
        if reading is not None and unwritable(line.text, reader.alphabet):
            reading = None
        readings.append(line.text if reading is None else reading)
        read_any = read_any or (reading is not None and bool(line.text.strip()))
    return readings if read_any or not any(line.text.strip() for line in lines) else None
