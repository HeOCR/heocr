"""CPU recognition for already segmented Hebrew print lines."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import NamedTuple

from heocr.models import pin_sha256
from heocr.ocr.bidi import logical_with_order

SCHEMA = "heocr.crnn.line.v1"
HEIGHT = 32          # the default and the first models' input height
HEIGHTS = (32, 48)   # input heights a model may declare (its ONNX input shape)
STRIDE = 4
MAX_WIDTH = 2048
CROP_MARGIN_X = 0.15  # of the line's height, added at both ends of Tesseract's tight box (it can clip end glyphs)
CROP_MARGIN_Y = 0.05  # and above and below it (less: neighbouring lines' ascenders and descenders)
BATCH_LINES = 16      # lines read in one run by a model with a dynamic batch axis
ALTERNATIVE_MARGIN = 94  # try a second word when its weakest frame margin is below this many points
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


def ctc_characters(tokens, alphabet: tuple[str, ...]) -> str:
    """Collapse adjacent repeats before removing CTC's blank (class zero)."""
    letters = []
    previous = 0
    for token in tokens:
        if token and token != previous:
            letters.append(alphabet[token - 1])
        previous = token
    return "".join(letters)


class LineReading(NamedTuple):
    text: str
    words: list[dict]


def _second_word(probabilities, choices, alphabet, visual, left, right, text, start, end):
    """Find a distinct word with a small top-two Viterbi beam in its frame span."""
    paths = {((), 0): 0.0}
    for frame, candidates in zip(probabilities, choices, strict=True):
        following = {}
        for (prefix, previous), score in paths.items():
            for token in candidates:
                token = int(token)
                if not frame[token]:
                    continue
                emitted = prefix + (token,) if token and token != previous else prefix
                key = emitted, token
                candidate = score + math.log(frame[token])
                following[key] = max(following.get(key, -math.inf), candidate)
        paths = dict(sorted(following.items(), key=lambda item: -item[1])[:4])
    for prefix, _ in paths:
        candidate = "".join(alphabet[token - 1] for token in prefix)
        alternate, _ = logical_with_order(visual[:left] + candidate + visual[right:])
        suffix = len(text) - end
        word = alternate[start:len(alternate) - suffix]
        if (alternate.startswith(text[:start]) and alternate.endswith(text[end:])
                and len(alternate) >= start + suffix and word and not any(ch.isspace() for ch in word)
                and word != text[start:end]):
            return word
    return None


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

    def _text(self, frames, *, word_confidence=False, alternatives=True) -> str | LineReading | None:
        np = self._np
        tokens = frames.argmax(axis=-1)
        if self.min_confidence is None and not word_confidence:
            return self._logical(ctc_characters(tokens, self.alphabet))[0]
        probabilities = np.exp(frames - frames.max(axis=-1, keepdims=True))
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        if self.min_confidence is not None:
            best = probabilities.max(axis=-1)[tokens != 0]
            if best.size and float(best.mean()) < self.min_confidence:
                return None
        visual = ctc_characters(tokens, self.alphabet)
        if not word_confidence:
            return self._logical(visual)[0]
        text, order = self._logical(visual)
        if not order:
            return LineReading(text, [])
        # There is one emitted code point per nonblank run. Score its strongest
        # frame, and compare against the runner-up in that same frame.
        changes = np.flatnonzero(np.r_[True, tokens[1:] != tokens[:-1], True])
        spans = [(a, b) for a, b in zip(changes[:-1], changes[1:]) if tokens[a]]
        peaks = np.array([a + probabilities[a:b, tokens[a]].argmax() for a, b in spans])
        winners = probabilities[peaks, tokens[peaks]]
        runner_up = np.partition(probabilities[peaks], -2, axis=-1)[:, -2]
        scores = (winners, winners - runner_up, probabilities[peaks, 0])
        words = []
        for match in re.finditer(r"\S+", text):
            start, end = match.span()
            indices = order[start:end]
            sure, margin, blank = ([round(100 * float(values[i]), 4) for i in indices] for values in scores)
            word = {"text": match[0], "start": start, "end": end, "confidence": min(sure),
                    "letter_confidences": sure, "letter_margins": margin, "letter_blank_confidences": blank}
            left, right = min(indices), max(indices) + 1
            if alternatives and min(margin) < ALTERNATIVE_MARGIN and right - left == len(indices):
                first, last = spans[left][0], spans[right - 1][1]
                if last - first <= 96:
                    window = probabilities[first:last]
                    chosen = tokens[first:last]
                    competitors = window.copy()
                    competitors[np.arange(len(chosen)), chosen] = -1
                    choices = zip(chosen, competitors.argmax(axis=-1), strict=True)
                    alternative = _second_word(window, choices, self.alphabet, visual, left, right, text, start, end)
                    if alternative:
                        word["alternative"] = alternative
            words.append(word)
        return LineReading(text, words)

    @staticmethod
    def _logical(visual: str) -> tuple[str, list[int]]:
        """Reading order and the visual CTC index of each character."""
        return logical_with_order(visual)

    def recognize_many(self, crops, *, word_confidence=False, alternatives=True):
        """Read lines as text, or return LineReading objects when scores are requested.

        Dynamic batches group at most BATCH_LINES crops of similar widths and
        keep scores inside each crop's unpadded frames.
        """
        tensors = [self._tensor(crop) for crop in crops]
        results: list[str | LineReading | None] = [None] * len(tensors)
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
                results[i] = self._text(logits[row, :tensors[i][0] // STRIDE],
                                        word_confidence=word_confidence, alternatives=alternatives)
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
    options = {"word_confidence": True} if doc.options.get("crnn", {}).get("word_confidence") else {}
    everything = reader.recognize_many([image.crop(box) for _, boxes in work for box in boxes], **options)
    position = 0
    for block, boxes in work:
        readings = everything[position:position + len(boxes)]
        position += len(boxes)
        original = block.text
        if all(reading is None for reading in readings):
            block.flags.append("crnn_low_confidence")
            continue
        for line, reading in zip(block.lines, readings, strict=True):
            if isinstance(reading, LineReading):
                line.text, line.words = reading
                line._word_source = line.text
            elif reading is not None:
                line.text = reading
        block.text = "\n".join(line.text for line in block.lines)
        difference += sum(not c.isspace() for c in block.text) - sum(not c.isspace() for c in original)
        stale = set(text_flags(original)) | {"numbers_from_second_reading", "latin_from_second_reading"}
        block.flags[:] = [flag for flag in block.flags if flag not in stale] + text_flags(block.text)
        if any(reading is None for reading in readings):
            block.flags.append("crnn_low_confidence_lines")
        if any(reading is not None and not line.text.strip() for line, reading in zip(block.lines, readings, strict=True)):
            block.flags.append("crnn_empty_line")
        block.ocr = {"engine": "crnn", "layout_engine": "tesseract", "dpi": round(scale * 72, 1),
                     "model_sha256": reader.sha256, "status": "unverified"}
        block.tool = reader.version
        block.checks = None
    return difference


def reread_lines(doc, image, lines) -> list[str] | None:
    """Read OCR lines (boxes in pixels of ``image``) with the CRNN; None when any line cannot be read.

    Used for table cells, where Tesseract found the lines. A line Tesseract read as blank stays blank (a CRNN
    invents text for rules and specks), a line below the model's minimum confidence keeps Tesseract's text,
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
        readings.append(line.text if reading is None else reading)
        read_any = read_any or (reading is not None and bool(line.text.strip()))
    return readings if read_any or not any(line.text.strip() for line in lines) else None
