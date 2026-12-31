"""Opt-in, offline handwriting personalization for already cut, corrected lines.

Nothing is installed globally. Compare the held lines before choosing to keep
the update. Use a new standard reader to leave the collection.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
from math import sqrt
import os
from pathlib import Path
from typing import Iterable, Literal

import numpy as np
from PIL import Image

from .images import frame_count
from .models import HANDWRITING_READER, bundled_dir, locate
from .ocr import _handwriting_fit
from .ocr.bidi import display
from .ocr.handwriting_lines import ALPHABET_SHA256, PRIORS_SHA256
from .ocr.handwriting_reader import HandwritingLineReader, STRIDE, line_pixels

_DEFAULT = HANDWRITING_READER.public_id
_LOCAL = {
    "heocr-reader-handwriting-v1.4": "8cc46e527735330b49ecd077235fa64080e9d6f4cd039c26c8a466969f3e9d9f",
    "heocr-reader-handwriting-experimental-v0.1": "e4295bce05208708bb98279e9e77ca12dcc508d9e14b8505511e834b36d30c8a",
}
_LOCAL_PRIORS = "5d68e8035eed29985d57ce0ee7a6382851083e25cd6a689ac648f0cfabd2e4cc"
_FEATURE = "/norm/LayerNormalization_output_0"
_SHAPE = (513, 55)
_MAGIC = b"HeOCR-hand\x01"


def suggest_lines(readings: Iterable[str], *, limit: int = 5, offered: Iterable[int] = ()) -> tuple[int, ...]:
    """Suggest input indices for a short correction session on one hand.

    Pass the original OCR strings in page order. Already offered indices count
    toward coverage and cannot be picked again. A character counts once per
    line. Favour new characters, then less frequent ones, then earlier lines.
    This can favour longer lines and does not estimate typing effort.
    """
    if isinstance(readings, (str, bytes)):
        raise TypeError("Expected a collection of line readings")
    if type(limit) is not int or limit < 0:
        raise ValueError("Expected a nonnegative integer limit")
    letters = []
    for text in readings:
        if not isinstance(text, str):
            raise TypeError("Each reading must be a string")
        letters.append(sorted({c for c in text if not c.isspace()}))

    seen = set()
    counts = Counter()
    for i in offered:
        if type(i) is not int or not 0 <= i < len(letters):
            raise ValueError("Offered index outside the line readings")
        if i not in seen:
            counts.update(letters[i])
            seen.add(i)

    def priority(i):
        new = sum(counts[c] == 0 for c in letters[i])
        variety = sum(1 / sqrt(1 + counts[c]) for c in letters[i])
        return new, variety

    remaining = [i for i in range(len(letters)) if i not in seen]
    result = []
    for _ in range(min(limit, len(remaining))):
        best = max(remaining, key=priority)  # first in page order wins a tie
        result.append(best)
        remaining.remove(best)
        counts.update(letters[best])
    return tuple(result)


@dataclass(frozen=True)
class Correction:
    """One single-frame line, its exact logical text and optionally its source page."""
    image: Image.Image
    text: str
    page: str | None = None


@dataclass(frozen=True)
class Comparison:
    """Indices refer to the input order, starting at zero. Errors are edit counts."""
    verdict: Literal["insufficient", "standard", "tie", "personal"]
    taught: tuple[int, ...] = ()
    held: tuple[int, ...] = ()
    standard_errors: int | None = None
    personal_errors: int | None = None
    characters: int = 0
    worse: tuple[int, ...] = ()
    doubtful: tuple[int, ...] = ()
    warnings: tuple[str, ...] = ()
    update: bytes | None = field(default=None, repr=False)

    def save(self, path: str | Path) -> None:
        """Write one new private file only after a strict win. Never overwrite a reader."""
        if self.update is None:
            raise ValueError("No winning update to save")
        with open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
            stream.write(self.update)


def _files(name, directory):
    if name == _DEFAULT:
        model = locate(HANDWRITING_READER) if directory is None else Path(directory) / (name + ".onnx")
        return model, bundled_dir(), HANDWRITING_READER.sha256, PRIORS_SHA256
    if name not in _LOCAL or directory is None:
        raise ValueError("Expected the bundled reader or a supported reader with its local model directory")
    return Path(directory) / (name + ".onnx"), Path(directory), _LOCAL[name], _LOCAL_PRIORS


def _expose_features(model: bytes, pin: str) -> bytes:
    # Only these hash-pinned ONNX exports. Their GraphProto already declares the
    # projection input as a ValueInfoProto. Change its tag from value_info (13)
    # to output (12), both length-delimited. No reserialization or new dependency.
    if hashlib.sha256(model).hexdigest() != pin:
        raise ValueError("Unexpected handwriting reader hash")
    marker = b'\x6a\x46\x0a\x21' + _FEATURE.encode("ascii")
    if model.count(marker) != 1:
        raise ValueError("Reader does not expose the expected projection input")
    return model.replace(marker, b'\x62' + marker[1:])


class _Personal(HandwritingLineReader):
    change = None

    def expose(self, model, pin):
        from ._onnx import runtime

        ort = runtime()
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(_expose_features(model.read_bytes(), pin),
                                            sess_options=options, providers=["CPUExecutionProvider"])

    def features(self, pixels):
        scores, hidden = self.session.run(["logprobs", _FEATURE], {"pixels": pixels})
        frames = pixels.shape[-1] // STRIDE
        if scores.shape != (1, frames, _SHAPE[1]) or hidden.shape != (1, frames, _SHAPE[0] - 1):
            raise ValueError("Unexpected handwriting projection shape")
        return scores[0], hidden[0]

    def logprobs(self, pixels):
        scores, hidden = self.features(pixels)
        return _handwriting_fit.adjusted(scores, hidden, self.change)


def _reader(files, personal):
    model, data, pin, prior = files
    cls = _Personal if personal else HandwritingLineReader
    obj = cls(model, data / "heocr_lines_handwriting.alphabet.json",
              data / "heocr_lines_handwriting.priors.json.gz", model_sha256=pin,
              alphabet_sha256=ALPHABET_SHA256, priors_sha256=prior)
    if personal:
        obj.expose(model, pin)
    return obj


def _pack(change, pin):
    body = _MAGIC + bytes.fromhex(pin) + change.astype("<f4").tobytes()
    return body + hashlib.sha256(body).digest()


def _unpack(path, pin):
    header = _MAGIC + bytes.fromhex(pin)
    size = len(header) + 4 * _SHAPE[0] * _SHAPE[1] + 32
    with Path(path).open("rb") as stream:
        data = stream.read(size + 1)
    if len(data) != size or not data.startswith(header) or hashlib.sha256(data[:-32]).digest() != data[-32:]:
        raise ValueError("Invalid update or wrong handwriting reader")
    change = np.frombuffer(data[len(header):-32], dtype="<f4").reshape(_SHAPE)
    if not np.isfinite(change).all() or np.abs(change).max() > 10:
        raise ValueError("Invalid handwriting coefficients")
    return change


def open_reader(reader: str = _DEFAULT, *, update: str | Path | None = None,
                model_dir: str | Path | None = None) -> HandwritingLineReader:
    """Open a fresh line reader. Omit update to use the unmodified standard reader."""
    files = _files(reader, model_dir)
    if update is None:
        return _reader(files, False)
    change = _unpack(update, files[2])
    result = _reader(files, True)
    result.change = change
    return result


def _distance(a, b):
    row = list(range(len(b) + 1))
    for i, c in enumerate(a):
        nxt = [i + 1]
        for j, d in enumerate(b):
            nxt.append(min(row[j + 1] + 1, nxt[j] + 1, row[j] + (c != d)))
        row = nxt
    return row[-1]


def _prepare(lines, chars):
    seen = set()
    prepared = []
    for i, line in enumerate(lines):
        if not isinstance(line.image, Image.Image) or frame_count(line.image) != 1:
            raise ValueError(f"Line {i} needs a single image")
        if not isinstance(line.text, str) or not line.text.strip() or line.text != line.text.strip():
            raise ValueError(f"Line {i} needs corrected text without surrounding whitespace")
        if line.page is not None and (not isinstance(line.page, str) or not line.page.strip()):
            raise ValueError(f"Invalid page identifier at line {i}")
        pixels = line_pixels(line.image, 1.)
        if np.ptp(pixels) == 0:
            raise ValueError(f"Empty line image at index {i}")
        digest = hashlib.sha256(pixels.tobytes()).digest()
        if digest in seen:
            raise ValueError(f"Repeated line image at index {i}")
        seen.add(digest)
        if not set(line.text).issubset(chars):
            raise ValueError(f"Unsupported characters in line {i}")
        target = [chars.index(c) for c in display(line.text)]
        repeats = sum(a == b for a, b in zip(target, target[1:]))
        if len(target) + repeats > pixels.shape[-1] // STRIDE:
            raise ValueError(f"Text too long for line {i}")
        prepared.append((digest, pixels, target))
    return prepared


def _split(lines, prepared):
    order = sorted(range(len(lines)), key=lambda i: prepared[i][0])
    pages = {line.page for line in lines}
    count = max(1, round(len(lines) / 5))
    if len(pages) == 1:
        return tuple(order[count:]), tuple(order[:count]), ("same_page_or_unknown",)
    if None in pages:
        raise ValueError("Supply page identifiers for all lines or none")
    # Hold a complete page closest to one fifth. Break ties by crop hash.
    groups = {}
    for i in order:
        groups.setdefault(lines[i].page, []).append(i)
    held = min(groups.values(), key=lambda g: abs(len(g) - count))
    return tuple(i for i in order if i not in held), tuple(held), ()


def _doubtful(example, change):
    # A large residual disagreement even *on* a teaching line is reason to
    # review the crop and transcription. Agreement does not certify a label.
    lp, hidden, target = example
    ids = _handwriting_fit.adjusted(lp, hidden, change).argmax(axis=1)
    collapsed = [v for i, v in enumerate(ids) if v and (not i or v != ids[i - 1])]
    return 2 * _distance(target, collapsed) > len(target)


def teach(corrections: Iterable[Correction], reader: str = _DEFAULT, *,
          model_dir: str | Path | None = None) -> Comparison:
    """Compare on reserved corrections. No file is written or activated automatically.

    A wrong transcription or a mixture of hands cannot reliably be identified
    from a picture. Always show warnings and offer a preview on another page.
    """
    lines = list(corrections)
    if len(lines) < 5:
        return Comparison("insufficient", warnings=("need_five_lines",))
    files = _files(reader, model_dir)
    base = _reader(files, False)
    prepared = _prepare(lines, base.chars)
    taught, held, warnings = _split(lines, prepared)
    personal = _reader(files, True)
    training = [(*personal.features(prepared[i][1]), prepared[i][2]) for i in taught]
    personal.change = _handwriting_fit.fit(training)
    doubtful = tuple(i for i, row in zip(taught, training) if _doubtful(row, personal.change))
    del training
    standard = adapted = characters = 0
    worse = []
    for i in held:
        line = lines[i]
        before = _distance(base.read(line.image)[0], line.text)
        after = _distance(personal.read(line.image)[0], line.text)
        standard += before
        adapted += after
        characters += len(line.text)
        if after > before:
            worse.append(i)
    warnings += ("check_text_and_single_hand", "may_worsen_unseen_lines")
    if len(held) < 3:
        warnings += ("few_held_lines",)
    if doubtful:
        warnings += ("review_teaching_lines",)
    if worse:
        warnings += ("worse_on_held_lines",)
    verdict = "personal" if adapted < standard else "standard" if adapted > standard else "tie"
    update = _pack(personal.change, files[2]) if verdict == "personal" else None
    return Comparison(verdict, taught, held, standard, adapted, characters, worse=tuple(worse),
                      doubtful=doubtful, warnings=warnings, update=update)
