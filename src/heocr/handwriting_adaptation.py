"""Opt-in, offline handwriting personalization for already cut, corrected lines.

Nothing is installed globally. Compare the held lines before choosing to keep
the update. Use a new standard reader to leave the collection.
Keep the corrected lines beside the update. A new reader needs a short
teaching session with those lines. Call reteach(path) to repeat it locally.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
from typing import Iterable, Literal
import warnings

import numpy as np
from PIL import Image

from .images import frame_count
from .models import HANDWRITING_READER, bundled_dir, locate
from .ocr import _handwriting_examples, _handwriting_fit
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
# These local exports retain their own alphabet when the bundled reader changes.
_LOCAL_ALPHABET = "d00ffb524423761a8aebeccce8be07ecda30cedbfb198c4b89428ef2526f5668"
_MAGIC = b"HeOCR-hand\x01"


@dataclass(frozen=True)
class Correction:
    """One single-frame line, its exact logical text and optionally its source page."""
    image: Image.Image
    text: str
    page: str | None = None


class ReaderChangedWarning(UserWarning):
    """The personal update could not be applied. The standard reader is in use."""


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
    _examples: bytes | None = field(default=None, repr=False, compare=False)

    def save(self, path: str | os.PathLike[str]) -> None:
        """Save a winning update and its private pictures and text in path.lines.

        Keep both files on this computer. A new reader needs a short teaching
        session with the saved lines. Neither file will be overwritten.
        """
        if self.update is None:
            raise ValueError("No winning update to save")
        if self._examples is None:
            raise ValueError("No corrected lines to save")
        _handwriting_examples.save(path, self.update, self._examples)


def _files(name, directory):
    if name == _DEFAULT:
        model = locate(HANDWRITING_READER) if directory is None else Path(directory) / (name + ".onnx")
        return model, bundled_dir(), HANDWRITING_READER.sha256, ALPHABET_SHA256, PRIORS_SHA256
    if name not in _LOCAL or directory is None:
        raise ValueError("Expected the bundled reader or a supported reader with its local model directory")
    return Path(directory) / (name + ".onnx"), Path(directory), _LOCAL[name], _LOCAL_ALPHABET, _LOCAL_PRIORS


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

        outputs = {item.name: item.shape for item in self.session.get_outputs()}
        classes = outputs["logprobs"][-1]  # includes the CTC blank
        width = outputs[_FEATURE][-1]
        if classes != len(self.chars) or not isinstance(width, int) or width < 1:
            raise ValueError("Unexpected handwriting projection shape")
        self.projection_shape = (width + 1, classes)  # final row holds the bias

    def features(self, pixels):
        scores, hidden = self.session.run(["logprobs", _FEATURE], {"pixels": pixels})
        frames = pixels.shape[-1] // STRIDE
        rows, classes = self.projection_shape
        if scores.shape != (1, frames, classes) or hidden.shape != (1, frames, rows - 1):
            raise ValueError("Unexpected handwriting projection shape")
        return scores[0], hidden[0]

    def logprobs(self, pixels):
        scores, hidden = self.features(pixels)
        return _handwriting_fit.adjusted(scores, hidden, self.change)


def _reader(files, personal):
    model, data, pin, alphabet, prior = files
    cls = _Personal if personal else HandwritingLineReader
    obj = cls(model, data / "heocr_lines_handwriting.alphabet.json",
              data / "heocr_lines_handwriting.priors.json.gz", model_sha256=pin,
              alphabet_sha256=alphabet, priors_sha256=prior)
    if personal:
        obj.expose(model, pin)
    return obj


def _pack(change, pin):
    body = _MAGIC + bytes.fromhex(pin) + change.astype("<f4").tobytes()
    return body + hashlib.sha256(body).digest()


def _load_personal(path, files):
    header = _MAGIC + bytes.fromhex(files[2])
    with Path(path).open("rb") as stream:
        prefix = stream.read(len(header))
        if len(prefix) != len(header) or not prefix.startswith(_MAGIC):
            raise ValueError("Invalid handwriting update")
        # Check identity before exposing any features or interpreting the old
        # projection. Even two readers with equal dimensions can differ.
        if prefix != header:
            return None
        result = _reader(files, True)
        rows, classes = result.projection_shape
        size = 4 * rows * classes + 32
        data = stream.read(size + 1)
    if len(data) != size or hashlib.sha256(header + data[:-32]).digest() != data[-32:]:
        raise ValueError("Invalid handwriting update")
    change = np.frombuffer(data[:-32], dtype="<f4").reshape(rows, classes)
    if not np.isfinite(change).all() or np.abs(change).max() > 10:
        raise ValueError("Invalid handwriting coefficients")
    result.change = change
    return result


def open_reader(reader: str = _DEFAULT, *, update: str | Path | None = None,
                model_dir: str | Path | None = None) -> HandwritingLineReader:
    """Open a fresh reader. An earlier reader's file warns and uses the standard reader.

    Keep your corrected lines and call reteach(path) when the reader changes.
    """
    files = _files(reader, model_dir)
    if update is None:
        return _reader(files, False)
    result = _load_personal(update, files)
    if result is None:
        warnings.warn("This hand was taught on an earlier reader, so the standard reader is in use "
                      "until you teach the hand again from your corrected lines.",
                      ReaderChangedWarning, stacklevel=2)
        return _reader(files, False)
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

    Keep your corrected lines. A new reader needs a short new teaching session.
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
                      doubtful=doubtful, warnings=warnings, update=update,
                      _examples=_handwriting_examples.snapshot(lines) if update else None)


def reteach(path: str | Path, reader: str = _DEFAULT, *, model_dir: str | Path | None = None) -> Comparison:
    """Teach the current reader again from path.lines, entirely on this computer.

    Pass the old update's path. Review the fresh comparison before saving to a
    new path. The earlier reader and its coefficients are never needed.
    """
    rows = (Correction(*row) for row in _handwriting_examples.restore(path))
    return teach(rows, reader, model_dir=model_dir)


def _main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(
        description="Keep your corrected lines with your personal reader. "
                    "A new reader needs a short teaching session using those lines on this computer.")
    parser.add_argument("previous", help="old update path, with its .lines file beside it")
    parser.add_argument("new", help="new private path for a winning update and its corrected lines")
    args = parser.parse_args(argv)
    try:
        result = reteach(args.previous)
        if result.verdict == "insufficient":
            parser.error("Correct at least five different lines.")
        print(f"On the lines kept aside, the standard reader made {result.standard_errors} errors "
              f"and the personal reader made {result.personal_errors}.")
        if result.worse or result.doubtful:
            print("Review the corrections and any lines that got worse before using this reader.")
        if result.verdict == "personal":
            result.save(args.new)
            print("Saved locally. Preview another page before choosing this reader.")
        else:
            print("Keep the standard reader. No files were saved.")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    _main()
