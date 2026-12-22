"""Per-letter niqqud for a pointed line reader: letters stay CTC, marks are classified letter by letter.

A flat CTC reader writes each mark as a symbol of its own, so a mark competes with blank and with the letters for a
frame. This module keeps the reader's letters exactly as its CTC path writes them and replaces its marks: every letter
gets a window of the reader's frames (from the end of the previous symbol to just past its own), and a small head
classifies, for that letter, a dagesh (yes/no), one vowel (or none), the shin/sin dot, rafe and meteg. A mark is
written only when its probability clears a threshold, so "no invented marks" is a setting, and a letter the print left
bare is simply "none" (partial pointing needs nothing special).

The head is numpy only (an ``.npz`` of weights, SHA-256 pinned): the trainer in research/pointed-mark-head writes the
same arrays and checks this forward pass against its own. ``legal_stack`` is the decoder-only fallback: it keeps a
flat reader's marks but at most one of each kind, and only where Hebrew allows them (``legal_tokens``).
"""

from __future__ import annotations

import hashlib
import io
import json
import unicodedata
from pathlib import Path

import numpy as np

from heocr.models import pin_sha256

SCHEMA = "heocr.markhead.v1"
LETTERS = "אבגדהוזחטיךכלםמןנסעףפץצקרשת"
SPACE, OTHER = len(LETTERS) + 1, len(LETTERS) + 2   # symbol ids: 0 pads, 1..27 letters
SYMBOLS = OTHER + 1
DAGESH, METEG, RAFE, SHIN_DOT, SIN_DOT = "\u05bc", "\u05bd", "\u05bf", "\u05c1", "\u05c2"
HOLAM, HOLAM_VAV = "\u05b9", "\u05ba"
VOWELS = ("", "\u05b0", "\u05b1", "\u05b2", "\u05b3", "\u05b4", "\u05b5", "\u05b6", "\u05b7", "\u05b8", HOLAM, "\u05bb",
          "\u05c7")
DOTS = ("", SHIN_DOT, SIN_DOT)
FLAT_MARKS = frozenset(chr(c) for c in (*range(0x5B0, 0x5BE), 0x5BF, 0x5C1, 0x5C2, 0x5C7))
OUT_OF_SCOPE = frozenset(chr(c) for c in range(0x591, 0x5B0)) | {"\u05c4", "\u05c5"}  # teamim and upper/lower dots
HEADS = (("dagesh", 2), ("vowel", len(VOWELS)), ("dot", len(DOTS)), ("rafe", 2), ("meteg", 2))
WINDOW = 24          # most frames one letter looks at
BEFORE = 6           # frames before the first symbol of a line
AFTER = 2            # frames after a symbol's own run
REL_LOW, REL_HIGH = -20, 6   # frame offsets from the symbol's first frame, clipped
NO_DAGESH = frozenset("חע")
FINALS = frozenset("םןףץ")
FINAL_KAF_VOWELS = frozenset(("", "\u05b0", "\u05b8"))


def symbol_id(char: str) -> int:
    if char in LETTERS:
        return LETTERS.index(char) + 1
    return SPACE if char.isspace() else OTHER


def legal_vowels(letter: str) -> np.ndarray:
    """Which vowel classes a letter may carry (class 0, none, always)."""
    if letter in FINALS:
        return np.array([i == 0 for i in range(len(VOWELS))])
    if letter == "ך":
        return np.array([v in FINAL_KAF_VOWELS for v in VOWELS])
    return np.ones(len(VOWELS), dtype=bool)


def symbol_runs(tokens, mark_tokens) -> list[tuple[int, int, int]]:
    """CTC runs of the non-mark symbols: (token, first frame, end frame). Mark frames count as blank, so the letters
    are exactly the ones the flat path writes (a mark between two equal letters keeps them two, as a blank does)."""
    runs, previous = [], 0
    for frame, token in enumerate(int(t) for t in tokens):
        if token in mark_tokens:
            token = 0
        if token and token != previous:
            runs.append([token, frame, frame + 1])
        elif token:
            runs[-1][2] = frame + 1
        previous = token
    return [tuple(run) for run in runs]


def windows(runs, frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Each symbol's frame window (padded with -1) and each frame's offset class from the symbol's first frame."""
    index = np.full((len(runs), WINDOW), -1, dtype=np.int64)
    offset = np.zeros((len(runs), WINDOW), dtype=np.int64)
    for i, (_, first, end) in enumerate(runs):
        start = runs[i - 1][2] if i else max(0, first - BEFORE)
        stop = min(frames, end + AFTER)
        start = max(start, stop - WINDOW)
        span = np.arange(start, stop)
        index[i, :len(span)] = span
        offset[i, :len(span)] = np.clip(span - first, REL_LOW, REL_HIGH) - REL_LOW
    return index, offset


def log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def mark_columns(alphabet) -> list[int]:
    """Logit columns of blank and of every flat mark the reader writes, in a fixed order."""
    return [0, *(i + 1 for i, char in enumerate(alphabet) if char in FLAT_MARKS)]


def head_inputs(trunk: np.ndarray, logits: np.ndarray, alphabet, columns=None) -> dict:
    """The head's inputs for one line: frame features (trunk and the reader's own mark log-probabilities), the
    non-mark symbols' runs, windows, window offsets and symbol ids."""
    columns = mark_columns(alphabet) if columns is None else columns
    mark_tokens = frozenset(columns[1:])
    tokens = logits.argmax(axis=-1)
    runs = symbol_runs(tokens, mark_tokens)
    index, offset = windows(runs, len(logits))
    prior = log_softmax(logits.astype(np.float32))[:, columns]
    return {"frames": np.concatenate([trunk.astype(np.float32), prior], axis=-1), "runs": runs, "index": index,
            "offset": offset, "symbols": np.array([symbol_id(alphabet[t - 1]) for t, _, _ in runs], dtype=np.int64)}


def _layer_norm(x, weight, bias):
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + 1e-5) * weight + bias


def _softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def positions(count: int, width: int) -> np.ndarray:
    """Sinusoidal position codes for the symbols of a line, in visual order."""
    where = np.arange(count, dtype=np.float32)[:, None]
    rate = np.exp(-np.log(10000.0) * np.arange(0, width, 2, dtype=np.float32) / width)
    code = np.zeros((count, width), dtype=np.float32)
    code[:, 0::2] = np.sin(where * rate)
    code[:, 1::2] = np.cos(where * rate)
    return code


def forward(weights: dict, inputs: dict, layers: int, heads: int) -> np.ndarray:
    """The head's logits [symbols, 22] for one line (the five heads' classes side by side)."""
    # Some BLAS builds (macOS Accelerate) flag finite float32 products as overflow; the result is checked instead.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        out = _forward(weights, inputs, layers, heads)
    if not np.isfinite(out).all():
        raise ValueError("the mark head produced non-finite logits")
    return out


def _forward(weights: dict, inputs: dict, layers: int, heads: int) -> np.ndarray:
    w = weights
    hidden = np.maximum(inputs["frames"] @ w["frame.weight"].T + w["frame.bias"], 0)
    index = inputs["index"]
    if not len(index):
        return np.zeros((0, sum(n for _, n in HEADS)), dtype=np.float32)
    valid = index >= 0
    gathered = hidden[np.where(valid, index, 0)] + w["offset"][inputs["offset"]]
    scores = np.maximum(gathered, 0) @ w["attend"].T                      # [L, K, P]
    scores = np.where(valid[..., None], scores, -1e9)
    alpha = _softmax(scores, axis=1)
    pooled = np.einsum("lkp,lkh->lph", alpha, gathered).reshape(len(index), -1)
    peak = np.where(valid[..., None], gathered, -1e9).max(axis=1)
    x = np.maximum(np.concatenate([pooled, peak], axis=-1) @ w["pool.weight"].T + w["pool.bias"], 0)
    x = x + w["symbol"][inputs["symbols"]] + positions(len(x), x.shape[-1])
    size = x.shape[-1] // heads
    for n in range(layers):
        p = f"layer{n}."
        y = _layer_norm(x, w[p + "norm1.weight"], w[p + "norm1.bias"])
        q, k, v = np.split(y @ w[p + "qkv.weight"].T + w[p + "qkv.bias"], 3, axis=-1)
        q, k, v = (t.reshape(len(x), heads, size).transpose(1, 0, 2) for t in (q, k, v))
        att = _softmax(q @ k.transpose(0, 2, 1) / np.sqrt(size))
        y = (att @ v).transpose(1, 0, 2).reshape(len(x), -1)
        x = x + y @ w[p + "out.weight"].T + w[p + "out.bias"]
        y = _layer_norm(x, w[p + "norm2.weight"], w[p + "norm2.bias"])
        y = np.maximum(y @ w[p + "ff1.weight"].T + w[p + "ff1.bias"], 0)
        x = x + y @ w[p + "ff2.weight"].T + w[p + "ff2.bias"]
    x = _layer_norm(x, w["norm.weight"], w["norm.bias"])
    return x @ w["out.weight"].T + w["out.bias"]


def split_heads(logits: np.ndarray) -> dict:
    out, start = {}, 0
    for name, size in HEADS:
        out[name] = logits[:, start:start + size]
        start += size
    return out


def choose(letter: str, probabilities: dict, thresholds: dict) -> tuple[str, float]:
    """One letter's marks (canonical order) and the least sure written mark's probability (1.0 when none)."""
    if letter not in LETTERS:
        return "", 1.0
    marks, sure = [], [1.0]
    dagesh = float(probabilities["dagesh"][1])
    if letter not in NO_DAGESH and dagesh >= thresholds["dagesh"]:
        marks.append(DAGESH)
        sure.append(dagesh)
    vowel = probabilities["vowel"] * legal_vowels(letter)
    if vowel[1:].sum() >= thresholds["vowel"] and vowel[1:].max() > 0:
        best = 1 + int(vowel[1:].argmax())
        marks.append(VOWELS[best])
        sure.append(float(vowel[1:].sum()))
    if letter == "ש":
        dot = probabilities["dot"]
        if 1.0 - dot[0] >= thresholds["dot"]:
            best = 1 + int(dot[1:].argmax())
            marks.append(DOTS[best])
            sure.append(float(1.0 - dot[0]))
    rafe = float(probabilities["rafe"][1])
    if DAGESH not in marks and rafe >= thresholds["rafe"]:
        marks.append(RAFE)
        sure.append(rafe)
    meteg = float(probabilities["meteg"][1])
    if meteg >= thresholds["meteg"]:
        marks.append(METEG)
        sure.append(meteg)
    return "".join(sorted(marks, key=unicodedata.combining)), min(sure)


class MarkHead:
    """A SHA-256 pinned per-letter mark head for one reader (the reader's trunk width and alphabet)."""

    def __init__(self, path, sha256: str, *, thresholds: dict | None = None):
        expected = pin_sha256(sha256)
        if expected is None:
            raise ValueError("a mark head needs a 64-character SHA-256")
        data = Path(path).read_bytes()
        self.sha256 = hashlib.sha256(data).hexdigest()
        if self.sha256 != expected:
            raise ValueError("mark head SHA-256 mismatch")
        try:
            with np.load(io.BytesIO(data), allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            meta = json.loads(bytes(arrays.pop("meta")).decode("utf-8"))
        except Exception as exc:
            raise ValueError("cannot load the mark head") from exc
        if meta.get("schema") != SCHEMA or meta.get("vowels") != list(VOWELS) or meta.get("dots") != list(DOTS):
            raise ValueError("mark head has an unknown schema or mark inventory")
        self.weights = {key: value.astype(np.float32) for key, value in arrays.items()}
        self.layers, self.heads = int(meta["layers"]), int(meta["heads"])
        self.trunk = str(meta["trunk"])
        self.alphabet = tuple(meta["alphabet"])
        self.reader_sha256 = meta.get("reader_sha256")
        self.thresholds = {name: .5 for name, _ in HEADS} | meta.get("thresholds", {}) | (thresholds or {})
        width = self.weights["frame.weight"].shape[1]
        self.columns = mark_columns(self.alphabet)
        self.trunk_width = width - len(self.columns)

    def pointing(self, trunk, logits) -> tuple[list[tuple[int, int, int]], list[tuple[str, float]]]:
        """The line's non-mark runs and, for each, the marks to write before it (visual order) and their sureness."""
        if trunk.shape != (len(logits), self.trunk_width) or logits.shape[-1] != len(self.alphabet) + 1:
            raise ValueError("mark head inputs differ from its reader")
        inputs = head_inputs(trunk, logits, self.alphabet, self.columns)
        heads = split_heads(forward(self.weights, inputs, self.layers, self.heads))
        probabilities = {name: _softmax(values) for name, values in heads.items()}
        out = []
        for i, (token, _, _) in enumerate(inputs["runs"]):
            marks, sure = choose(self.alphabet[token - 1], {name: p[i] for name, p in probabilities.items()},
                                 self.thresholds)
            out.append((marks[::-1], sure))   # a CTC line holds a letter's marks before it, in reverse order
        return inputs["runs"], out


def legal_stack(letter: str, marks) -> list[int]:
    """Indices of a flat reader's marks on one letter to keep: at most one dagesh, vowel, dot, rafe and meteg, only
    where Hebrew allows them. ``marks`` is [(mark, sureness)]; the surest of each kind wins."""
    kinds: dict[str, tuple[int, float]] = {}
    for i, (mark, sure) in enumerate(marks):
        mark = HOLAM if mark == HOLAM_VAV else mark
        if letter not in LETTERS:
            continue
        if mark == DAGESH:
            kind = None if letter in NO_DAGESH else "dagesh"
        elif mark in VOWELS:
            kind = "vowel" if legal_vowels(letter)[VOWELS.index(mark)] else None
        elif mark in (SHIN_DOT, SIN_DOT):
            kind = "dot" if letter == "ש" else None
        else:
            kind = {RAFE: "rafe", METEG: "meteg"}.get(mark)
        if kind is not None and (kind not in kinds or sure > kinds[kind][1]):
            kinds[kind] = (i, sure)
    if "rafe" in kinds and "dagesh" in kinds:
        del kinds["rafe" if kinds["dagesh"][1] >= kinds["rafe"][1] else "dagesh"]
    return sorted(i for i, _ in kinds.values())


def legal_tokens(tokens, sure, alphabet) -> np.ndarray:
    """A flat CTC path with legal mark stacks only: each mark run ``legal_stack`` drops becomes blank. A blank still
    parts two equal letters, so the letters stay exactly as they were. Marks after the last symbol go too."""
    tokens = np.array(tokens, copy=True)
    runs, previous = [], 0
    for frame, token in enumerate(tokens.tolist()):
        if token and token != previous:
            runs.append([token, frame, frame + 1])
        elif token:
            runs[-1][2] = frame + 1
        previous = token
    pending = []
    for token, first, end in runs:
        char = alphabet[token - 1]
        if char in FLAT_MARKS:
            pending.append((char, float(np.max(sure[first:end])), first, end))
            continue
        keep = set(legal_stack(char, [(mark, value) for mark, value, _, _ in pending]))
        for i, (_, _, first_mark, end_mark) in enumerate(pending):
            if i not in keep:
                tokens[first_mark:end_mark] = 0
        pending = []
    for _, _, first_mark, end_mark in pending:
        tokens[first_mark:end_mark] = 0
    return tokens


def letter_marks(text: str) -> list[tuple[str, frozenset]]:
    """A logical line's Hebrew letters with their marks (teamim, upper/lower dots and meteg left out; the vav's holam
    is a holam). Other characters stand alone with no marks."""
    out: list[tuple[str, set]] = []
    for char in unicodedata.normalize("NFD", text):
        if char in OUT_OF_SCOPE or char == METEG:
            continue
        if unicodedata.combining(char):
            if out and out[-1][0] in LETTERS and char in FLAT_MARKS:
                out[-1][1].add(HOLAM if char == HOLAM_VAV else char)
            continue
        out.append((char, set()))
    return [(base, frozenset(marks)) for base, marks in out]
