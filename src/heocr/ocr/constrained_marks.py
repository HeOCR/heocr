"""Point another reader's letters with the pointed reader's marks, by CTC decoding constrained to those letters.

The pointed reader is a flat CTC model: each niqqud mark is a symbol of its own, written in visual order in front of
the letter it sits on. Its letters can be worse than the first reader's, and choosing between two whole lines leaves
many lines without marks. Here the first reader's letters stay as they are. The pointed model's frames are decoded by
Viterbi, forced to write exactly those Hebrew letters in that order, with any marks free in front of each one. Other
characters (spaces, punctuation, figures) are written where the frames want them and skipped where they do not.

Each letter then gets the surest of each kind of mark Hebrew allows on it (one dagesh, vowel, shin/sin dot, rafe and
meteg). A letter whose own frames the pointed model does not believe, because it reads another letter there or none,
gets no marks: they would belong to someone else's letter. A mark below its own threshold is dropped too, which sets
how readily marks are invented.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

import numpy as np

from heocr.ocr.bidi import display_with_order

LETTERS = frozenset("אבגדהוזחטיךכלםמןנסעףפץצקרשת")
DAGESH, METEG, RAFE, SHIN_DOT, SIN_DOT = "\u05bc", "\u05bd", "\u05bf", "\u05c1", "\u05c2"
HOLAM, HOLAM_VAV = "\u05b9", "\u05ba"
VOWELS = frozenset(chr(c) for c in (*range(0x5B0, 0x5BC), 0x5C7)) - {HOLAM_VAV}
MARKS = VOWELS | {HOLAM_VAV, DAGESH, METEG, RAFE, SHIN_DOT, SIN_DOT}
NO_DAGESH = frozenset("חע")
FINALS_NO_VOWEL = frozenset("םןףץ")
FINAL_KAF_VOWELS = frozenset(("\u05b0", "\u05b8"))
# Pointed DEV (v1.1; Bible photo and liturgical panels, reference letters given), against the pointed reader alone:
# at 0.3/0.3 mark recall -0.002 and -0.003, invented marks -0.12 per 100 bare letters (liturgical); at 0.5/0.5 recall
# -0.017 and -0.005. The letter gate hardly binds there; a precision threshold for marks belongs to unpointed lines.
LETTER_MIN = 0.3    # a letter's surest frame below this gets no marks
MARK_MIN = 0.3      # a mark's surest frame below this is not written
SKIP_DEPTH = 4      # most optional characters in a row that a path may skip without frames


@dataclass(frozen=True)
class Pointing:
    """The first reader's line with marks. ``letters`` holds, for each Hebrew letter by its index in ``base``, the
    pointed model's surest frame for it; ``marks`` holds (index in ``base``, mark, sureness) for every mark written.
    ``aligned`` is False when the frames cannot carry the letters (too few frames), and the line then has none."""
    text: str
    base: str
    letters: dict[int, float]
    marks: tuple[tuple[int, str, float], ...]
    aligned: bool


def strip_marks(text: str) -> str:
    """The line without Hebrew points or teamim (maqaf, paseq and sof pasuq are characters and stay). Every other
    character is as it came: an "é" stays one character, not "e" and a combining accent."""
    return unicodedata.normalize("NFC", "".join(ch for ch in unicodedata.normalize("NFD", text)
                                                if not (unicodedata.combining(ch) and "\u0591" <= ch <= "\u05c7")))


def _kind(letter: str, mark: str) -> str | None:
    """The kind of a mark on a letter, or None where Hebrew does not put it."""
    if mark == DAGESH:
        return None if letter in NO_DAGESH else "dagesh"
    if mark in VOWELS:
        if letter in FINALS_NO_VOWEL or (letter == "ך" and mark not in FINAL_KAF_VOWELS):
            return None
        return "vowel"
    if mark in (SHIN_DOT, SIN_DOT):
        return "dot" if letter == "ש" else None
    return {RAFE: "rafe", METEG: "meteg"}.get(mark)


def legal_marks(letter: str, marks, minimum: float = 0.0) -> list[tuple[str, float]]:
    """The surest of each kind of mark Hebrew allows on ``letter``, from [(mark, sureness)], in canonical order.
    A rafe and a dagesh exclude each other; the surer stays."""
    kinds: dict[str, tuple[str, float]] = {}
    for mark, sure in marks:
        mark = HOLAM if mark == HOLAM_VAV else mark
        kind = _kind(letter, mark)
        if kind is not None and sure >= minimum and (kind not in kinds or sure > kinds[kind][1]):
            kinds[kind] = (mark, sure)
    if "rafe" in kinds and "dagesh" in kinds:
        del kinds["rafe" if kinds["dagesh"][1] >= kinds["rafe"][1] else "dagesh"]
    return sorted(kinds.values(), key=lambda kept: unicodedata.combining(kept[0]))


def log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def _graph(tokens: list[int], letter: list[bool], mark_columns: list[int], blank_only: int):
    """The decoding graph over a visual symbol sequence. States: gaps G(0..n) (blank frames before symbol i, or after
    the last), symbols S(i), and marks K(i, m) in front of letter i. Returns each state's emission column and its
    predecessors (a fixed-width index array; ``start`` is the line's start, ``none`` an impossible state)."""
    n, kinds = len(tokens), len(mark_columns)
    g = list(range(n + 1))
    s = [n + 1 + i for i in range(n)]
    k = [[2 * n + 1 + i * kinds + m for m in range(kinds)] for i in range(n)]
    states = 2 * n + 1 + n * kinds
    start, none = states, states + 1

    def entry(i: int, depth: int = 0) -> list[int]:
        """States from which symbol i's gap, marks or symbol may follow without a frame of their own."""
        if i == 0:
            return [start]
        sources = [s[i - 1]]
        if not letter[i - 1] and depth < SKIP_DEPTH:
            sources += [g[i - 1], *entry(i - 1, depth + 1)]
        return sources

    column = [0] * (n + 1) + list(tokens) + [
        (mark_columns[m] if letter[i] else blank_only) for i in range(n) for m in range(kinds)]
    predecessors: list[list[int]] = [[] for _ in range(states)]
    for i in range(n + 1):
        into = entry(i)
        marks = k[i] if i < n and letter[i] else []
        predecessors[g[i]] = [g[i], *marks, *into]
        if i == n:
            break
        repeat = {s[j] for j in range(i) if tokens[j] == tokens[i]}
        predecessors[s[i]] = [s[i], g[i], *marks, *(state for state in into if state not in repeat)]
        for state in k[i]:
            predecessors[state] = [g[i], *k[i], *into] if letter[i] else [none]
    predecessors = [list(dict.fromkeys(p)) for p in predecessors]
    width = max(len(p) for p in predecessors)
    table = np.full((states, width), none, dtype=np.int64)
    for state, p in enumerate(predecessors):
        table[state, :len(p)] = p
    final = sorted(set([g[n], *entry(n)]) - {start}) if n else [g[0]]
    return np.array(column), table, final, (g, s, k), states


def point_letters(logits: np.ndarray, alphabet, text: str, *, letter_min: float = LETTER_MIN,
                  mark_min: float = MARK_MIN, log_probabilities: bool = False) -> Pointing:
    """Write the pointed model's marks on the letters of ``text``, the first reader's line in reading order.

    ``logits`` are one line's frames [frames, classes], class zero CTC's blank and class c the alphabet's character
    c - 1, already cut to the line's own (unpadded) frames. Any marks ``text`` has are replaced."""
    base = strip_marks(text)
    columns = {char: i + 1 for i, char in enumerate(alphabet)}
    mark_chars = sorted(char for char in columns if char in MARKS)
    mark_columns = [columns[char] for char in mark_chars]
    visual, order = display_with_order(base, rtl=True)
    symbols = [(char, at) for char, at in zip(visual, order, strict=True) if char in columns]
    letters = {at: 0.0 for at, char in enumerate(base) if char in LETTERS}
    unpointed = Pointing(base, base, letters, (), False)
    if not symbols or not len(logits):
        return unpointed

    frames = np.asarray(logits, dtype=np.float64)
    frames = frames if log_probabilities else log_softmax(frames)
    frames = np.concatenate([frames, np.full((len(frames), 1), -np.inf)], axis=1)   # the impossible column
    tokens = [columns[char] for char, _ in symbols]
    is_letter = [char in LETTERS for char, _ in symbols]
    column, table, final, (g, s, k), states = _graph(tokens, is_letter, mark_columns, frames.shape[1] - 1)

    value = np.full(states + 2, -np.inf)
    value[states] = 0.0
    back = np.empty((len(frames), states), dtype=np.int64)
    rows = np.arange(states)
    with np.errstate(invalid="ignore"):
        for t, frame in enumerate(frames):
            candidates = value[table]
            best = candidates.argmax(axis=1)
            back[t] = table[rows, best]
            value[:states] = candidates[rows, best] + frame[column]
            value[states] = -np.inf
    end = max(final, key=lambda state: value[state])
    if not np.isfinite(value[end]):
        return unpointed

    path = np.empty(len(frames), dtype=np.int64)
    path[-1] = end
    for t in range(len(frames) - 1, 0, -1):
        path[t - 1] = back[t, path[t]]

    probabilities = np.exp(frames[:, :-1])
    owner = {state: i for i, state in enumerate(s)}
    mark_of = {state: (i, m) for i, row in enumerate(k) for m, state in enumerate(row)}
    sure_letter = [0.0] * len(symbols)
    found: list[list[tuple[str, float]]] = [[] for _ in symbols]
    previous = None
    for t, state in enumerate(path.tolist()):
        if state in owner:
            i = owner[state]
            sure_letter[i] = max(sure_letter[i], float(probabilities[t, tokens[i]]))
        elif state in mark_of:
            i, m = mark_of[state]
            sure = float(probabilities[t, mark_columns[m]])
            if state != previous:
                found[i].append((mark_chars[m], sure))
            else:
                found[i][-1] = (mark_chars[m], max(found[i][-1][1], sure))
        previous = state

    written: dict[int, list[tuple[str, float]]] = {}
    for i, (char, at) in enumerate(symbols):
        if char in LETTERS:
            letters[at] = sure_letter[i]
            if sure_letter[i] >= letter_min:
                kept = legal_marks(char, found[i], mark_min)
                if kept:
                    written[at] = kept
    out, marks = [], []
    for at, char in enumerate(base):
        out.append(char)
        for mark, sure in written.get(at, ()):
            out.append(mark)
            marks.append((at, mark, sure))
    return Pointing("".join(out), base, letters, tuple(marks), True)
