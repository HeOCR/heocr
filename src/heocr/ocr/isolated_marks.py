"""Check faint Hebrew points on a word whose neighbours have few or no points."""

from __future__ import annotations

import math
import re
import unicodedata

import numpy as np
from PIL import ImageOps

from heocr.ocr.constrained_marks import HOLAM, HOLAM_VAV, LETTERS, MARKS, legal_marks, strip_marks

# These cutoffs were checked with this reader only. Other graphs have different blank scores.
V2 = "03d83ac70f09017ae4d05502a6a24add2699e4ef7ee5d394edae01dd8113bfc1"
LINE_SUPPORT = math.log(.05)
WORD_CONFIDENCE = .95
MAX_RETRIES = 2
# A holam can share a dot with a neighbouring shin, or lie outside a tight cut.
RECOVERABLE = MARKS - {HOLAM, HOLAM_VAV}
OTHER = re.compile(r"""[^א-תְ-ׇֽֿׁׂ ׳״.,:;!?'"()-]""")


def _letters(text):
    return "".join(ch for ch in text if ch in LETTERS)


def _evidence(frames, alphabet):
    """Visual CTC order. Marks sit immediately before their letter, with optional blanks."""
    columns = [i + 1 for i, ch in enumerate(alphabet) if ch in RECOVERABLE]
    tokens = frames.argmax(axis=1)
    edges = np.flatnonzero(np.r_[True, tokens[1:] != tokens[:-1], True])
    start, spaces, words = 0, [], [[]]
    for lo, hi in zip(edges[:-1], edges[1:]):
        if not tokens[lo]:
            continue
        ch = alphabet[tokens[lo] - 1]
        if ch in MARKS:
            continue
        if ch == " ":
            spaces.append((lo + hi) / 2)
            words.append([])
        elif ch in LETTERS:
            scores = frames[start:lo + 1, columns].max(axis=0)
            possible = {alphabet[columns[i] - 1] for i in np.flatnonzero(scores >= LINE_SUPPORT)}
            words[-1].append((ch, possible))
        start = hi
    return spaces, [w[::-1] for w in reversed(words) if w]


def _boxes(crop, spaces, length):
    """Use only internal word boundaries, snapping a space to the nearest low-ink column."""
    dark = (np.asarray(crop.convert("L")) < 164).sum(axis=0)
    xs = [0]
    for space in spaces:
        x = space * crop.width / length
        radius = crop.height * .21
        choices = np.arange(max(xs[-1] + 1, int(x - radius)), min(crop.width, int(x + radius) + 1))
        if not len(choices):
            return []
        xs.append(int(choices[(6 * dark[choices] + abs(choices - x)).argmin()]))
    xs.append(crop.width)
    return list(reversed(list(zip(xs, xs[1:]))))


def _merge(word, second, evidence):
    """Preserve every existing character. Require agreement about letters and existing marks."""
    if not second or (second.confidence or 0) < WORD_CONFIDENCE:
        return word
    text = unicodedata.normalize("NFD", second.text.strip())
    if OTHER.search(text) or " " in text or _letters(text) != _letters(word):
        return word
    if sum(ch in MARKS for ch in text) < 2:
        return word
    groups = re.findall(r"[א-ת]([ְ-ׇֽֿׁׂ]*)", text)
    out = []
    pos = 0
    for (letter, support), proposed in zip(evidence, groups, strict=True):
        at = word.index(letter, pos)
        end = at + 1
        while end < len(word) and word[end] in MARKS:
            end += 1
        old = word[at + 1:end]
        if not set(old).issubset(proposed):
            return word
        wanted = set(old) | (support & set(proposed))
        legal = "".join(m for m, _ in legal_marks(letter, [(m, 1.) for m in sorted(wanted)]))
        if len(legal) <= len(old) or set(legal) != wanted:
            legal = old
        out.append(word[pos:at + 1] + legal)
        pos = end
    return "".join(out) + word[pos:]


def recover(reader, crop, frames, text, count):
    """Retry at most two words on an already selected, sparsely pointed line."""
    if not text or not len(frames) or OTHER.search(text):
        return text
    matches = [m for m in re.finditer(r"\S+", text) if _letters(m[0])]
    if len(matches) < 2 or all(any(ch in MARKS for ch in m[0]) for m in matches):
        return text
    spaces, words = _evidence(frames, reader.alphabet)
    if len(spaces) + 1 != len(matches) or len(words) != len(matches):
        return text
    pending = []
    for i, (match, evidence) in enumerate(zip(matches, words)):
        if _letters(match[0]) != "".join(ch for ch, _ in evidence):
            return text
        old = re.findall(r"[א-ת]([ְ-ׇֽֿׁׂ]*)", match[0])
        if len(old) >= 2 and any(ms.difference(existing) for (_, ms), existing in zip(evidence, old)):
            pending.append(i)
    if not 0 < len(pending) <= MAX_RETRIES:
        return text
    router = reader._cantillation_router
    if reader.convention is None and router is not None and router.classify(crop, text) != "modern":
        return text
    boxes = _boxes(crop, spaces, len(frames))
    if not boxes:
        return text
    result = text
    for i in reversed(pending):
        left, right = boxes[i]
        image = crop.crop((left, 0, right, crop.height)).convert("L")
        image = ImageOps.expand(image, (round(crop.height * .09), 0), fill=255)
        if reader.convention is None and router is not None and router.classify(image, "") != "modern":
            continue
        second, = reader.read_many([image], alternatives=False, **count(1))
        match = matches[i]
        updated = _merge(match[0], second, words[i])
        result = result[:match.start()] + updated + result[match.end():]
    return result if strip_marks(result) == strip_marks(text) else text
