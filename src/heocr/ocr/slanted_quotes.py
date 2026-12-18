"""Recognise gershayim by comparison with nearby print on the same scan."""

from collections import Counter
import re

from heocr import repairs

_INSIDE = re.compile(r'[א-ת]+["״][א-ת][,.]?')
_PAIR = re.compile(r'(?<!\S)"[א-ת]+(?: +[א-ת]+){1,3}"(?!\S)')


def _profile(gray, word, token):
    """Measure two isolated raised strokes at the expected end of a Hebrew word."""
    import numpy as np

    x, y, right, bottom = map(round, word.bbox)
    h = bottom - y
    if (word.inserted or word.unconfirmed or not 18 <= h <= 100
            or not (0 <= x < right <= gray.width and 0 <= y < bottom <= gray.height)):
        return None
    ink = np.asarray(gray.crop((x, y, right, bottom)).convert("L")) < 160
    spans = np.flatnonzero(np.diff(np.r_[False, ink.any(axis=0), False])).reshape(-1, 2)
    # In RTL print the opening mark is at the right. Inside an abbreviation
    # the pair sits just to the right of the final letter (and any stop).
    start = len(spans) - 2 if token.startswith('"') else 0
    if _INSIDE.fullmatch(token):
        start = 1 + int(token.endswith((",", ".")))
    if len(spans) < 3 or start + 2 > len(spans) or (_INSIDE.fullmatch(token) and start + 2 == len(spans)):
        return None
    strokes = []
    for a, b in spans[start:start + 2]:
        rows, cols = np.nonzero(ink[:, a:b])
        top, end = int(rows.min()), int(rows.max()) + 1
        size = end - top
        if not (top <= .2 * h and end <= .65 * h and .35 * h <= size and .2 * size <= b - a <= .65 * size):
            return None
        upper = rows < top + (size + 1) // 2
        slope = (cols[upper].mean() - cols[~upper].mean()) / size
        if not .05 <= slope <= .25:
            return None
        strokes.append((top, size, b - a, slope))
    (t, height, width, left), (u, other, second, right) = strokes
    gap = spans[start + 1, 0] - spans[start, 1]
    if abs(t - u) > 2 or abs(height - other) > 2 or abs(width - second) > 2 or gap > .4 * height:
        return None
    return y + t, height, width + second + gap, (left + right) / 2


def _matches(a, b):
    return (a and b and abs(a[0] - b[0]) <= 12 * a[1] and abs(a[1] - b[1]) <= .15 * a[1]
            and abs(a[2] - b[2]) <= .15 * a[2] and abs(a[3] - b[3]) <= .07)


def review(gray, blocks, sources):
    """Require an existing, visually verified Hebrew mark. Never use a repair as a witness."""
    if not any("״" in b.text for b in blocks):
        return 0
    peers, candidates = [], []
    for block in blocks:
        if ((block.ocr or {}).get("engine") != "crnn" or not block.lines
                or block.text != "\n".join(line.text for line in block.lines)):
            continue
        for line in block.lines:
            source = sources.get(id(line))
            if (not source or line.direction != "rtl" or line._inserted or line._scan_verified or line.words
                    or not re.search('["״]', line.text)):
                continue
            tokens = list(re.finditer(r"\S+", line.text))
            if (len(tokens) != len(source.words)
                    or any(a.bbox[0] <= b.bbox[0] for a, b in zip(source.words, source.words[1:]))):
                continue
            marks = {}
            for match, word in zip(tokens, source.words, strict=True):
                token = match[0]
                if _INSIDE.fullmatch(token):
                    profile = _profile(gray, word, token)
                    if "״" in token:
                        if profile:
                            peers.append(profile)
                    elif profile and (word.text != token or 0 <= word.confidence < 80):
                        # Keep a confident literal quote when both readers agree.
                        pos = match.start() + token.index('"')
                        candidates.append((block, line, (pos,), (profile,)))
                elif token == word.text and '"' in token and 0 <= word.confidence < 80:
                    marks[match.start() + token.index('"')] = _profile(gray, word, token)
            for pair in _PAIR.finditer(line.text):
                ends = pair.start(), pair.end() - 1
                if _matches(marks.get(ends[0]), marks.get(ends[1])):
                    candidates.append((block, line, ends, tuple(marks[p] for p in ends)))

    changed = 0
    for block, line, positions, profiles in candidates:
        if (not any(all(_matches(profile, peer) for profile in profiles) for peer in peers)
                or any(box["start"] <= p < box["end"] for p in positions for box in line.number_boxes or ())):
            continue
        for p in positions:
            line.text = line.text[:p] + "״" + line.text[p + 1:]
        block.text = "\n".join(row.text for row in block.lines)
        block.repairs.extend(repairs.record(repairs.OCR_SLANTED_QUOTES, Counter({('"', '״'): len(positions)})))
        changed += len(positions)
    return changed
