"""Check Hebrew geresh and gershayim against the strokes on a scan."""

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


def _single_profile(gray, word, index=None):
    """Measure an observed mark, or a missing trailing one, at two ink levels."""
    import numpy as np

    x, y, right, bottom = map(round, word.bbox)
    h = bottom - y
    missing = index is None
    if missing:
        index = len(word.text)
    reliable = 0 <= word.confidence < 80 if missing else word.confidence >= 80
    if (word.inserted or word.unconfirmed or not reliable
            or not 20 <= h <= 100 or not 0 < right - x <= 2 * h * len(word.text)
            or not (0 <= x < right <= gray.width and 0 <= y < bottom <= gray.height)):
        return None
    crop = np.asarray(gray.crop((x, y, right, bottom)).convert("L"))
    profiles = []
    for threshold in (110, 160):
        ink = crop < threshold
        spans = np.flatnonzero(np.diff(np.r_[False, ink.any(axis=0), False])).reshape(-1, 2)
        if len(spans) != len(word.text) + missing:
            return None
        a, b = spans[-1 - index]
        c, d = spans[-index]
        rows, cols = np.nonzero(ink[:, a:b])
        top, end = int(rows.min()), int(rows.max()) + 1
        size = end - top
        # Without a nearby reference require a larger, more slanted stroke.
        if missing:
            if not (top <= .2 * h and end <= .62 * h and .35 * h <= size and .3 * size <= b - a <= .8 * size):
                return None
        elif not (top <= .15 * h and end <= .55 * h and .22 * h <= size and .25 * size <= b - a <= .6 * size):
            return None
        if (c - b > .3 * h or not ink[int(.75 * h):, c:d].any() or not ink[top:end, a:b].any(axis=1).all()):
            return None
        upper = rows < top + size // 2
        slope = (cols[upper].mean() - cols[~upper].mean()) / size
        if not (.1 if missing else .015) <= slope <= .35:
            return None
        profiles.append((y + top, size, b - a, slope))
    return profiles


def _pair_like_geresh(gray, word, witnesses):
    """Check a short Hebrew abbreviation against a geresh in the same type."""
    import numpy as np

    x, y, right, bottom = map(round, word.bbox)
    h = bottom - y
    if (word.inserted or word.unconfirmed or word.confidence < 80
            or not 20 <= h <= 100 or not h <= right - x <= 6 * h
            or not (0 <= x < right <= gray.width and 0 <= y < bottom <= gray.height)):
        return False
    crop = np.asarray(gray.crop((x, y, right, bottom)).convert("L"))
    # A light fringe can bridge a raised stroke to the neighboring letter.
    # Sample the pair slightly darker than the isolated geresh. Require
    # the two cores to stay separate and taper at both ink levels.
    for level, threshold in enumerate((100, 145)):
        ink = crop < threshold
        spans = np.flatnonzero(np.diff(np.r_[False, ink.any(axis=0), False])).reshape(-1, 2)
        if len(spans) != len(word.text) + 1:
            return False
        if not all(ink[int(.75 * h):, a:b].any() for a, b in (spans[0], spans[3])):
            return False
        left, right_mark = spans[1:3]  # one final letter to the left in RTL
        if not 0 < right_mark[0] - left[1] <= .2 * h:
            return False
        first = None
        for a, b in (left, right_mark):
            widths = ink[:, a:b].sum(axis=1)
            rows = np.flatnonzero(widths)
            top, end = rows[0], rows[-1] + 1
            size = end - top
            if (top > .15 * h or end > .55 * h or size < .25 * h or len(rows) != size
                    or widths[end - 1] >= .8 * widths[top:end].max()):
                return False
            if first and any(abs(u - v) > 2 for u, v in zip(first, (top, end, b - a), strict=True)):
                return False
            first = (top, end, b - a)
            witnesses = [pair for pair in witnesses
                         if abs(y + top - pair[level][0]) <= .35 * h
                         and abs(size - pair[level][1]) <= 2 and abs(b - a - pair[level][2]) <= 1]
            if not witnesses:
                return False
    return True


def review(gray, blocks, sources):
    """Require a nearby witness for double marks and check raised single strokes."""
    if not any("״" in b.text or "'" in b.text or "׳" in b.text for b in blocks):
        return 0
    peers, candidates, singles = [], [], []
    for block in blocks:
        if ((block.ocr or {}).get("engine") != "crnn" or not block.lines
                or block.text != "\n".join(line.text for line in block.lines)):
            continue
        # An internal geresh on the preceding line can identify the same
        # typeface’s trailing mark even if both readers returned ASCII.
        witnesses = []
        for line in block.lines:
            previous, witnesses = witnesses, []
            source = sources.get(id(line))
            if (source and "׳" in line.text and line.direction == "rtl" and not line._inserted
                    and len(line.text.split()) == len(source.words)):
                for text, word in zip(line.text.split(), source.words, strict=True):
                    if (re.fullmatch("[א-ת]+׳[א-ת]+[,.]?", text) and word.text == text.replace("׳", "'")
                            and (profile := _single_profile(gray, word, text.index("׳")))):
                        witnesses.append(profile)
            if (not source or line.direction != "rtl" or line._inserted or line.words
                    or not re.search("""["״']""", line.text)):
                continue
            tokens = list(re.finditer(r"\S+", line.text))
            if (len(tokens) != len(source.words)
                    or any(a.bbox[0] <= b.bbox[0] for a, b in zip(source.words, source.words[1:]))):
                continue
            marks = {}
            for match, word in zip(tokens, source.words, strict=True):
                token = match[0]
                # A same-length edit inside a Hebrew-only token preserves
                # confirmed digits. Keep other paths off verified lines.
                if (witnesses and word.text == token and re.fullmatch('[א-ת]{1,3}"[א-ת]', token)
                        and _pair_like_geresh(gray, word, witnesses)):
                    candidates.append((block, line, (match.start() + token.index('"'),), None))
                    continue
                if line._scan_verified:
                    continue
                if re.fullmatch("[א-ת]{2,4}'", token) and line.text.count("'") == 1:
                    if word.text == token[:-1] and _single_profile(gray, word):
                        singles.append((block, line, match.end() - 1))
                    elif previous and word.text == token:
                        stroke = _single_profile(gray, word, len(token) - 1)
                        if stroke and any(all(_matches(a, b) for a, b in zip(stroke, peer, strict=True))
                                          for peer in previous):
                            singles.append((block, line, match.end() - 1))
                elif _INSIDE.fullmatch(token):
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
        if profiles and not any(all(_matches(profile, peer) for profile in profiles) for peer in peers):
            continue
        if any(box["start"] <= p < box["end"] for p in positions for box in line.number_boxes or ()):
            continue
        for p in positions:
            line.text = line.text[:p] + "״" + line.text[p + 1:]
        block.text = "\n".join(row.text for row in block.lines)
        block.repairs.extend(repairs.record(repairs.OCR_SLANTED_QUOTES, Counter({('"', '״'): len(positions)})))
        changed += len(positions)
    for block, line, pos in singles:
        if any(box["start"] <= pos < box["end"] for box in line.number_boxes or ()):
            continue
        line.text = line.text[:pos] + "׳" + line.text[pos + 1:]
        block.text = "\n".join(row.text for row in block.lines)
        block.repairs.extend(repairs.record(repairs.OCR_SLANTED_QUOTES, Counter({("'", "׳"): 1})))
        changed += 1
    return changed
