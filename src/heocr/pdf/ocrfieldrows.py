"""Find a recognized phone or date detached from its printed form label."""
from __future__ import annotations

import re
from collections import Counter
from datetime import date

_LABEL = re.compile(r"(?P<kind>(?:מספר )?(?:ה?טלפון|נייד|פקס)|תאריך)(?: [א-ת׳״'\-]+){0,4}:?")
_PHONE = re.compile(r"(?:\+972[ -]?[1-9]\d?|0\d{1,2})[ -]?\d{3}[ -]?\d{4}")
_DATE = re.compile(r"(\d{1,2})([./-])(\d{1,2})\2(\d{2}|\d{4})")
_BIDI = str.maketrans("", "", "\u200e\u200f")


def _value(text):
    if _PHONE.fullmatch(text):
        return "phone"
    found = _DATE.fullmatch(text)
    if found:
        day, _, month, year = found.groups()
        try:
            date(int(year) if len(year) == 4 else 2000 + int(year), int(month), int(day))
        except ValueError:
            return None
        return "date"
    return None


def detached(lines):
    """Unique same-row matches, on the left of an RTL label, from later OCR lines."""
    labels, values = [], []
    for index, line in enumerate(lines):
        text = " ".join(line.text.translate(_BIDI).split())
        if found := _LABEL.fullmatch(text):
            labels.append((index, "date" if found["kind"] == "תאריך" else "phone", text.endswith(":")))
        elif kind := _value(text):
            values.append((index, kind))
    proposals = {}
    for i, kind, colon in labels:
        # A missing colon can also be a prose heading. Require another printed
        # field on the same label track before accepting such a reading.
        left, top, right, bottom = lines[i].bbox
        height = bottom - top
        if height <= 0 or (not colon and not any(
                j != i and other_colon and abs(lines[j].bbox[2] - right) <= height
                and abs(lines[j].bbox[1] - top) <= 12 * height for j, _, other_colon in labels)):
            continue
        matches = []
        for j, other_kind in values:
            if i >= j or kind != other_kind:
                continue
            a, b, c, d = lines[j].bbox
            overlap = min(bottom, d) - max(top, b)
            if c >= left or d <= b or overlap < 0.35 * min(height, d - b):
                continue
            if any(k not in (i, j) and other.bbox[0] < left and other.bbox[2] > c
                   and min(bottom, other.bbox[3]) > max(top, other.bbox[1])
                   for k, other in enumerate(lines)):
                continue
            unit = min(height, d - b)
            matches.append((j, (b + d - top - bottom) / 2, unit, overlap >= 0.65 * unit))
        if len(matches) == 1:
            proposals[i] = matches[0]
    counts = Counter(match[0] for match in proposals.values())
    unique = {i: match for i, match in proposals.items() if counts[match[0]] == 1}
    out = {}
    for i, (j, shift, height, tight) in unique.items():
        # A broad gap on a slight tilt can reduce the overlap. Accept it only
        # when two other pairs show the same shift on the same two tracks.
        peers = sum(
            k != i and abs(shift - dy) <= 0.3 * height
            and abs(lines[k].bbox[2] - lines[i].bbox[2]) <= height
            and abs(lines[m].bbox[2] - lines[j].bbox[2]) <= height
            and abs(lines[k].bbox[1] - lines[i].bbox[1]) >= height
            for k, (m, dy, _, _) in unique.items()
        ) if not tight else 0
        if tight or peers >= 2:
            out[i] = j
    return out
