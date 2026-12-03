"""Find a recognized phone or date detached from its printed form label."""
from __future__ import annotations

import re
from collections import Counter
from datetime import date

_LABEL = re.compile(r"(?P<kind>(?:מספר )?(?:ה?טלפון|נייד|פקס)|תאריך)(?: [א-ת׳״'\-]+){0,4}:?")
_PHONE = re.compile(r"(?:\+972[ -]?[1-9]\d?|0\d{1,2})[ -]?\d{3}[ -]?\d{4}")
_DATE = re.compile(r"(\d{1,2})([./-])(\d{1,2})\2(\d{2}|\d{4})")
_BIDI = str.maketrans("", "", "\u200e\u200f")
_MAX_GAP_PT = 400  # the A4 study's printed gaps topped out at 378.24 pt
_LONE_GAP_PT = 150  # a larger gap needs another field on the same two tracks


def _clean(text):
    return " ".join(text.translate(_BIDI).split())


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


def detached(lines, scale, tables=()):
    """Unique same-row matches from later OCR lines in the same RTL column."""
    labels, values, tracks, paired = [], [], [], []
    for index, line in enumerate(lines):
        text = _clean(line.text)
        caption, colon, suffix = text.partition(":")
        if found := _LABEL.fullmatch(caption.strip()):
            tracks.append(line.bbox)
            if not suffix.strip():
                labels.append((index, "date" if found["kind"] == "תאריך" else "phone", bool(colon)))
            elif _value(suffix.strip()):
                words = line.words[-len(suffix.split()):]
                if words and _clean(" ".join(word.text for word in words)) == suffix.strip():
                    paired.append((line.bbox, max(word.bbox[2] for word in words)))
        elif kind := _value(text):
            values.append((index, kind))
    if not labels or not values:
        return {}
    # Some filled rows on the same form may already have been grouped
    # into an unruled table and removed from the running text.
    for table in tables:
        for row in table.rows:
            for label, value in zip(row, row[1:]):
                if len(label) != 1:
                    continue
                caption = _LABEL.fullmatch(_clean(label[0].text))
                if caption is None:
                    continue
                box = label[0].bbox
                tracks.append(box)
                kind = "date" if caption["kind"] == "תאריך" else "phone"
                if len(value) == 1 and _value(_clean(value[0].text)) == kind:
                    paired.append((box, value[0].bbox[2]))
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
        # A neighboring column's label marks its right edge, even when
        # that label is on a different row or already has its value inline.
        column_left = max(
            (box[2] for box in tracks if box[2] <= left - height
             and abs(box[1] - top) <= 12 * height),
            default=0.0,
        )
        matches = []
        for j, other_kind in values:
            if i >= j or kind != other_kind:
                continue
            a, b, c, d = lines[j].bbox
            overlap = min(bottom, d) - max(top, b)
            if (a < column_left or not 0 < left - c <= _MAX_GAP_PT * scale
                    or d <= b or overlap < 0.35 * min(height, d - b)):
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
        gap = lines[i].bbox[0] - lines[j].bbox[2]
        if tight and gap <= _LONE_GAP_PT * scale:
            out[i] = j
            continue

        def same_tracks(box, value_right):
            return (abs(box[2] - lines[i].bbox[2]) <= height
                    and abs(value_right - lines[j].bbox[2]) <= height
                    and abs(box[1] - lines[i].bbox[1]) >= height)

        peers = sum(same_tracks(lines[k].bbox, lines[m].bbox[2]) and abs(shift - dy) <= 0.3 * height
                    for k, (m, dy, _, _) in unique.items())
        # A tilted row needs two corroborating offsets. A large gap also
        # needs evidence that these fields use the same two columns.
        if not tight and peers < 2:
            continue
        if gap > _LONE_GAP_PT * scale and not (peers or any(same_tracks(box, x) for box, x in paired)):
            continue
        out[i] = j
    return out
