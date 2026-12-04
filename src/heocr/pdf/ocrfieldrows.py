"""Find short OCR values detached from their printed field or header."""
from __future__ import annotations

import re
from collections import Counter
from datetime import date

from heocr.ocr import layout_confidence
from heocr.pdf.ocrrows import _pieces

_LABEL = re.compile(r"(?P<kind>(?:מספר )?(?:ה?טלפון|נייד|פקס)|תאריך)(?: [א-ת׳״'\-]+){0,4}:?")
_PHONE = re.compile(r"(?:\+972[ -]?[1-9]\d?|0\d{1,2})[ -]?\d{3}[ -]?\d{4}")
_DATE = re.compile(r"(\d{1,2})([./-])(\d{1,2})\2(\d{2}|\d{4})")
_REFERENCE = re.compile(r"\d{2,}[-–]\d{4,}(?:[-–]\d{2,})?")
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


def header_reference(lines, width, page_height, place):
    """Find an isolated date or reference on the issuer line of a two-line scan header."""
    if len(lines) < 3:
        return None
    issuer, heading = (place(line.bbox) for line in lines[:2])
    height = issuer[3] - issuer[1]
    if (height <= 0 or issuer[0] < 0.5 * width or issuer[1] > 0.12 * page_height
            or abs(issuer[2] - heading[2]) > height or not 0 <= heading[1] - issuer[3] <= 3 * height
            or not all(any("א" <= ch <= "ת" for ch in line.text) for line in lines[:2])):
        return None

    matches = []
    for i, line in enumerate(lines[2:], 2):
        text = _clean(line.text)
        if _value(text) != "date" and not _REFERENCE.fullmatch(text):
            continue
        left, top, right, bottom = place(line.bbox)
        overlap = min(bottom, issuer[3]) - max(top, issuer[1])
        if (left < 0.20 * width and right < 0.32 * width and issuer[0] - right > 6 * height
                and overlap >= 0.35 * min(height, bottom - top)):
            matches.append(i)
    return matches[0] if len(matches) == 1 else None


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


def detached_on_tracks(lines, scale, place, already):
    """Match a short value to a trailing printed caption, with another field on the same tracks."""
    boxes = [place(line.bbox) for line in lines]
    claimed = set(already) | set(already.values())
    labels, filled, other_captions = [], [], []

    def caption(piece):
        label, colon, _ = _clean(piece.text).partition(":")
        return bool(colon) and any(ch.isalpha() for ch in label)

    for i, line in enumerate(lines):
        height = boxes[i][3] - boxes[i][1]
        if height <= 0 or ":" not in line.text or not line.words:
            continue
        parts = list(reversed(_pieces(line, height)))
        for part, value in zip(parts, [*parts[1:], None], strict=True):
            if not caption(part):
                continue
            box = place(part.bbox)
            other_captions.append(box)
            if not _clean(part.text).endswith(":"):
                continue
            if value is not None and not caption(value):
                filled.append((box, place(value.bbox)[2]))
            elif value is None and i not in claimed:
                labels.append((i, box))
    if not labels:
        return {}

    values = [i for i, line in enumerate(lines) if i not in claimed and 1 <= len(line.words) <= 3
              and ":" not in line.text and any(ch.isalnum() for ch in line.text)]
    proposals = {}
    for i, (left, top, right, bottom) in labels:
        height = bottom - top
        column_left = max((box[2] for box in other_captions if box[2] <= left - height
                           and abs(box[1] - top) <= 5 * height), default=0.0)
        matches = []
        for j in values:
            a, b, c, d = boxes[j]
            if (i >= j or a < column_left or d <= b or not 0 < left - c <= _LONE_GAP_PT * scale
                    or min(bottom, d) - max(top, b) < 0.5 * min(height, d - b)):
                continue
            if not any(k not in (i, j) and x0 < left and x1 > c and min(bottom, y1) > max(top, y0)
                       for k, (x0, y0, x1, y1) in enumerate(boxes)):
                matches.append(j)
        if len(matches) == 1:
            proposals[i] = matches[0], (left, top, right, bottom)
    counts = Counter(j for j, _ in proposals.values())
    unique = {i: (j, box) for i, (j, box) in proposals.items() if counts[j] == 1}
    tracks = filled + [(box, boxes[j][2]) for j, box in unique.values()]
    out = {}
    for i, (j, (_, top, right, bottom)) in unique.items():
        height = bottom - top
        if any(abs(other[2] - right) <= height and height <= abs(other[1] - top) <= 5 * height
               and abs(value_right - boxes[j][2]) <= height for other, value_right in tracks):
            out[i] = j
    return out


def _refresh_confidence(block, readings) -> None:
    words, confidence = layout_confidence(readings)
    if block.ocr["engine"] == "crnn":
        if confidence is None:
            block.ocr.pop("layout_words", None)
            block.ocr.pop("layout_confidence", None)
        else:
            block.ocr.update(layout_words=words, layout_confidence=confidence)
        return
    block.ocr.update(words=words, mean_confidence=confidence)
    for attribute, key, flag in (("numbers_replaced", "number_words_replaced", "numbers_from_second_reading"),
                                 ("latin_runs_reread", "latin_runs_reread", "latin_from_second_reading")):
        count = sum(getattr(reading, attribute) for reading in readings)
        if count:
            block.ocr[key] = count
            if flag not in block.flags:
                block.flags.append(flag)
        else:
            block.ocr.pop(key, None)
            block.flags[:] = [current for current in block.flags if current != flag]


def join_selected_rows(blocks, pairs, by_line) -> bool:
    """Join the already-read lines that survived page and table rereads. Return whether a header moved."""
    owners = {id(line): block for block in blocks for line in block.lines or ()}
    sources = {key: [reading] for key, reading in by_line.items()}
    changed = {}
    header_moved = False
    for target, value, header in pairs:
        host, donor = owners.get(id(target)), owners.get(id(value))
        if host is None or donor is None or not target.text.strip() or not value.text.strip():
            continue
        if any(set(block.checks or ()) - {"number_readings"} for block in (host, donor)):
            continue  # checks keyed by line index cannot be relocated as block-wide evidence
        if donor is not host and (len(donor.lines) > 1 and (donor.checks or donor.repairs)):
            continue  # a partial move cannot safely split block-level evidence
        if not all(id(line) in sources for block in (host, donor) for line in block.lines):
            continue
        host_engine, donor_engine = (block.ocr.get("engine") if block.ocr else None for block in (host, donor))
        if {host_engine, donor_engine} - {"tesseract", "crnn"}:
            continue
        if host_engine == donor_engine == "crnn" and host.ocr.get("model_sha256") != donor.ocr.get("model_sha256"):
            continue
        promote = host_engine == "tesseract" and donor_engine == "crnn"
        if promote and len(donor.lines) > 1:
            continue  # the donor's aggregate does not say which of its lines used the model

        offset = len(target.text) + 1

        def extend(left, right):
            return [*(left or ()), *({**item, "start": item["start"] + offset, "end": item["end"] + offset}
                                   for item in right or ())] or None

        target._align_words()
        value._align_words()
        target.text += " " + value.text
        target.words = extend(target.words, value.words)
        target._word_source = target.text
        target.number_boxes = extend(target.number_boxes, value.number_boxes)
        target.bbox = [min(target.bbox[0], value.bbox[0]), min(target.bbox[1], value.bbox[1]),
                       max(target.bbox[2], value.bbox[2]), max(target.bbox[3], value.bbox[3])]
        target.flags = list(dict.fromkeys([*target.flags, *value.flags]))
        target._form_grid_words += value._form_grid_words
        sources[id(target)].extend(sources[id(value)])
        donor.lines = [line for line in donor.lines if line is not value]
        if not donor.lines:
            if promote:
                host.ocr, host.tool = dict(donor.ocr), donor.tool
            host.flags = list(dict.fromkeys([*host.flags, *donor.flags]))
            host.repairs = [*host.repairs, *donor.repairs]
            if donor.checks:
                checks = host.checks or {}
                host.checks = {**checks, "number_readings": [*(checks.get("number_readings") or ()),
                                                             *donor.checks["number_readings"]]}
        changed.update(((id(host), host), (id(donor), donor)))
        header_moved |= header

    for block in changed.values():
        if block.lines:
            block.text = "\n".join(line.text for line in block.lines)
            block.bbox = [f(line.bbox[i] for line in block.lines) for i, f in enumerate((min, min, max, max))]
            _refresh_confidence(block, [reading for line in block.lines for reading in sources[id(line)]])
    blocks[:] = [block for block in blocks if id(block) not in changed or block.lines]
    return header_moved
