"""Confirm disputed clause markers, dates, separators, and email domain case on local print crops."""

from collections import Counter
from dataclasses import dataclass, replace
from datetime import date
from math import ceil, floor
import re

from PIL import Image, ImageOps

from heocr import repairs
from heocr.contract import Block, Line, time_up
from heocr.ocr import list_gaps
from heocr.ocr.boundary_punctuation import _overlap
from heocr.ocr.contact_fields import _EMAIL
from heocr.ocr.tesseract import OcrLine, OcrUnavailable, OcrWord
from heocr.pdf.numberflags import number_locations

RECOVER_LIST_GAPS = True
MAX_CROPS = 8
_CLAUSE = re.compile(r"[0-9]{1,2}\.(?:[0-9]{1,2}(?:\.[0-9]{1,2}){0,2}\.?)?")
_MARGIN_NUMBER = re.compile(r"(?:([1-9][0-9]?)\.|\.([1-9][0-9]?))")
_DATE = re.compile(r"([0-9]{1,2})([./])([0-9]{1,2})([./])([0-9]{2}|[0-9]{4})")
_HEBREW = re.compile(r"[א-ת]{2,}")
_STOPS = ".,:;"


@dataclass(frozen=True)
class Edit:
    start: int
    end: int
    replacement: str | None  # a missing margin digit needs both crop readers
    witnesses: tuple[OcrWord, ...]
    margin: tuple[float, float] | None = None
    marker_stop: bool = False


@dataclass(frozen=True)
class Job:
    block: Block
    line: Line
    source: OcrLine
    edit: Edit
    crop: Image.Image
    boxes: list[tuple[float, ...]]


def _clause_guides(blocks, sources):
    """Known, positioned list markers from both page and line recognition."""
    out = []
    for block in blocks:
        if (block.ocr or {}).get("engine") != "crnn":
            continue
        for line in block.lines or ():
            source = sources.get(id(line))
            if source is None or len(source.words) < 2 or line._inserted:
                continue
            marker, anchor = source.words[:2]
            number = _margin_number(marker.text)
            shared_height = min(marker.bbox[3], anchor.bbox[3]) - max(marker.bbox[1], anchor.bbox[1])
            if (number and _HEBREW.fullmatch(anchor.text) and line.text.split()[:2] == [number, anchor.text]
                    and marker.bbox[0] >= anchor.bbox[2]
                    and shared_height >= .45 * (anchor.bbox[3] - anchor.bbox[1])
                    and all(w.confidence >= 70 and not (w.inserted or w.unconfirmed) for w in (marker, anchor))):
                out.append((marker, anchor, number))
    return out


def _missing_clause(source, text, guides):
    if len(source.words) < 2:
        return None
    first, second = source.words[:2]
    anchors = [first.text, second.text]
    if not all(_HEBREW.fullmatch(word) for word in anchors) or text.split()[:2] != anchors:
        return None
    _, top, edge, bottom = first.bbox
    height = bottom - top
    if height < 6:
        return None
    nearby = [(marker, word, number) for marker, word, number in guides
              if .8 * height <= abs(word.bbox[1] - top) <= 12 * height
              and abs(word.bbox[2] - edge) <= .55 * height
              and .65 * height <= word.bbox[3] - word.bbox[1] <= 1.4 * height
              and .2 * height <= marker.bbox[0] - edge <= 2.5 * height]
    if len({number for _, _, number in nearby}) < 2:
        return None
    ys = [word.bbox[1] for _, word, _ in nearby]
    rights = [marker.bbox[2] for marker, _, _ in nearby]
    if max(ys) - min(ys) < .8 * height or max(rights) - min(rights) > .6 * height:
        return None
    left = min(marker.bbox[0] for marker, _, _ in nearby) - .3 * height
    right = max(rights) + .35 * height
    start = len(text) - len(text.lstrip())
    return Edit(start, start, None, (first, second), (max(left, edge), right))


def _leading_clause(words, tokens):
    marker, anchor = words[:2]
    first = tokens[0]
    if (first[0] in (".", "•") and len(tokens) >= 3 and _HEBREW.fullmatch(marker.text) and _HEBREW.fullmatch(anchor.text)
            and (tokens[1][0], tokens[2][0]) == (marker.text, anchor.text)):
        return Edit(first.start(), first.end(), None, (marker, anchor))
    gap = marker.bbox[0] - anchor.bbox[2]
    if (not _CLAUSE.fullmatch(marker.text) or not _HEBREW.fullmatch(anchor.text)
            or not 0 <= gap <= 1.5 * (anchor.bbox[3] - anchor.bbox[1])):
        return None
    witnesses = marker, anchor
    if first[0] == anchor.text:
        return Edit(first.start(), first.start(), marker.text + " ", witnesses)
    if len(tokens) > 1 and tokens[1][0] == anchor.text and first[0] in (marker.text.rstrip("."), ".", "•"):
        return Edit(first.start(), first.end(), marker.text, witnesses)
    return None


def _valid_date(token):
    match = _DATE.fullmatch(token)
    if match is None or match[2] != match[4]:
        return False
    day, month, year = int(match[1]), int(match[3]), int(match[5])
    try:
        date(2000 + year if len(match[5]) == 2 else year, month, day)
    except ValueError:
        return False
    return True


def _dates(words, tokens):
    for index, word in enumerate(words):
        value = word.text
        if not _valid_date(value) or (index == 0 and _CLAUSE.fullmatch(value)):
            continue
        before = words[index - 1].text if index else None
        after = words[index + 1].text if index + 1 < len(words) else None
        if not any(anchor and _HEBREW.fullmatch(anchor) for anchor in (before, after)):
            continue
        matches = [
            token for i, token in enumerate(tokens)
            if (tokens[i - 1][0] if i else None) == before
            and (tokens[i + 1][0] if i + 1 < len(tokens) else None) == after
            and _DATE.fullmatch(token[0])
        ]
        if len(matches) != 1:
            continue
        token, = matches
        if len(token[0]) == len(value) and sum(a != b for a, b in zip(token[0], value, strict=True)) == 1:
            yield Edit(token.start(), token.end(), value, (word,))


def _separators(words, text):
    for index, (first, second) in enumerate(zip(words, words[1:])):
        owner, mark = first.text[:-1], first.text[-1:]
        neighbor = second.text
        witnesses = first, second
        if second.text == "/" and index + 2 < len(words):
            owner, mark, neighbor = first.text, "/", words[index + 2].text
            witnesses = tuple(words[index:index + 3])
        if not mark or mark not in _STOPS + "/" or (mark == "/" and len(witnesses) != 3):
            continue
        if not all(_HEBREW.fullmatch(s) for s in (owner, neighbor)):
            continue
        if mark == "/":
            # A spaced slash is its own word; only add it across the same bare anchors.
            pattern = rf"(?<!\S){owner}(\s+)(?={neighbor}(?!\S))"
            matches = list(re.finditer(pattern, text))
            if len(matches) == 1:
                at = matches[0].end()
                yield Edit(at, at, "/ ", witnesses)
            continue
        pattern = rf"(?<!\S){owner}([{re.escape(_STOPS)}]?)\s+(?={neighbor}(?!\S))"
        matches = list(re.finditer(pattern, text))
        if len(matches) == 1 and matches[0][1] != mark:
            yield Edit(*matches[0].span(1), mark, witnesses)


def nominate(source, text):
    tokens = list(re.finditer(r"\S+", text))
    words = source.words
    if len(words) < 2 or not tokens or source.text == text:
        return None
    clause = _leading_clause(words, tokens)
    # One request per line. More than one disagreement has weaker alignment.
    edits = [edit for edit in (clause, *_dates(words, tokens), *_separators(words, text)) if edit is not None]
    return edits[0] if len(edits) == 1 else None


def _domain_case(source, text):
    """Propose only a case change inside a single, otherwise identical address."""
    if text.count("@") != 1 or not _HEBREW.search(text):
        return None
    addresses = [word for word in source.words if "@" in word.text]
    if len(addresses) != 1 or addresses[0].confidence < 80:
        return None
    word = addresses[0]
    printed = _EMAIL.fullmatch(word.text)
    if not printed or not printed[2].isupper():
        return None
    token = next(m for m in re.finditer(r"\S+", text) if "@" in m[0])
    draft = _EMAIL.fullmatch(token[0])
    if not draft or draft[1] != printed[1] or draft[2].upper() != printed[2]:
        return None
    # Leave consistently cased domains alone. Only investigate stray lowercase
    # letters among capitals, and require a fresh read of the complete address.
    if any(label.islower() for label in draft[2].split(".")):
        return None
    if not 1 <= sum(c.islower() for c in draft[2]) <= 2:
        return None
    return Edit(token.start() + draft.start(2), token.end(), printed[2], (word,))


def _low_dot(image, box):
    """A compact, detached stop at the left edge of a printed RTL token."""
    x, y, right, bottom = map(round, box)
    h = bottom - y
    if not (12 <= h <= 128 and 0 <= x < right <= image.width and y >= 0 and bottom + h // 4 <= image.height):
        return False
    # Look below the word box too. A cropped comma can look like a period.
    tile = image.crop((x, y, min(right, x + h), bottom + h // 4)).convert("L")
    dark, paper = tile.getextrema()
    if paper - dark < 90:
        return False
    mask = tile.point(lambda v: 255 if v < (dark + paper) / 2 else 0)
    bands = re.finditer(b"\x01+", bytes(mask.getprojection()[0]))
    dot, body = next(bands, None), next(bands, None)
    if not body or dot.start() > h / 10 or not .08 * h <= body.start() - dot.end() <= .4 * h:
        return False
    mark = mask.crop((dot.start(), 0, dot.end(), mask.height))
    _, top, width, end = mark.getbbox()
    height = end - top
    return (2 <= width <= .32 * h and .7 * width <= height <= 1.45 * width
            and top >= .55 * h and abs(end - h) <= .1 * h
            and mark.histogram()[255] >= .5 * width * height)


def _terminal_stop(image, block, line, source, sources, guides):
    """Nominate only a final comma disputed by page OCR or an isolated clause number."""
    words = source.words
    if (not words or line.direction != "rtl" or line.number_boxes
            or (line.words and line._word_source is None) or words[-1].confidence < 80):
        return None
    if guides and len(words) == 1 and block.lines[0] is line and len(block.lines) > 1:
        number = words[0]
        if number.text != line.text or not re.fullmatch(r"[1-9][0-9]?", line.text):
            return None
        # The detector boxed the marker separately. Its Hebrew clause
        # must start beside it on the same printed row.
        following = block.lines[1]
        row = sources.get(id(following))
        if not row or len(row.words) < 2 or following._inserted or following.direction != "rtl":
            return None
        anchors = row.words[:2]
        if (following.text.split()[:2] != [w.text for w in anchors]
                or any(not _HEBREW.fullmatch(w.text) or w.confidence < 75 or w.inserted or w.unconfirmed
                       for w in anchors)):
            return None
        first = anchors[0].bbox
        x, y, right, bottom = number.bbox
        h = bottom - y
        # A leading decimal can also appear as ".24" on a crop. Accept a
        # list interpretation only in an established, aligned list margin.
        if not any(.8 * h <= y - marker.bbox[1] <= 16 * h and abs(right - marker.bbox[2]) <= .6 * h
                   and int(value[:-1]) < int(line.text) for marker, _, value in guides):
            return None
        if (not .15 * h <= x - first[2] <= 1.5 * h or min(bottom, first[3]) - max(y, first[1]) < .6 * h
                or not _low_dot(image, number.bbox)):
            return None
        return Edit(len(line.text), len(line.text), ".", (number,), marker_stop=True)
    if line is block.lines[-1] and len(words) >= 2 and line.text.endswith(","):
        first, last = words[-2:]
        if (first.confidence >= 75 and last.text.endswith(".")
                and _HEBREW.fullmatch(last.text[:-1]) and _HEBREW.fullmatch(first.text)
                and line.text[:-1].split()[-2:] == [first.text, last.text[:-1]]
                and 0 < first.bbox[0] - last.bbox[2] <= last.bbox[3] - last.bbox[1]
                and _low_dot(image, last.bbox)):
            return Edit(len(line.text) - 1, len(line.text), ".", (first, last))
    return None


def _crop(image, edit):
    words = edit.witnesses
    if any(word.unconfirmed or word.inserted or word.confidence < 55
           or word.bbox[0] >= word.bbox[2] or word.bbox[1] >= word.bbox[3] for word in words):
        return None
    x0, y0 = (floor(min(word.bbox[i] for word in words)) for i in (0, 1))
    x1, y1 = (ceil(max(word.bbox[i] for word in words)) for i in (2, 3))
    height = y1 - y0
    if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height and 6 <= height <= 128
            and x1 - x0 <= 18 * height
            and all(min(a.bbox[3], b.bbox[3]) - max(a.bbox[1], b.bbox[1]) >= height / 3
                    for a, b in zip(words, words[1:]))):
        return None
    if edit.replacement is None:
        start, stop = edit.margin or (x1, x1 + 2 * height)
        start, stop = max(x1, floor(start)), min(image.width, ceil(stop))
        if stop - start < 4:
            return None
        ink, paper = image.crop((start, y0, stop, y1)).convert("L").getextrema()
        if paper - ink < 80:
            return None
        x1 = stop
    border = max(4, height // 3)
    crop = ImageOps.expand(image.crop((x0, y0, x1, y1)).convert("L"), border=border, fill=255)
    boxes = [tuple(v - (x0, y0)[i % 2] + border for i, v in enumerate(word.bbox)) for word in words]
    return crop, boxes


def _margin_number(token):
    match = _MARGIN_NUMBER.fullmatch(token)
    return (match[1] or match[2]) + "." if match else None


def _confirmed(edit, boxes, result):
    if len(result.lines) != 1:
        return None
    line = result.lines[0]
    if line.text.split() != [word.text for word in line.words]:
        return None
    wanted = [word.text for word in edit.witnesses]
    words, replacement = line.words, edit.replacement
    if edit.marker_stop:
        # An isolated digit crop can be returned in physical order.
        if (len(words) == 1 and _margin_number(words[0].text) == wanted[0] + "."
                and words[0].confidence >= 80 and not (words[0].inserted or words[0].unconfirmed)
                and _overlap(boxes[0], words[0].bbox)):
            return "."
        return None
    if replacement is None:
        if len(words) != len(wanted) + 1:
            return None
        marker, *words = words
        replacement = _margin_number(marker.text)
        center = (marker.bbox[0] + marker.bbox[2]) / 2
        if (not replacement or marker.confidence < 70 or marker.inserted or marker.unconfirmed
                or marker.bbox[0] < max(word.bbox[2] for word in words)
                or center <= max(box[2] for box in boxes)):
            return None
        if edit.margin:
            offset = boxes[0][0] - edit.witnesses[0].bbox[0]
            if not edit.margin[0] <= center - offset <= edit.margin[1]:
                return None
    if wanted == [word.text for word in words] and all(
        word.confidence >= 75 and not (word.unconfirmed or word.inserted) and _overlap(box, word.bbox)
        for word, box in zip(words, boxes, strict=True)
    ):
        return replacement
    return None


def _confirm_margin(doc, candidates):
    if not candidates or time_up(doc):
        return ()
    try:
        readings = doc._crnn.read_many([job.crop for job, _ in candidates])
    except ValueError:
        return ()
    if len(readings) != len(candidates) or time_up(doc):
        return ()
    accepted = []
    for (job, replacement), reading in zip(candidates, readings, strict=True):
        words = reading.text.split() if reading else []
        # Require the logical clause form from CRNN. A leading dot can be a decimal point.
        if (words and words[0] == replacement
                and words[1:] == [w.text for w in job.edit.witnesses]):
            accepted.append((job, replacement))
    return accepted


def review(doc, engine, blocks, sources, image, scale, page, *, numbers=None) -> tuple[int, int]:
    """Return the number of corroborated edits and the non-space character change."""
    jobs, stops, domains = [], [], []
    guides = _clause_guides(blocks, sources)
    for block in blocks:
        if (block.ocr or {}).get("engine") != "crnn":
            continue
        for line in block.lines or ():
            if len(jobs) == MAX_CROPS or time_up(doc):
                break
            source = sources.get(id(line))
            if source is None or line._inserted:
                continue
            if edit := nominate(source, line.text) or (guides and _missing_clause(source, line.text, guides)):
                if located := _crop(image, edit):
                    jobs.append(Job(block, line, source, edit, *located))
                    continue
            if len(stops) < MAX_CROPS and (edit := _terminal_stop(image, block, line, source, sources, guides)):
                if located := _crop(image, edit):
                    stops.append(Job(block, line, source, edit, *located))
                    continue
            if (not line.number_boxes and len(jobs) + len(stops) + len(domains) < MAX_CROPS
                    and (edit := _domain_case(source, line.text))):
                if located := _crop(image, edit):
                    domains.append(Job(block, line, source, edit, *located))

    # Leave the original review requests first within the per-page budget.
    jobs.extend(stops[:MAX_CROPS - len(jobs)])
    jobs.extend(domains[:MAX_CROPS - len(jobs)])
    gaps = []
    if RECOVER_LIST_GAPS and len(jobs) < MAX_CROPS and getattr(numbers, "lang", None) == "eng" and not time_up(doc):
        gaps = list(list_gaps.candidates(blocks, sources, image, {id(job.line) for job in jobs}, MAX_CROPS - len(jobs)))
    if not (jobs or gaps) or time_up(doc):
        return 0, 0
    doc._ocr_engines["admin_marks_review", page] = True
    try:
        results = engine.recognize_line_batch([job.crop for job in jobs], round(scale * 72)) if jobs else []
    except OcrUnavailable:
        return 0, 0
    if len(results) != len(jobs) or time_up(doc):
        return 0, 0
    accepted, margin = [], []
    for job, result in zip(jobs, results, strict=True):
        if replacement := _confirmed(job.edit, job.boxes, result):
            (margin if job.edit.replacement is None else accepted).append((job, replacement))
    accepted.extend(_confirm_margin(doc, margin))
    if gaps and not time_up(doc):
        for row, marker, margin, crop in list_gaps.confirm(doc, numbers, gaps, round(scale * 72)):
            start = len(row.line.text) - len(row.line.text.lstrip())
            end = start + (len(row.marker.text) if row.marker else 0)
            edit = Edit(start, end, marker, (row.anchor,), None if row.marker else margin)
            source = row.source
            if row.marker:
                source = replace(source, words=[replace(row.marker, text=marker), *source.words[1:]])
            accepted.append((Job(row.block, row.line, source, edit, crop, []), marker))
    touched, delta = {}, 0
    for job, replacement in accepted:
        block, line, edit = job.block, job.line, job.edit
        before = line.text[edit.start:edit.end]
        if edit.margin:
            replacement += " "
            if line.number_boxes is not None:
                line.number_boxes = [{**box, "start": box["start"] + len(replacement), "end": box["end"] + len(replacement)}
                                     for box in line.number_boxes if box["start"] >= edit.start]
        line.text = line.text[:edit.start] + replacement + line.text[edit.end:]
        line._align_words()
        if line.number_boxes is not None and not edit.margin:
            line.number_boxes = number_locations(line.text, job.source.words, lambda box: [v / scale for v in box])
        counts = touched.setdefault(id(block), (block, Counter()))[1]
        counts[before, replacement] += 1
        delta += len(replacement.rstrip()) - len(before)
    for block, counts in touched.values():
        block.text = "\n".join(line.text for line in block.lines)
        block.repairs.extend(repairs.record(repairs.OCR_ADMIN_MARKS, counts))
    return len(accepted), delta
