"""Digits written one to a box on a scanned form (``ocr_digit_boxes``): ID numbers, dates, phone and account numbers.

The box lines between the digits make OCR read a few of them, or none. A single row of equal boxes is found by its
lines, the digits are set side by side without them, as one printed number, and that number is read three times. It is
written only with a digit for every filled box, and when all three readings are the same; two are enough for nine
digits that pass the check digit of an Israeli ID. Nine digits that do not are written when all three agree, and
reported for checking. Otherwise the page's own reading stays and ``unread`` says where the boxes are: a digit is never
guessed.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, replace

from heocr.ocr.tesseract import OcrLine, OcrResult, OcrUnavailable, OcrWord
from heocr.ocr.tickboxes import _blobs, _edges, _ink, _rtl, _runs, _whole

MIN_BOXES = 5
CELL_PT = (9.0, 30.0)  # height and width of a box
SHAPE = (0.5, 1.5)  # its width over its height
EVEN = 0.14  # the boxes' widths differ from the usual one by at most this share
LINE_INK = 0.85  # share of a dividing line that is drawn
FILLED = 0.012  # share of ink in a box that holds something
LINE_PSM = 7
NEAR_PT = 90.0  # the number joins a line at most this far from it


@dataclass
class DigitBoxes:
    bbox: tuple[int, int, int, int]  # pixels, top-left origin
    cells: list[tuple[int, int]]  # each box's inner (first, end) column
    inner: tuple[int, int]  # the boxes' inner rows
    text: str | None = None  # the number, or None when it is not certain
    readings: tuple[str, ...] = ()
    check: bool = True  # False: nine digits whose last one does not check the others


def _goes_on(mask, box, usual: float, drift: int, slack: int) -> bool:
    """Whether the boxes' lines, however broken, go on past an end of the row."""
    import numpy as np

    x0, y0, x1, y1 = box
    on, loose = round(1.3 * usual), drift + slack
    for side in (slice(max(0, x0 - on), max(0, x0 - slack)), slice(x1 + slack, x1 + on)):
        for y in (y0, y1 - 1):
            line = mask[max(0, y - loose):y + loose + 1, side]
            if line.size and line.any(axis=0).mean() > 0.3 and _longest(line.any(axis=0)) > 0.18 * usual:
                return True
        body = mask[y0 + loose:y1 - loose, side]
        if body.size:
            near = np.maximum.reduce([body, np.roll(body, 1, axis=1), np.roll(body, -1, axis=1)])
            if near.mean(axis=0).max() > 0.75:
                return True
    return False


def _longest(flags) -> int:
    run = best = 0
    for flag in flags.tolist():
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def _even(values, usual: float) -> bool:
    return all(abs(v - usual) <= max(2.0, EVEN * usual) for v in values)


def _next_box(mask, row, step: float, slack: int) -> bool:
    """Whether another box, or what is left of one, stands where the row of separate boxes would go on."""
    for end, way in ((row[0], -1), (row[-1], 1)):
        x0, y0, x1, y1 = end[0] + round(way * step), end[1], end[2] + round(way * step), end[3]
        if x0 < 0 or x1 > mask.shape[1]:
            continue
        sides = [mask[y0:y1, max(0, x0 - slack):x0 + slack + 1].any(axis=1).mean(), mask[y0:y1, max(0, x1 - slack - 1):x1 + slack].any(axis=1).mean(),
                 mask[max(0, y0 - slack):y0 + slack + 1, x0:x1].any(axis=0).mean(), mask[max(0, y1 - slack - 1):y1 + slack, x0:x1].any(axis=0).mean()]
        if sum(side > 0.5 for side in sides) >= 2:
            return True
    return False


def _apart(mask, dpi: float, slack: int) -> list[DigitBoxes]:
    """Rows of separate boxes, alike and evenly spaced."""
    from statistics import median

    pt = dpi / 72
    edges = _edges(_runs(mask, round(CELL_PT[0] * pt), round(CELL_PT[1] * pt), gap=max(1, round(0.007 * dpi))), slack)
    boxes = []
    for i, (top, top_end, first, end) in enumerate(edges):
        for low, low_end, low_first, low_last in edges[i + 1:]:
            tall = low_end + 1 - top
            if tall > CELL_PT[1] * pt:
                break
            if tall < CELL_PT[0] * pt or abs(low_first - first) > slack or abs(low_last - end) > slack:
                continue
            x0, x1 = min(first, low_first), max(end, low_last)
            band = slack + 1
            if (not SHAPE[0] <= (x1 - x0) / tall <= SHAPE[1] or max(top_end - top, low_end - low) > 0.2 * tall
                    or min(mask[top:low_end, x0:x0 + band].any(axis=1).mean(), mask[top:low_end, x1 - band:x1].any(axis=1).mean()) < LINE_INK):
                continue
            boxes.append((x0, top, x1, low_end + 1, top_end, low))
            break
    rows, used = [], set()
    boxes.sort(key=lambda b: b[0])
    for i, box in enumerate(boxes):
        if i in used:
            continue
        row = [box]
        for j in range(i + 1, len(boxes)):
            a, b = row[-1], boxes[j]
            wide = a[2] - a[0]
            if b[0] - a[2] > 0.7 * wide:
                break
            if (b[0] > a[2] - 2 and abs(b[1] - a[1]) <= 2 * slack and abs((b[2] - b[0]) - wide) <= max(2, EVEN * wide)
                    and abs((b[3] - b[1]) - (a[3] - a[1])) <= max(3, EVEN * (a[3] - a[1]))):
                row.append(b)
                used.add(j)
        steps = [b[0] - a[0] for a, b in zip(row, row[1:])]
        if len(row) < MIN_BOXES or not _even(steps, median(steps)):
            continue
        whole = (row[0][0], min(b[1] for b in row), row[-1][2], max(b[3] for b in row))
        if _next_box(mask, row, median(steps), slack):
            continue  # a box of the row was not found: part of a number is no number
        rim = max(2, round(median(b[4] - b[1] for b in row)) + 2)
        rows.append(DigitBoxes(whole,
                               [(b[0] + rim, b[2] - rim) for b in row], (max(b[4] for b in row) + 1, min(b[5] for b in row))))
    return rows


def _long_lines(mask, dpi: float, slack: int) -> list[tuple[list[tuple[int, int]], int, int]]:
    """Long level lines as ``(pieces, first, end)``: a tilted one comes in pieces, each a little higher than the last."""
    pieces = _edges(_runs(mask, round(0.5 * CELL_PT[0] * dpi / 72), mask.shape[1], gap=max(2, round(0.008 * dpi))), slack)
    pieces = sorted((first, end, top, bottom) for top, bottom, first, end in pieces if bottom - top <= 0.04 * dpi)
    lines: list[list] = []
    for first, end, top, bottom in pieces:
        best = None
        for line in lines:
            last_end, last_top, last_bottom = line[-1][1], line[-1][2], line[-1][3]
            if -0.5 * (line[-1][1] - line[-1][0]) <= first - last_end <= 3 * slack and end > last_end and top <= last_bottom + 2 and bottom >= last_top - 2:
                if best is None or abs(first - last_end) < abs(first - best[-1][1]):
                    best = line
        (lines.append([(first, end, top, bottom)]) if best is None else best.append((first, end, top, bottom)))
    return [([(f, t) for f, _, t, _ in line], line[0][0], line[-1][1]) for line in lines]


def _combs(mask, dpi: float, slack: int) -> list[DigitBoxes]:
    """Rows whose boxes are open at the top: a line with short strokes standing on it, evenly spaced."""
    from statistics import median

    import numpy as np

    pt, found = dpi / 72, []
    for pieces, first, end in _long_lines(mask, dpi, slack):
        if end - first < MIN_BOXES * CELL_PT[0] * pt:
            continue
        reach = round(1.5 * CELL_PT[1] * pt)
        level = np.zeros(end - first, dtype=int)  # the line's upper side, column by column
        for at, top in pieces:
            level[max(0, at - first):] = top
        line_top, line_end = int(level.min()), int(level.max()) + max(2, round(0.01 * dpi))
        if line_top - reach < 0:
            continue
        rows = level[None, :] - slack + 2 - np.arange(1, reach + 1)[:, None]
        above = mask[np.clip(rows, 0, None), np.arange(first, end)[None, :]]
        # Wide by a pixel either way, so that a slight tilt does not end a stroke.
        wide = above.copy()
        wide[:, 1:] |= above[:, :-1]
        wide[:, :-1] |= above[:, 1:]
        stands = np.where(wide.all(axis=0), above.shape[0], wide.argmin(axis=0))
        at = np.flatnonzero(stands >= 3.0 * pt)
        if len(at) < MIN_BOXES:
            continue
        groups = [g for g in np.split(at, np.flatnonzero(np.diff(at) > 2) + 1) if len(g) <= 0.03 * dpi + 2]
        middles = [int(g.mean()) for g in groups]
        heights = [int(stands[g].max()) for g in groups]
        steps = np.diff(middles)
        if len(groups) < MIN_BOXES + 1 or not _even(steps, median(steps)):
            continue
        pitch, tall = float(median(steps)), float(median(heights))
        if not CELL_PT[0] * pt <= pitch <= CELL_PT[1] * pt or tall > 0.8 * pitch or not all(0.6 * tall <= h <= 1.5 * tall for h in heights):
            continue
        if middles[0] > 2 * slack + 2 or (end - first) - middles[-1] > 2 * slack + 2:
            continue
        top = max(0, line_top - round(1.4 * pitch))
        cells = [(first + int(a[-1]) + 1, first + int(b[0])) for a, b in zip(groups, groups[1:])]
        if _goes_on(mask, (first, line_top - round(tall), end, line_end), pitch, 2, slack):
            continue
        found.append(DigitBoxes((first, top, end, line_end + 1), cells, (top, line_top - 1)))
    return found


def find_rows(image, dpi: float, *, ink=None) -> list[DigitBoxes]:
    """The single rows of equal boxes, top to bottom: sharing their sides, apart, or open at the top."""
    import numpy as np

    mask = _ink(image, dpi) if ink is None else ink
    if mask.mean() > 0.2:
        return []
    pt = dpi / 72
    slack = max(3, round(0.015 * dpi))
    drift = max(2, round(0.01 * dpi))  # a slight tilt moves a long line to other pixel rows
    thick = mask.copy()
    for k in range(1, drift + 1):
        thick[k:] |= mask[:-k]
        thick[:-k] |= mask[k:]
    edges = _edges(_runs(thick, round(MIN_BOXES * CELL_PT[0] * pt), mask.shape[1], gap=max(2, round(0.012 * dpi))), 2 * slack)
    found: list[DigitBoxes] = []
    edges = [(a + drift, max(a + drift, b - drift), c, d) for a, b, c, d in edges]
    for i, (top, top_end, first, end) in enumerate(edges):
        for low, low_end, low_first, low_last in edges[i + 1:]:
            tall = low - top
            if tall > CELL_PT[1] * pt:
                break
            if tall < CELL_PT[0] * pt or abs(low_first - first) > 3 * slack or abs(low_last - end) > 3 * slack:
                continue
            x0, x1 = min(first, low_first), max(end, low_last)
            body = mask[top_end + drift:low - drift, x0:x1]
            if body.shape[0] < 8:
                continue
            drawn = np.flatnonzero(body.mean(axis=0) >= LINE_INK)
            if len(drawn) < MIN_BOXES:
                continue
            groups = np.split(drawn, np.flatnonzero(np.diff(drawn) > 2) + 1)
            lines = [(int(g[0]), int(g[-1]) + 1) for g in groups]
            cells = [(a[1], b[0]) for a, b in zip(lines, lines[1:]) if b[0] - a[1] > 3]
            if len(cells) < MIN_BOXES or len(cells) != len(lines) - 1 or lines[0][0] > 2 * slack or x1 - x0 - lines[-1][1] > 2 * slack:
                continue
            widths = np.array([b - a for a, b in cells])
            usual = float(np.median(widths))
            if np.abs(widths - usual).max() > max(2.0, EVEN * usual) or not SHAPE[0] <= usual / tall <= SHAPE[1]:
                continue
            reach = max(4, round(0.02 * dpi))  # a table's lines go on above or below the row
            above, below = mask[max(0, top - reach - 3):max(0, top - 3), x0:x1], mask[low_end + 4:low_end + 4 + reach, x0:x1]
            inner_lines = lines[1:-1]
            if any(band.shape[0] and sum(band[:, a:b].any(axis=1).mean() > 0.8 for a, b in inner_lines) > 0.4 * len(inner_lines) for band in (above, below)):
                continue
            if _goes_on(mask, (x0, top, x1, low_end + 1), usual, drift, slack):
                continue  # a line is broken there: part of a number is no number
            box = (x0, top, x1, low_end + 1)
            if any(f.bbox[0] < x1 and x0 < f.bbox[2] and f.bbox[1] < box[3] and top < f.bbox[3] for f in found):
                continue
            found.append(DigitBoxes(box, [(x0 + a, x0 + b) for a, b in cells], (top_end + 1, low)))
    for row in [*_apart(mask, dpi, slack), *_combs(mask, dpi, slack)]:
        x0, top, x1, bottom = row.bbox
        if not any(f.bbox[0] < x1 and x0 < f.bbox[2] and f.bbox[1] < bottom and top < f.bbox[3] for f in found):
            found.append(row)
    return sorted(found, key=lambda f: (f.bbox[1], f.bbox[0]))


def _runs_in(mark, width: int, height: int) -> bool:
    """Whether a mark that touches the cell's edge reaches well into the cell: more than what is left of a line."""
    x0, y0, x1, y1 = mark
    return (min(x1, 0.8 * width) - max(x0, 0.2 * width) > 0.18 * width and min(y1, 0.85 * height) - max(y0, 0.15 * height) > 0.06 * height)


def _side_by_side(image, row: DigitBoxes, dpi: float):
    """``(the row's contents as one line of print, the filled boxes)``: no box lines, close together, on fresh paper.
    ``(None, None)`` when a mark runs into a box's line, and ``(None, [])`` when nothing is filled in."""
    import numpy as np
    from PIL import Image

    gray = image.convert("L")
    mask = _ink(gray.crop(row.bbox), dpi)
    top, bottom = row.inner
    inset = max(2, round(0.006 * dpi))
    tall = bottom - top - 2 * inset
    patch = gray.crop(row.bbox)
    paper = int(np.percentile(np.asarray(patch), 80))
    pieces, filled = [], []
    for k, (a, b) in enumerate(row.cells):
        a, b = a + inset, b - inset
        ink = mask[top + inset - row.bbox[1]:bottom - inset - row.bbox[1], a - row.bbox[0]:b - row.bbox[0]]
        if not ink.size or ink.mean() < FILLED:
            continue
        height, width = ink.shape
        marks = [m for m in _blobs(ink, 1) if (m[2] - m[0]) * (m[3] - m[1]) >= 0.004 * height * width]
        loose = [m for m in marks if m[0] > 0 and m[1] > 0 and m[2] < width and m[3] < height]
        whole = loose if any(m[3] - m[1] >= 0.2 * height for m in loose) else []  # a 2 whose foot came off is two marks
        if any(_runs_in(m, width, height) for m in marks if m not in loose):
            return None, None  # part of what stands in the box touches its line: no telling what is missing
        if not whole:
            if ink[height // 4:3 * height // 4, width // 4:3 * width // 4].mean() >= FILLED:
                return None, None  # something runs over the box's line: no telling what it is
            continue
        x0, y0 = min(m[0] for m in whole), min(m[1] for m in whole)
        x1, y1 = max(m[2] for m in whole), max(m[3] for m in whole)
        piece = Image.new("L", (x1 - x0 + 4, tall), paper)  # only the mark itself; what is left of the lines is not
        piece.paste(gray.crop((a + x0 - 1, top + inset + y0 - 1, a + x1 + 1, top + inset + y1 + 1)), (1, y0 - 1))
        pieces.append(piece)
        filled.append(k)
    if not pieces:
        return None, filled
    gap, pad = max(3, round(0.11 * tall)), round(0.5 * tall)
    line = Image.new("L", (sum(p.width + gap for p in pieces) + 2 * pad, tall + 2 * pad), paper)
    x = pad
    for piece in pieces:
        line.paste(piece, (x, pad))
        x += piece.width + gap
    return line, filled


def _check_digit_holds(number: str) -> bool:
    """Nine digits are nearly always an Israeli ID or company number, whose last digit checks the rest."""
    if len(number) != 9:
        return True
    total = 0
    for i, ch in enumerate(number):
        value = int(ch) * (1 + i % 2)
        total += value // 10 + value % 10
    return total % 10 == 0


def read_rows(engines, image, dpi: float, stop=lambda: False, *, ink=None) -> list[DigitBoxes]:
    """The rows of digit boxes with the number in each, where it is certain. ``engines``: gives the readers for one line of
    print; asked only when there is a row."""
    from PIL import Image

    out, rows = [], find_rows(image, dpi, ink=ink)
    engines = engines() if rows else ()
    for row in rows:
        if stop():
            break
        line, filled = _side_by_side(image, row, dpi)
        if line is None:
            if filled is None:
                out.append(row)  # something is written there
            continue
        smaller = line.resize((max(1, round(line.width * 0.62)), max(1, round(line.height * 0.62))), Image.Resampling.LANCZOS)
        readings = []
        for engine, crop, at in ((engines[0], line, dpi), (engines[-1], line, dpi), (engines[0], smaller, 0.62 * dpi)):
            try:
                result = engine.recognize(crop, dpi=round(at), psm=LINE_PSM)
            except OcrUnavailable:
                readings.append("")
                continue
            readings.append("".join(re.sub(r"[^\w$€£&@?]", "", l.text) for l in result.lines))
        usual, votes = Counter(readings).most_common(1)[0]
        digits = re.fullmatch(r"[0-9]+", usual) is not None
        checked = digits and len(usual) == 9 and _check_digit_holds(usual)
        sure = digits and votes >= (2 if checked else 3) and len(usual) == len(filled)
        text = None
        if sure:
            text = "".join((" " if k and filled[k] != filled[k - 1] + 1 else "") + ch for k, ch in enumerate(usual))
        out.append(replace(row, text=text, readings=tuple(readings), check=not (text and len(usual) == 9 and not checked)))
    return out


def without_rows(image, rows: list[DigitBoxes], dpi: float):
    """A copy of the image with the rows that were read painted over with their paper."""
    import numpy as np
    from PIL import ImageDraw

    rows = [r for r in rows if r.text is not None]
    if not rows:
        return image
    gray = np.asarray(image.convert("L"))
    cleaned = image.copy() if image.mode in ("L", "RGB") else image.convert("RGB")
    pen, pad = ImageDraw.Draw(cleaned), max(2, round(0.01 * dpi))
    for row in rows:
        x0, y0, x1, y1 = row.bbox
        level = int(np.percentile(gray[max(0, y0 - 4 * pad):y1 + 4 * pad, max(0, x0 - 4 * pad):x1 + 4 * pad], 80))
        pen.rectangle((x0 - pad, y0 - pad, x1 + pad, y1 + pad), fill=level if cleaned.mode == "L" else (level,) * 3)
    return cleaned


def put_back(result: OcrResult, rows: list[DigitBoxes], dpi: float, *, place=lambda box: box) -> OcrResult:
    """The reading with each certain number as a word at its place in its line, or as a line of its own."""
    lines = list(result.lines)
    for row in rows:
        if row.text is None:
            continue
        x0, y0, x1, y1 = place(row.bbox)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        word = OcrWord(row.text, [float(v) for v in row.bbox], 90.0, inserted=True)
        near = [(max(0.0, a - x1, x0 - c), i) for i, line in enumerate(lines)
                if _whole(line) for a, b, c, d in (place(line.bbox),)
                if b - 0.25 * (y1 - y0) <= cy <= d + 0.25 * (y1 - y0) and d - b <= 2 * (y1 - y0)]
        near = [n for n in near if n[0] <= NEAR_PT * dpi / 72]
        if not near:
            lines.append(OcrLine(row.text, list(word.bbox), [90.0], words=[word]))
            continue
        i = min(near)[1]
        line = lines[i]
        rtl = _rtl(line)
        at = next((k for k, w in enumerate(line.words)
                   if ((w.bbox[0] + w.bbox[2]) / 2 < cx if rtl else (w.bbox[0] + w.bbox[2]) / 2 > cx)), len(line.words))
        words = [*line.words[:at], word, *line.words[at:]]
        x0, y0, x1, y1 = row.bbox
        lines[i] = replace(line, text=" ".join(w.text for w in words), words=words,
                           confidences=[*line.confidences[:at], 90.0, *line.confidences[at:]],
                           bbox=[min(line.bbox[0], x0), min(line.bbox[1], y0), max(line.bbox[2], x1), max(line.bbox[3], y1)])
    return replace(result, lines=lines)


def is_row(table, rows: list[DigitBoxes], scale: float) -> bool:
    """Whether a ruled table (points) is one of the rows that were read: its cells are digits, not a table's."""
    return any(r.text is not None and all(abs(t * scale - v) <= 0.12 * (r.bbox[2] - r.bbox[0]) for t, v in zip(table, r.bbox)) for r in rows)
