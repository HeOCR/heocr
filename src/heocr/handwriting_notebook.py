"""Handwritten rows along notebook rules, in source coordinates."""

from __future__ import annotations

import json
import math
import sys

import numpy as np

from heocr import worksheet
from heocr.handwriting_page import TextLine
from heocr.handwriting_ruled import WIDTH, RuledSegmenter, _trace


def _ridges(gray, *, faint=False):
    above = worksheet.extreme(gray, 5, axis=0, origin=2)
    below = worksheet.extreme(gray, 5, axis=0, origin=-2)
    contrast = np.minimum(above, below) - gray
    if faint:
        return np.clip((contrast - 2) / 7, 0, 1)
    return np.clip((contrast - 5) / 18, 0, 1)


def _gap(gray, xs, guide, pitch):
    """Find the trough after writing that straddles a guide, before the next row."""
    offsets = np.arange(-3, round(.43 * pitch))
    y = np.interp(np.arange(WIDTH), xs, guide)
    band = worksheet.sample_rows(gray, y + offsets[:, None]).astype(np.float32)
    paper = band.max(0)
    ink = (paper - band > 65) & (paper > .65 * np.median(paper))
    counts = ink[:, WIDTH // 12:-WIDTH // 12].sum(1)
    # With no crossing, keep a narrow clearance on either side of the guide.
    if counts[:6].max() < 6 or counts[:6].max() > .48 * WIDTH:
        return 0
    density = np.convolve(counts, [1, 2, 1], mode="valid")
    return int(offsets[1:-1][np.argmin(density + np.abs(offsets[1:-1]) * .5)])


def _pale_strokes(band, paper, ink, pitch):
    """Look for a faint pen across several rows of pixels, away from either ruling."""
    margin = max(2, round(.12 * pitch))
    # A pale echo on its own might be writing on the reverse.
    if ink[margin:-margin].sum() < 12:
        return None
    contrast = paper - band
    pale = (contrast > np.maximum(24, paper * .15)) & (paper > .65 * np.median(paper))
    body = pale[margin:-margin]
    # Neither a single rule nor a scattering of flecks is a word.
    density = body.sum(1)
    if (np.count_nonzero(density > 12) < .22 * pitch or (density > .45 * WIDTH).any()
            or density.sum() < 180 or ink.sum() >= .4 * pale.sum()):
        return None
    cols = body.sum(0) >= 3
    if cols.sum() < 2 * pitch:
        return None
    pale[:, ~cols] = False
    return ink | pale


def _band(gray, xs, guide, pitch, factor, previous, current):
    """Project dark ink in guide-relative coordinates, ignoring the rules themselves."""
    cols = np.arange(WIDTH)
    base = np.interp(cols, xs, guide)
    start = previous + (1 if previous else 3) - round(pitch)
    stop = current if current else -2
    offsets = np.arange(start, stop)
    pos = base + offsets[:, None]
    band = worksheet.sample_rows(gray, pos).astype(np.float32)
    # sample_rows pads with white. Outside the photo that white cannot be
    # evidence of brighter paper beside the last strip of shadow.
    paper = np.where((pos >= 0) & (pos <= len(gray) - 1), band, 0).max(axis=0)
    ink = (paper - band > 60) & (paper > .65 * np.median(paper))
    args = xs, base, offsets, len(gray), pitch, factor
    line, vote = _ink_line(ink, *args)
    pale = _pale_strokes(band, paper, ink, pitch)
    if pale is None:
        return line, vote, line
    expanded, _ = _ink_line(pale, *args)
    return line, vote, expanded or line


def _ink_line(ink, xs, base, offsets, height, pitch, factor):
    start, stop = offsets[0], offsets[-1] + 1
    rows = np.flatnonzero(ink.sum(axis=1) >= 4)
    active = np.flatnonzero(ink.sum(axis=0) >= 2)
    if len(rows) < .14 * pitch or len(active) < 12:
        return None, False

    # The bottoms of adjacent groups of pen strokes vary even along a straight
    # rule. Printed rows, including open tables without dividers, sit level.
    bottoms = np.where(ink, np.arange(len(ink))[:, None], -1).max(0)
    bottoms = bottoms.reshape(50, -1).max(1)
    bottoms = bottoms[bottoms >= 0]
    spread = np.percentile(bottoms, 80) - np.percentile(bottoms, 20)
    cursive = len(bottoms) >= 7 and spread >= max(3, .08 * len(rows))

    left, right = max(0, active[0] - 6), min(WIDTH - 1, active[-1] + 6)
    xx = np.r_[left, xs[(xs > left) & (xs < right)], right]
    top, bottom = max(start, offsets[rows[0]] - 4), min(stop, offsets[rows[-1]] + 4)

    def points(offset):
        yy = np.clip(base[xx] + offset, 0, height - 1)
        return tuple((float(x * factor), float(y * factor)) for x, y in zip(xx, yy))

    return TextLine(points(bottom), points(top) + points(bottom)[::-1]), cursive


def _regular_guides(guides, coverage, stats):
    """Repair isolated breaks in an otherwise regular sequence of guides."""
    gaps = np.diff(guides, axis=0)
    pitch = stats["pitch"]
    if not stats["pitch_min"] <= pitch <= stats["pitch_max"]:
        return None
    # A short underline or JPEG ringing can trace like an extra rule.
    # Discard it only between two stronger guides one regular pitch apart.
    coverage = np.asarray(coverage)
    extra = (coverage[1:-1] < .75 * np.minimum(coverage[:-2], coverage[2:])) & (
        np.max(abs((guides[2:] - guides[:-2]) / pitch - 1), axis=1) <= stats["deviation_max"])
    stats["extra"] = int(extra.sum())
    if extra.any():
        if extra.mean() > .15:
            return None
        guides = np.delete(guides, np.flatnonzero(extra) + 1, axis=0)
        gaps = np.diff(guides, axis=0)
    # Pen strokes can hide a guide. Bisect an isolated double interval
    # only when its two bounding rules agree across the entire width.
    missed = np.max(abs(gaps / pitch - 2), axis=1) <= stats["deviation_max"]
    stats["interpolated"] = int(missed.sum())
    if missed.any():
        if missed.mean() > .15 or (missed[:-1] & missed[1:]).any():
            return None
        guides = np.insert(guides, np.flatnonzero(missed) + 1, guides[:-1][missed] + gaps[missed] / 2, axis=0)
        gaps = np.diff(guides, axis=0)
    stats["deviation"] = float(abs(gaps - pitch).max() / pitch)
    if stats["deviation"] > stats["deviation_max"]:
        return None
    return guides


def _row_centres(counts, gaps, stats):
    """Estimate row spacing from recurring ink peaks and multiples of the visible ruling."""
    profile = np.convolve(counts, np.ones(7) / 7, mode="same")
    centred = profile - profile.mean()
    corr = np.correlate(centred, centred, mode="full")[len(profile) - 1:]
    if corr[0] <= 0:
        return []
    pitches = np.arange(32, 121)
    steps = gaps[:, None] / pitches
    agreement = (abs(steps - np.maximum(1, np.rint(steps))) < .2).mean(0)
    best = np.argmax(corr[pitches] / corr[0] + .35 * agreement)
    pitch = int(pitches[best])
    stats.update(ink_pitch=pitch, agreement=float(agreement[best]), agreement_min=.5)
    if stats["agreement"] < stats["agreement_min"]:
        return []

    # Suppress multiple peaks from individual letters or underlining, while
    # allowing the distance to vary where the pen crosses a printed guide.
    radius = round(.35 * pitch)
    kernel = np.exp(-.5 * (np.arange(-radius, radius + 1) / (.14 * pitch)) ** 2)
    density = np.convolve(counts, kernel / kernel.sum(), mode="same")
    peaks = np.flatnonzero((density == worksheet.extreme(density, 7))
                           & (density > max(4, .06 * np.percentile(density, 95))))
    rows = []
    for peak in peaks[np.argsort(density[peaks])[::-1]]:
        if all(abs(peak - row) > .49 * pitch for row in rows):
            rows.append(peak)
    return sorted(rows)


def _project_pen(image, gray, xs, guides, stats):
    """Use the pen strokes themselves where too few guides survived the scan."""
    height = len(gray)
    stats["projection"] = 1
    # A sparse grid alone is weak evidence. Require blue pen throughout
    # the writing area. Ignore the dark desk beside a photographed sheet.
    rgb = np.asarray(image.resize((WIDTH, height)).convert("RGB"), dtype=np.int16)
    dark = gray < 180
    blue = dark & (rgb[:, :, 2] - rgb[:, :, 0] > 17) & (rgb[:, :, 2] - rgb[:, :, 1] > 10)
    middle = np.s_[:, WIDTH // 6:-WIDTH // 6]
    stats.update(blue_share=float(blue[middle].sum() / max(1, dark[middle].sum())), blue_min=.35)
    if stats["blue_share"] < stats["blue_min"]:
        return []
    # Project parallel to the median visible rule, in the same coordinates
    # as the ordinary guide-following crop. Do not rotate the original.
    slope = np.median((guides[:, -1] - guides[:, 0]) / (xs[-1] - xs[0]))
    y, x = np.nonzero(blue)
    row = np.rint(y - slope * (x - WIDTH / 2)).astype(int)
    valid = (row >= 0) & (row < height)
    ink = np.zeros_like(dark)
    ink[row[valid], x[valid]] = True
    counts = ink.sum(1)
    centres = _row_centres(counts, np.diff(np.median(guides, axis=1)), stats)
    stats.update(ink_rows=len(centres), ink_rows_min=10)
    if len(centres) < stats["ink_rows_min"]:
        return []
    pitch = stats["ink_pitch"]
    stats["ink_span"] = float((centres[-1] - centres[0]) / height)
    if stats["ink_span"] < stats["span_min"] or not .76 * pitch <= np.median(np.diff(centres)) <= 1.3 * pitch:
        return []

    # Separate neighbouring lines at a local trough. Never extrapolate a
    # stack of unobserved rules through the unwritten part of a page.
    smooth = np.convolve(counts, [1, 2, 1], mode="same")
    cuts = [0]
    for a, b in zip(centres, centres[1:]):
        pad = round(.2 * (b - a))
        area = np.arange(a + pad, b - pad + 1)
        cuts.append(int(area[np.argmin(smooth[area] + abs(area - (a + b) / 2))]))
    cuts.append(height)
    lines, votes = [], 0
    for i, centre in enumerate(centres):
        start = max(cuts[i], centre - round(.7 * pitch))
        stop = min(cuts[i + 1], centre + round(.7 * pitch))
        base = centre + slope * (np.arange(WIDTH) - WIDTH / 2)
        line, cursive = _ink_line(ink[start:stop], xs, base, np.arange(start, stop) - centre,
                                 height, pitch, image.width / WIDTH)
        if line is not None:
            lines.append(line)
            votes += int(cursive)
    return _supported(lines, votes, stats)


def _supported(lines, votes, stats):
    stats.update(bands=len(lines), votes=votes, score=votes / max(1, len(lines)))
    if stats["projection"] and len(lines) < stats["ink_rows_min"]:
        return []
    return lines if votes >= max(stats["votes_min"], stats["score_min"] * len(lines)) else []


def notebook_lines(image, stats=None):
    """Follow regular guides or, with partial ruling, corroborate them with repeated blue ink rows."""
    if stats is None:
        stats = {}
    stats.update(width=image.width, height=image.height, guides_min=8, projection_min=6, projection=0, span_min=.6,
                 pitch_min=22, pitch_max=140, width_min=.55, deviation_max=.22, margin_max=.18, contrast_max=70,
                 score_min=.6, votes_min=5, score=-1)
    height = round(image.height * WIDTH / image.width)
    if image.width < 480 or not 800 <= height <= 1900:
        return []
    gray = np.asarray(image.convert("L").resize((WIDTH, height)), dtype=np.float32)
    # A notebook margin is often blank paper. Probe inside it, then fit
    # the supported section rather than trusting extrapolated end points.
    xs, raw, strength = _trace(_ridges(gray, faint=True), 312)
    widths = (strength > .35).mean(1)
    guides, coverage = [], []
    for trace, support, width in zip(raw, strength, widths, strict=True):
        if width < stats["width_min"]:
            continue
        good = support > .35
        line = np.polyval(np.polyfit(xs[good], trace[good], 1), xs)
        if np.median(abs(trace[good] - line[good])) < 2:
            guides.append(line)
            coverage.append(width)
    guides = np.asarray(guides)
    stats.update(anchors=len(raw), guides=len(guides), best_width=float(widths.max(initial=0)))
    if len(guides) < stats["projection_min"] and not stats.get("diagnostic"):
        return []
    # One pale stroke near an edge can be a notebook margin. An internal
    # divider, a dark stroke or more than one vertical rule still vetoes it.
    ys, paths, strength = _trace(_ridges(gray.T), height // 2)
    vertical = paths[(strength > .45).mean(1) > .4]
    stats.update(vertical=len(vertical), margin=0)
    if len(vertical) == 1:
        x = np.rint(vertical[0]).astype(int).clip(2, WIDTH - 3)
        contrast = gray[ys, x - 2] / 2 + gray[ys, x + 2] / 2 - gray[ys, x]
        stats.update(vertical_x=float(np.median(x) / WIDTH), vertical_contrast=float(np.median(contrast)))
        edge = min(stats["vertical_x"], 1 - stats["vertical_x"])
        if edge < stats["margin_max"] and stats["vertical_contrast"] < stats["contrast_max"]:
            stats["margin"] = 1
    if len(vertical) > stats["margin"] or len(guides) < stats["projection_min"]:
        return []
    stats.update(pitch=float(np.median(np.diff(guides, axis=0))),
                 span=float(np.median(guides[-1] - guides[0]) / height))
    if len(guides) < stats["guides_min"] or stats["span"] < stats["span_min"]:
        return _project_pen(image, gray, xs, guides, stats)
    guides = _regular_guides(guides, coverage, stats)
    if guides is None:
        return []
    gaps = np.diff(guides, axis=0)
    lines = []
    votes = 0
    bands = []
    previous = 0
    steps = np.median(gaps, axis=1)
    stats["shifted"] = 0
    for guide, local in zip([*guides, guides[-1] + gaps[-1]], [steps[0], *steps, steps[-1]], strict=True):
        current = _gap(gray, xs, guide, local)
        stats["shifted"] += int(current > 0)
        line, cursive, expanded = _band(gray, xs, guide, local, image.width / WIDTH, previous, current)
        bands.append((line, expanded))
        previous = current
        if line is not None:
            lines.append(line)
            votes += int(cursive)
    # Only the original dark strokes can qualify a page as handwriting.
    if not _supported(lines, votes, stats):
        return []
    # Do not start or extend a run on faint evidence alone. A new row
    # needs a dark row on either side of it.
    recovered = []
    for i, (line, expanded) in enumerate(bands):
        between = (0 < i < len(bands) - 1
                   and bands[i - 1][0] is not None and bands[i + 1][0] is not None)
        if expanded is not None and (line is not None or between):
            recovered.append(expanded)
    if len(recovered) > len(lines):
        stats["recovered"] = len(recovered) - len(lines)
    return recovered


class NotebookSegmenter:
    """Reuse the guide-following crop, without the worksheet prompt mask."""

    name = "notebook"
    sha256 = None
    crop = staticmethod(RuledSegmenter.crop)

    def __init__(self, lines):
        self.lines = lines

    def segment(self, image):
        return self.lines


def probe(image, scale):
    """Independent geometry evidence for diagnostics, even when the code gate vetoes a trial."""
    from heocr.handwriting_page import _gate_score
    from heocr.pdf.ocrtables import image_rulings

    horizontal, vertical = image_rulings(image, scale)
    stats = dict(diagnostic=1, horizontal_rules=len(horizontal), vertical_rules=len(vertical))
    try:
        score, threshold = _gate_score(image.convert("L"))
        stats.update(geometry=score, geometry_min=threshold)
    except Exception:
        stats.update(geometry=-1, geometry_min=-1)
    notebook_lines(image, stats)
    return stats


def report(doc):
    """Only fixed keys and numeric measurements. Never print arbitrary signals, paths or text."""
    for page in doc.pages:
        tables = [b.cells for b in doc.blocks if b.page == page.index and b.cells]
        auto = page.signals.get("hw_page_auto", {})
        scores = auto.get("scores", {})
        values = dict(doc._hw_diagnostics.get(page.index, {}))
        values.update(page=page.index + 1, image_only=int(page.page_class == "T5"),
                      tables=len(tables), rows=sum(len(grid) for grid in tables),
                      cols=max((len(row) for grid in tables for row in grid), default=0),
                      notebook=int("handwriting_notebook" in page.flags), routed=int(bool(auto.get("routed"))),
                      print_veto=int(auto.get("veto") == "print"), print_confidence=auto.get("print_confidence"),
                      gate=auto.get("gate"), default=scores.get("default"), forced=scores.get("forced"),
                      rectified=scores.get("rectified"))
        numbers = {key: round(value, 4) if type(value) in (float, int) and math.isfinite(value) else -1
                   for key, value in values.items()}
        print("HEOCR_NOTEBOOK " + json.dumps(numbers, sort_keys=True), file=sys.stderr)
