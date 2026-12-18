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


def _band(gray, xs, guide, pitch, factor, previous, current):
    """Project dark ink in guide-relative coordinates, ignoring the rules themselves."""
    cols = np.arange(WIDTH)
    base = np.interp(cols, xs, guide)
    start = previous + (1 if previous else 3) - round(pitch)
    stop = current if current else -2
    offsets = np.arange(start, stop)
    band = worksheet.sample_rows(gray, base + offsets[:, None]).astype(np.float32)
    paper = band.max(axis=0)
    ink = (paper - band > 60) & (paper > .65 * np.median(paper))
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
        yy = np.clip(base[xx] + offset, 0, len(gray) - 1)
        return tuple((float(x * factor), float(y * factor)) for x, y in zip(xx, yy))

    return TextLine(points(bottom), points(top) + points(bottom)[::-1]), cursive


def _regular_guides(guides, coverage, height, stats):
    """Repair isolated breaks in an otherwise regular sequence of guides."""
    gaps = np.diff(guides, axis=0)
    pitch = np.median(gaps)
    stats.update(pitch=float(pitch), span=float(np.median(guides[-1] - guides[0]) / height))
    if not stats["pitch_min"] <= pitch <= stats["pitch_max"] or stats["span"] < stats["span_min"]:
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


def notebook_lines(image, stats=None):
    """Abstain unless a regular run of guides spans most of a written page."""
    if stats is None:
        stats = {}
    stats.update(width=image.width, height=image.height, guides_min=8, span_min=.6, pitch_min=22,
                 pitch_max=140, width_min=.55, deviation_max=.22, margin_max=.18, contrast_max=70,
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
    if len(guides) < stats["guides_min"] and not stats.get("diagnostic"):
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
    if len(vertical) > stats["margin"] or len(guides) < stats["guides_min"]:
        return []
    guides = _regular_guides(guides, coverage, height, stats)
    if guides is None:
        return []
    gaps = np.diff(guides, axis=0)
    lines = []
    votes = 0
    previous = 0
    steps = np.median(gaps, axis=1)
    stats["shifted"] = 0
    for guide, local in zip([*guides, guides[-1] + gaps[-1]], [steps[0], *steps, steps[-1]], strict=True):
        current = _gap(gray, xs, guide, local)
        stats["shifted"] += int(current > 0)
        line, cursive = _band(gray, xs, guide, local, image.width / WIDTH, previous, current)
        previous = current
        if line is not None:
            lines.append(line)
            votes += int(cursive)
    stats.update(bands=len(lines), votes=votes, score=votes / max(1, len(lines)))
    return lines if votes >= max(stats["votes_min"], stats["score_min"] * len(lines)) else []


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
