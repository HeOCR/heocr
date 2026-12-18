"""Handwritten rows between full-width notebook rules, in source coordinates."""

from __future__ import annotations

import json
import math
import sys

import numpy as np

from heocr import worksheet
from heocr.handwriting_page import TextLine
from heocr.handwriting_ruled import WIDTH, RuledSegmenter, _trace


def _ridges(gray):
    above = worksheet.extreme(gray, 5, axis=0, origin=2)
    below = worksheet.extreme(gray, 5, axis=0, origin=-2)
    return np.clip((np.minimum(above, below) - gray - 5) / 18, 0, 1)


def _band(gray, xs, guide, pitch, factor):
    """Project dark ink in guide-relative coordinates, ignoring the rules themselves."""
    cols = np.arange(WIDTH)
    base = np.interp(cols, xs, guide)
    offsets = np.arange(-round(pitch) + 3, -2)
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
    top, bottom = max(3 - pitch, offsets[rows[0]] - 4), min(-2, offsets[rows[-1]] + 4)

    def points(offset):
        yy = np.clip(base[xx] + offset, 0, len(gray) - 1)
        return tuple((float(x * factor), float(y * factor)) for x, y in zip(xx, yy))

    return TextLine(points(bottom), points(top) + points(bottom)[::-1]), cursive


def notebook_lines(image, stats=None):
    """Abstain unless a regular run of guides spans most of a written page."""
    if stats is None:
        stats = {}
    stats.update(width=image.width, height=image.height, guides_min=8, span_min=.6, pitch_min=22,
                 pitch_max=140, width_min=.75, deviation_max=.22, score_min=.6, votes_min=5, score=-1)
    height = round(image.height * WIDTH / image.width)
    if image.width < 480 or not 800 <= height <= 1900:
        return []
    gray = np.asarray(image.convert("L").resize((WIDTH, height)), dtype=np.float32)
    xs, guides, strength = _trace(_ridges(gray), 168)
    guides = guides[(strength > .4).mean(1) >= .75]
    if stats.get("diagnostic"):
        _, _, v = _trace(_ridges(gray.T), height // 2)
        stats.update(anchors=len(strength), guides=len(guides), vertical=int(((v > .45).mean(1) > .4).sum()),
                     best_width=float((strength > .4).mean(1).max(initial=0)))
    if len(guides) < stats["guides_min"]:
        return []
    gaps = np.diff(guides, axis=0)
    pitch = np.median(gaps)
    stats.update(pitch=float(pitch), span=float(np.median(guides[-1] - guides[0]) / height))
    if not stats["pitch_min"] <= pitch <= stats["pitch_max"] or stats["span"] < stats["span_min"]:
        return []
    stats["deviation"] = float(abs(gaps - pitch).max() / pitch)
    if stats["deviation"] > stats["deviation_max"]:
        return []
    # Look along the other axis, including slanted dividers in phone photos.
    _, _, vertical = _trace(_ridges(gray.T), height // 2)
    if np.any((vertical > .45).mean(1) > .4):
        return []

    lines = []
    votes = 0
    # The first written row can be above the first rule. Allow a final
    # unruled strip underneath the last one too, but skip empty bands.
    steps = np.median(gaps, axis=1)
    for guide, local in zip([*guides, guides[-1] + gaps[-1]], [steps[0], *steps, steps[-1]], strict=True):
        line, cursive = _band(gray, xs, guide, local, image.width / WIDTH)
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
