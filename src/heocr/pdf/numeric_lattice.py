"""Refine one dense numerical scan with a local, digest-checked linear model.

The simple grid must accept the page first. The fitter uses OCR geometry for the
physical tracks. A separate decision sets their logical reading direction.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
import logging
import os
from http.client import HTTPException
import math
from pathlib import Path
import re
from typing import NamedTuple

import numpy as np

from heocr import models
from heocr.models import NUMERIC_LATTICE_SHA256 as SHA256
from heocr.pdf.numeric_grid import MAX_COLUMNS, MAX_ROWS, MIN_COLUMNS, MIN_NUMBERS, MIN_ROWS, _number, _peaks
from heocr.pdf.ocrrows import Piece, TableRows

SCHEMA = "heocr.numeric_lattice.v1"
_MAX_MODEL_BYTES = 32768
PHRASE_GAP = 0.7  # words of one line no further apart than this many figure heights are one phrase
HEBREW_LETTERS, LATIN_SHARE = 20, 0.05  # a page with this many Hebrew letters and, against them, this few Latin ones is in Hebrew
YEAR_ROWS = 3  # rows with a year at the table's left edge, at least, for it to start there
_BUNDLED = Path(__file__).resolve().parent.parent / "models_data" / "numeric_lattice.json"


@dataclass(frozen=True)
class _Classifier:
    mean: np.ndarray
    std: np.ndarray
    beta: np.ndarray

    def probability(self, features):
        scaled = np.clip((features - self.mean) / self.std, -4, 4)
        score = scaled @ self.beta[1:] + self.beta[0]
        return 1 / (1 + np.exp(-np.clip(score, -40, 40)))


@dataclass(frozen=True)
class Model:
    x: _Classifier
    y: _Classifier
    direction: _Classifier


def load(path, digest: str) -> Model:
    """Read the pinned bytes once. Only bounded, finite numerical arrays are allowed."""
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-fA-F]{64}", digest):
        raise ValueError("ocr_numeric_lattice_sha256 must be a SHA-256 hex digest")
    try:
        file = Path(path)
        if not file.is_file():
            raise ValueError
        with file.open("rb") as stream:
            raw = stream.read(_MAX_MODEL_BYTES + 1)
    except (OSError, ValueError, TypeError):
        raise ValueError("ocr_numeric_lattice needs a readable local JSON file") from None
    if len(raw) > _MAX_MODEL_BYTES or sha256(raw).hexdigest() != digest.lower():
        raise ValueError("oversized numeric lattice model or SHA-256 mismatch")

    def head(data, size):
        if not isinstance(data, dict) or set(data) != {"mean", "std", "beta"}:
            raise ValueError
        for key, array in data.items():
            if not isinstance(array, list) or len(array) != size + (key == "beta"):
                raise ValueError
            if not all(type(x) in (float, int) and math.isfinite(x) and abs(x) <= 1e6 for x in array):
                raise ValueError
        if min(data["std"]) < 1e-6:
            raise ValueError
        return _Classifier(*(np.asarray(data[key], dtype=float) for key in ("mean", "std", "beta")))

    try:
        obj = json.loads(raw)
        if not isinstance(obj, dict) or set(obj) != {"schema", "x", "y", "direction"} or obj["schema"] != SCHEMA:
            raise ValueError
        return Model(head(obj["x"], 42), head(obj["y"], 42), head(obj["direction"], 13))
    except (ValueError, OverflowError, RecursionError):
        raise ValueError("invalid numeric lattice model") from None


@lru_cache(maxsize=2)
def bundled(*, allow_download=True) -> Model | None:
    """Verify the local companion on the first dense grid. Never fetch the large networks."""
    cached = models.cache_dir() / _BUNDLED.name
    for path in (cached, _BUNDLED):
        try:
            return load(path, SHA256)
        except ValueError:
            continue
    offline = os.environ.get("HF_HUB_OFFLINE", "").upper() in {"1", "YES", "TRUE", "ON"}
    if allow_download and not offline:
        try:
            return load(models.download("numeric_lattice", timeout=3), SHA256)
        except (models.ModelError, OSError, HTTPException, ValueError):
            pass
    logging.getLogger(__name__).warning("Numeric table classifier unavailable or invalid. Using the simple grid.")
    return None


class Token(NamedTuple):
    x: float
    y: float
    width: float
    height: float
    text: str


def observations(words, width, height):
    """Ignore marginal marks and very large headings while fitting, never during output."""
    tokens = [
        w
        for w in words
        if 0.018 * height < w.y < 0.972 * height and 0.018 * width < w.x < 0.982 * width and w.text.strip()
    ]
    heights = [t.height for t in tokens if _number(t.text) and 4 < t.height < 80 and t.width < width * 0.3]
    if len(heights) < MIN_NUMBERS:
        return None
    h = float(np.median(heights))
    tokens = [t for t in tokens if 0.25 * h < t.height < 2.7 * h and t.width < width * 0.35]
    numbers = [t for t in tokens if _number(t.text) and 0.4 * h <= t.height <= 1.9 * h]
    if len(numbers) < MIN_NUMBERS:
        return None
    return tokens, numbers, h


def _smooth(values, sigma):
    radius = int(4 * sigma + 0.5)
    weights = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    return np.convolve(np.pad(values, radius, mode="symmetric"), weights / weights.sum(), mode="valid")


def projections(gray, numbers, h):
    """For each possible cut, measure ink and numeric coverage on both sides at three scales."""
    ink = np.asarray(gray) < 176
    height, width = ink.shape
    ink[: round(0.018 * height)] = ink[round(0.972 * height) :] = False
    ink[:, : round(0.018 * width)] = ink[:, round(0.982 * width) :] = False
    for axis in (0, 1):
        size = ink.shape[1 - axis]
        digit = np.zeros(size)
        for t in numbers:
            u, radius = t[axis], t[axis + 2] * 0.5
            digit[max(0, round(u - radius)) : min(size, round(u + radius))] += 1
        features = []
        for proj in (ink.mean(axis), digit):
            proj = proj / max(1.0e-5, np.quantile(proj, 0.95))
            for sd in (0.10, 0.42, 1.1) if axis else (0.12, 0.7, 1.9):
                v = _smooth(proj, sd * h)
                features.append(np.clip(v, 0, 2))
                for offset in (0.69, 1.14) if axis else (1.6, 3.1):
                    shift = round(h * offset)
                    left, right = np.roll(v, shift), np.roll(v, -shift)
                    features.extend(
                        [np.minimum(left, right), np.maximum(left, right), np.minimum(left, right) - v]
                    )
        yield np.stack(features, axis=1)


def direction_features(tokens, numbers, h, width, height):
    features = []
    for words in (tokens, [t for t in tokens if t.x < width * 0.28], [t for t in tokens if t.x > width * 0.72]):
        latin = sum(len(re.findall("[A-Za-z]", t.text)) for t in words)
        hebrew = sum(len(re.findall("[א-ת]", t.text)) for t in words)
        features.extend([np.log1p(latin) / 5, np.log1p(hebrew) / 5, latin / (latin + hebrew + 10)])
    features.extend(
        [
            sum("." in t.text for t in numbers) / len(numbers),
            h / 22,
            float(width > height),
            np.mean([t.width for t in numbers]) / h,
        ]
    )
    return np.array(features)


_YEAR = re.compile(r"\W*(?:1[89]|20)\d\d(?:\W+\d\d)?\W*")


def hebrew_from_the_right(grid, result) -> bool:
    """Whether a page is in Hebrew, but for a stray Latin letter: its table starts at the right then, whatever the model makes
    of it, unless the years of its rows stand on the left. ``grid``: rows of cells in page order, left to right."""
    words = " ".join(word.text for line in result.lines for word in line.words)
    hebrew, latin = len(re.findall("[א-ת]", words)), len(re.findall("[A-Za-z]", words))
    if hebrew < HEBREW_LETTERS or latin > LATIN_SHARE * hebrew:
        return False

    def text(cell):
        return " ".join(word.text for piece in cell for word in piece.words)

    figures = [row for row in grid if sum(_number(text(cell)) for cell in row) >= 2]  # not titles and notes
    years = sum(bool(_YEAR.fullmatch(text(row[0]))) for row in figures)
    named = sum(len(re.findall("[א-ת]", text(row[-1]))) >= 2 or bool(_YEAR.fullmatch(text(row[-1]))) for row in figures)
    return years < YEAR_ROWS or years <= 2 * named


def _positions(numbers):
    x, _, w, _ = np.array([t[:4] for t in numbers]).T
    # decimal stop if visible, implied decimal on the right for integers
    dec = []
    for t in numbers:
        s = t[4]
        m = re.search(r"[.,](?=\d{1,3}\D*$)", s)
        dec.append(t[0] + t[2] * ((m.start() + 0.5) / len(s) - 0.5) if m else t[0] + t[2] / 2)
    return np.stack([x, x + w / 2, dec], axis=1)


def _nearest(x, c):
    return np.argmin(abs(x[:, None] - c[None, :]), axis=1)


def _cuts(c, scores, h, axis):
    # Prefer separated ink modes. Limit the freedom to move a boundary within a wide gap.
    z = []
    for left, right in zip(c, c[1:]):
        mid = 0.5 * (left + right)
        delta = min(0.31 * (right - left), h * (0.30 if axis else 1.1))
        u = np.arange(max(0, int(mid - delta)), min(len(scores), int(mid + delta) + 1))
        if not len(u):
            z.append(np.clip(mid, 0, len(scores) - 1))
            continue
        z.append(u[(scores[u] - 0.26 * ((u - mid) / max(1, delta)) ** 2).argmax()])
    return np.asarray(z)


def _drift(x, y, targets, h):
    # Smooth common shift as a function of the orthogonal coordinate, with clipped residuals.
    if np.ptp(x) == 0:
        return np.zeros_like(targets, dtype=float)
    radius = max(h * 5, np.ptp(x) / 11)
    knots = np.linspace(min(x), max(x), 14)
    med = np.array([np.median(y[abs(x - u) < radius]) if (abs(x - u) < radius).sum() >= 5 else 0 for u in knots])
    return np.interp(targets, knots, _smooth(med, 0.8)).clip(-0.6 * h, 0.6 * h)


def _align(samples, c, h):
    """Alternate assignment, per-track alignment type and robust location estimates."""
    modes = np.zeros(len(c), int)
    anchors = c.copy()
    for _ in range(3):
        dist = abs(samples[:, modes] - anchors)
        idx = dist.argmin(axis=1)
        for j in range(len(c)):
            use = (idx == j) & (dist[:, j] < 1.95 * h)
            if use.sum() < 3:
                continue
            z = samples[use]
            u = np.median(z, axis=0)
            mode = (np.minimum(abs(z - u) / h, 0.9).mean(0) + [0, 0.035, 0.045]).argmin()
            modes[j] = mode
            anchors[j] = u[mode]
            c[j] = u[0]
    return c, anchors, modes


def _fit_columns(samples, tracks, h, scores, radius):
    # Candidate generation uses the observations on the fitting rows only.
    variants = []
    for mode in range(3):
        z = samples[:, mode]
        seeds = np.array(_peaks(z, radius * h, max(3, round(len(z) ** 0.5 * 0.29)), MAX_COLUMNS))
        if len(seeds) < 2:
            continue
        ids = _nearest(z, seeds)
        centers = np.array(
            [
                np.median(samples[mask, 0])
                for j, u in enumerate(seeds)
                if (mask := (ids == j) & (abs(z - u) < radius * h)).any()
            ]
        )
        centers = np.sort(centers[np.isfinite(centers)])
        if len(centers) < 2:
            continue
        # Merge duplicate alignment modes when separators and co-occurring rows both lack support.
        keep = [centers[0]]
        for v in centers[1:]:
            left = keep[-1]
            gap = (v - left) / h
            if gap < 1.55:
                continue
            mid = round((v + left) / 2)
            if gap < 2.9 and scores[mid] < 0.22:
                a = set(tracks[abs(samples[:, 0] - left) < h])
                b = set(tracks[abs(samples[:, 0] - v) < h])
                if len(a & b) < 2:
                    continue
            keep.append(v)
        if len(keep) < 2:
            continue
        c, anchors, modes = _align(samples, np.array(keep), h)
        if np.any(np.diff(c) < h):
            continue
        score = _quality(samples, tracks, anchors, modes, h)
        splits = _cuts(c, scores, h, 0)
        strength = scores[splits.astype(int)].mean()
        variants.append((score + 0.09 * strength - 0.003 * len(c), c, anchors, modes))
    if not variants:
        return None
    return max(variants, key=lambda z: z[0])[1:]


def _quality(samples, row, anchors, modes, h):
    dist = abs(samples[:, modes] - anchors) / h
    idx = dist.argmin(axis=1)
    d = dist.min(axis=1)
    occupied = len(set(zip(row[d < 1.3], idx[d < 1.3])))
    return float(0.55 * np.mean(np.exp(-0.8 * d**2)) + 0.45 * occupied / len(samples))


def _columns(samples, row, h, scores):
    trials = []
    # Score each bandwidth by predicting occupied positions in excluded rows.
    for radius in (0.84, 1.15, 1.42, 1.70):
        q = []
        for fold in range(4):
            held = row % 4 == fold
            if held.sum() == 0:
                continue
            sol = _fit_columns(samples[~held], row[~held], h, scores, radius)
            if sol is None:
                q.append(0.0)
                continue
            c, anchors, modes = sol
            q.append(_quality(samples[held], row[held], anchors, modes, h) - 0.004 * len(c))
        if len(q) < 3:
            continue
        z = _fit_columns(samples, row, h, scores, radius)
        if z is not None:
            trials.append((np.mean(q), radius, z))
    if not trials:
        return None
    return max(trials, key=lambda t: t[0])


def _rows(numbers, tokens, h, scores):
    xs, ys = np.array([t[:2] for t in numbers]).T
    first = np.array(_peaks(ys, 0.51 * h, 2, MAX_ROWS))
    if len(first) < 5:
        return None
    residual = ys - first[_nearest(ys, first)]
    ok = abs(residual) < 0.65 * h
    if ok.sum() < MIN_ROWS:
        return None

    def shift(x):
        return _drift(xs[ok], residual[ok], x, h)

    ys = ys - shift(xs)
    core = np.array(_peaks(ys, h * 0.48, 2, MAX_ROWS))
    if len(core) < 5:
        return None
    grid = np.sort(core)
    pitch = np.diff(grid)
    pitch = pitch[(pitch > h * 0.88) & (pitch < h * 3.4)]
    pitch = float(np.median(pitch)) if len(pitch) else 1.65 * h
    candidates = [
        t
        for t in tokens
        if core[0] - 10 * h <= t[1] <= core[-1] + 5 * h
        and 0.4 * h < t[3] < 2.1 * h
        and any(c.isalnum() for c in t[4])
    ]
    if not candidates:
        return None
    tx, ty = np.array([t[:2] for t in candidates], dtype=float).T
    ty -= shift(tx)
    ty = np.clip(ty, 0, len(scores) - 1)
    bands = _peaks(ty, 0.49 * h, 1, MAX_ROWS)
    rows = []
    for v in bands:
        num = (abs(ys - v) < 0.61 * h).sum()
        hit = abs(ty - v) < 0.56 * h
        chars = sum(len(t[4]) for t, inc in zip(candidates, hit) if inc)
        if num < 2 and chars < 3:
            continue
        if (v < core[0] - 4.8 * h or v > core[-1] + 2.35 * h) and num < 2:
            continue
        if rows:
            gap = v - rows[-1]
            cut = _cuts([rows[-1], v], scores, h, 1)[0]
            if gap < 0.77 * pitch and scores[int(cut)] < 0.30 and gap < h * 1.23:
                rows[-1] = (rows[-1] + v) / 2
                continue
            # A title-to-body gap can be two pitches high. Require numeric
            # tracks on both sides before inferring any missing body rows.
            if core[1] <= rows[-1] and v <= core[-2] and 1.78 * pitch < gap < 3.22 * pitch:
                # Allow absent rows only if two independent neighboring separators support the gap.
                n = round(gap / pitch)
                trial = np.linspace(rows[-1], v, n + 1)
                s = scores[_cuts(trial, scores, h, 1).astype(int)]
                if min(s) > 0.43:
                    rows.extend(trial[1:-1])
        rows.append(v)
    if not MIN_ROWS <= len(rows) <= MAX_ROWS:
        return None
    return np.array(rows), shift


def _at_row(word, row, shift, h) -> bool:
    token = _token(word)
    return abs(token.y - float(shift(np.array([token.x]))[0]) - row) < 0.56 * h


def _token(word):
    x, y, right, bottom = word.bbox
    return Token((x + right) * 0.5, (y + bottom) * 0.5, right - x, bottom - y, word.text)


def _whole_phrases(items, tokens, row, col, figure, h):
    """Keep words that only a normal space parts in one column: a long row name can cross the cut between two columns.
    A figure on its own column's track ends a phrase. The phrase goes where most of its width stands."""
    col = col.copy()
    order = sorted(range(len(items)), key=lambda k: (id(items[k][0]), row[k], tokens[k].x))
    phrase: list[int] = []

    def settle():
        if len({int(col[k]) for k in phrase}) > 1:
            widths: dict[int, float] = {}
            for k in phrase:
                widths[int(col[k])] = widths.get(int(col[k]), 0.0) + tokens[k].width
            col[phrase] = max(widths, key=lambda c: widths[c])

    for k in order:
        if phrase:
            last = phrase[-1]
            gap = (tokens[k].x - tokens[k].width / 2) - (tokens[last].x + tokens[last].width / 2)
            if items[k][0] is not items[last][0] or row[k] != row[last] or gap > PHRASE_GAP * h or figure[k]:
                settle()
                phrase = []
        if not figure[k]:
            phrase.append(k)
    settle()
    return col


def refine(result, gray, model, stop, widened: list | None = None):
    """Return a fitted table or abstain. The caller retains the existing numeric grid on abstention. ``widened`` takes the
    edge rows that brought a line of their own, without which the sheet would have been refused."""
    width, height = gray.size
    if stop():
        return None
    obs = observations([_token(word) for line in result.lines for word in line.words], width, height)
    if obs is None:
        return None
    tokens, numbers, h = obs
    x_features, y_features = projections(gray, numbers, h)
    xp, yp = model.x.probability(x_features), model.y.probability(y_features)
    row_fit = _rows(numbers, tokens, h, yp)
    if row_fit is None or stop():
        return None
    rows, shift = row_fit
    samples = _positions(numbers)
    xs, ys = np.array([t[:2] for t in numbers]).T
    corrected = ys - shift(xs)
    ids = _nearest(corrected, rows)
    good = abs(corrected - rows[ids]) < h * 0.78
    if good.sum() < MIN_NUMBERS:
        return None
    selected = _columns(samples[good], ids[good], h, xp)
    if selected is None or stop():
        return None
    score, _, (centers, anchors, modes) = selected
    if score < 0.42 or len(centers) < MIN_COLUMNS:
        return None

    # Repeated anchors estimate a smooth horizontal drift down the sheet.
    dx = samples[:, modes] - anchors
    delta = dx[np.arange(len(samples)), abs(dx).argmin(1)]
    keep = good & (abs(delta) < 1.3 * h)
    if keep.sum() < 12:
        return None
    extra = []
    for sign, edge in [(-1, centers[0]), (1, centers[-1])]:
        side = [
            t.x
            for t in tokens
            if sign * (t.x - edge) > 2.1 * h
            and rows[0] - h <= t.y <= rows[-1] + h
            and any(k.isalpha() for k in t.text)
        ]
        if len(side) >= max(3, len(rows) * 0.16):
            extra.append(np.median(side))
    cols = np.sort(np.r_[centers, extra])
    if len(cols) > MAX_COLUMNS:
        return None
    xc, yc = _cuts(cols, xp, h, 0), _cuts(rows, yp, h, 1)
    numcol = _nearest(centers, cols)
    rtl = bool(model.direction.probability(direction_features(tokens, numbers, h, width, height)) >= 0.5)

    # Use whole original lines, including low-confidence words omitted from the fit.
    lines = [
        line
        for line in result.lines
        if line.words and rows[0] - h <= (line.bbox[1] + line.bbox[3]) / 2 <= rows[-1] + h
    ]
    if not lines:
        return None
    # Two rows of a heading read as one line stand around its middle, not at it: a row at the table's edge that no kept
    # line reaches takes the line its words came from. Without it the last check below refuses the table.
    top, bottom = min(w.bbox[1] for line in lines for w in line.words), max(w.bbox[3] for line in lines for w in line.words)
    for row, bare in ((rows[0], top > rows[0]), (rows[-1], bottom < rows[-1])):
        if bare:
            held = {id(line) for line in lines}
            lines = [line for line in result.lines if id(line) in held or any(_at_row(word, row, shift, h) for word in line.words)]
            if widened is not None and len(lines) > len(held):
                widened.append(float(row))
    items = [(line, word) for line in lines for word in line.words]
    actual = [_token(word) for _, word in items]
    tx, ty = np.array([t[:2] for t in actual]).T
    sy = ty - shift(tx)
    drift = _drift(ys[keep], delta[keep], ty, h)
    sx = tx - drift
    cost = abs(_positions(actual)[:, modes] - drift[:, None] - anchors)
    grid = [[[] for _ in cols] for _ in rows]
    place_row, place_col = np.searchsorted(yc, sy), np.searchsorted(xc, sx)
    figure = np.array([_number(t.text) for t in actual]) & (cost.min(axis=1) < h * 1.25)
    place_col[figure] = numcol[cost[figure].argmin(axis=1)]
    place_col = _whole_phrases(items, actual, place_row, place_col, figure, h)
    for k, (line, word) in enumerate(items):
        row, col = int(place_row[k]), int(place_col[k])
        cell = grid[row][col]
        if not cell or cell[-1].line is not line:
            cell.append(Piece(line, []))
        cell[-1].words.append(word)
    left, top, right, bottom = [op(w.bbox[j] for _, w in items) for j, op in enumerate((min, min, max, max))]
    if not (left <= cols[0] < cols[-1] <= right and top <= rows[0] < rows[-1] <= bottom):
        return None
    xx, yy = [left, *map(float, xc), right], [top, *map(float, yc), bottom]
    boxes = [[[a, b, c, d] for a, c in zip(xx, xx[1:])] for b, d in zip(yy, yy[1:])]
    rtl = rtl or hebrew_from_the_right(grid, result)
    if rtl:
        for row, box in zip(grid, boxes):
            row.reverse()
            box.reverse()
    return TableRows(grid, lines, cell_boxes=boxes), rtl
