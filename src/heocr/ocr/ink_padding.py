"""Protect detached Hebrew marks when cutting lines out of a printed page."""
from __future__ import annotations

import math

import numpy as np
from PIL import Image

from . import pieces


def _box_mean(pixels, width: int, height: int):
    pad = ((height // 2, height // 2), (width // 2, width // 2))
    reflected = np.pad(pixels, pad, mode="reflect")
    integral = np.pad(reflected, ((1, 0), (1, 0))).cumsum(0, dtype=np.int64).cumsum(1)
    return (integral[height:, width:] - integral[:-height, width:]
            - integral[height:, :-width] + integral[:-height, :-width]) / (width * height)


def _sample(gray, x, y):
    """Bilinear sampling at 1/32 pixel, with paper outside the page."""
    x = np.rint(x * 32) / 32
    y = np.rint(y * 32) / 32
    left, top = np.floor(x).astype(int), np.floor(y).astype(int)
    dx, dy = x - left, y - top

    def pixels(x0, y0):
        rows, cols = gray.shape
        inside = (0 <= x0) & (x0 < cols) & (0 <= y0) & (y0 < rows)
        return np.where(inside, gray[np.clip(y0, 0, rows - 1), np.clip(x0, 0, cols - 1)], 255)

    upper = (1 - dx) * pixels(left, top) + dx * pixels(left + 1, top)
    lower = (1 - dx) * pixels(left, top + 1) + dx * pixels(left + 1, top + 1)
    return np.rint((1 - dy) * upper + dy * lower).astype(np.uint8)


def _paths(ink, low, high, goal, line_height):
    """Minimum-cost seam. Ink, ink nearby and displacement each have a cost."""
    rows, width = ink.shape
    low, high = np.broadcast_to(low, (width,)), np.broadcast_to(high, (width,))
    columns = np.r_[np.arange(0, width - 1, 3), width - 1]
    ordinate = np.arange(rows)[:, None]
    blurred = _box_mean(ink, 7, 3)
    cost = 5 * ink[:, columns] + 12 * blurred[:, columns] + 1.4 * np.abs(ordinate - goal) / line_height
    cost[(ordinate < low[columns]) | (ordinate > high[columns])] = np.inf
    offsets = np.arange(-2, 3)
    sources = np.arange(rows)[None, :] + offsets[:, None]
    outside = (sources < 0) | (sources >= rows)
    sources = sources.clip(0, rows - 1)
    previous = cost[:, 0]
    trace = np.empty((len(columns), rows), dtype=np.int32)
    for index in range(1, len(columns)):
        alternatives = previous[sources] + 0.12 * np.abs(offsets[:, None])
        alternatives[outside] = np.inf
        best = alternatives.argmin(axis=0)
        trace[index] = sources[best, np.arange(rows)]
        previous = cost[:, index] + alternatives[best, np.arange(rows)]
    if not np.isfinite(previous).any():
        return np.rint(np.clip(goal, low, high)).astype(int)
    path = np.empty(len(columns), dtype=int)
    path[-1] = previous.argmin()
    for index in range(len(columns) - 1, 0, -1):
        path[index - 1] = trace[index, path[index]]
    return np.clip(np.rint(np.interp(np.arange(width), columns, path)), low, high).astype(int)


def _component_labels(ink):
    labels = np.zeros(ink.shape, dtype=np.int32)
    stats = []
    for marker, (rows, starts, ends) in enumerate(pieces._components(ink), 1):
        for row, start, end in zip(rows, starts, ends, strict=True):
            labels[row, start:end+1] = marker
        counts = ends - starts + 1
        size = int(counts.sum())
        cx = np.dot(counts, (starts + ends) / 2) / size
        cy = np.dot(counts, rows) / size
        stats.append((ends.max() - starts.min() + 1, rows.max() - rows.min() + 1, size, cx, cy))
    return labels, np.asarray(stats)


def without_mark_pieces(detections: list[pieces.Piece]) -> list[pieces.Piece]:
    """Let a line crop read mark-sized pieces over its interior with its letters.

    A short piece stays separate near a line end or outside the narrow band
    around that line, including pieces in the margin.
    """
    parents = [piece for piece in detections if piece.width >= 8 * piece.height]

    def over_line(mark):
        for parent in parents:
            height = parent.height
            if mark.height > 0.39 * height or mark.width > 1.35 * height:
                continue
            x = mark.centre[0] - parent.centre[0]
            y = mark.centre[1] - parent.centre[1]
            c, s = math.cos(parent.angle), math.sin(parent.angle)
            along = x * c + y * s
            away = y * c - x * s - parent.offset(along)
            if (abs(along) <= (parent.width - mark.width) / 2 - 0.45 * height
                    and 0.24 * height < abs(away) <= 0.70 * height):
                return True
        return False

    return [piece for piece in detections if not over_line(piece)]


class InkPadding:
    """A page's cuts, where detached ink just outside a piece justifies a wider crop."""

    def __init__(self, image, detections):
        self.image = image.convert("L")
        self.gray = np.asarray(self.image)
        self.detections = detections
        self.boxes = [p.bbox() for p in detections]

    def crop(self, index):
        piece = self.detections[index]
        line_height = max(4.0, piece.height)
        near = pieces._near(self.detections, index)
        width, base_height, _ = pieces.frame(piece, near)
        reach = max(2, round(0.48 * line_height))
        height = base_height + 2 * reach
        middle = height / 2
        cosine, sine = math.cos(piece.angle), math.sin(piece.angle)
        along = np.arange(width, dtype=np.float32) - width / 2
        bend = np.array([piece.offset(x) for x in along], dtype=np.float32) if piece.bend else 0
        centre_x = piece.centre[0] + cosine * along - sine * bend
        centre_y = piece.centre[1] + sine * along + cosine * bend
        dy = np.arange(height, dtype=np.float32)[:, None] - middle
        local = _sample(self.gray, centre_x - sine * dy, centre_y + cosine * dy)
        kernel = max(9, round(line_height) | 1)
        ink = ((local.astype(np.int16) + 12 < _box_mean(local, kernel, kernel)) & (local < 210))
        if not (ink[:reach].any() or ink[height-reach:].any()):
            return pieces.cut(self.image, piece, near)[0]

        upper, lower, neighbour = self._limits(index, centre_x, centre_y, dy, line_height, reach, cosine, sine)
        own = np.abs(dy[:, 0]) < 0.23 * line_height
        labels, stats = _component_labels(ink)
        other_ids = np.setdiff1d(np.unique(labels[neighbour & ink]), np.unique(labels[own]))
        protected = np.isin(labels, other_ids)
        forbidden_above = np.where(protected & (dy < 0), dy + middle + 1, 0).max(axis=0)
        forbidden_below = np.where(protected & (dy > 0), dy + middle - 1, height - 1).min(axis=0)
        top_last = max(reach, round(middle - 0.22 * line_height))
        bottom_first = min(height - reach - 1, round(middle + 0.22 * line_height))
        upper = np.minimum(top_last, np.ceil(np.maximum(upper, forbidden_above))).astype(int)
        lower = np.maximum(bottom_first, np.floor(np.minimum(lower, forbidden_below))).astype(int)

        widths, heights, sizes, x, y = stats.T
        x = np.clip(x.round().astype(int), 0, width - 1)
        stroke_window = max(3, round(line_height * .40))
        on_stroke = np.pad(ink[own].any(axis=0), (stroke_window // 2, (stroke_window - 1) // 2))
        on_stroke = np.lib.stride_tricks.sliding_window_view(on_stroke, stroke_window).any(axis=1)
        candidates = ((widths <= 0.50 * line_height) & (heights <= 0.33 * line_height)
                      & (sizes >= 2) & (np.abs(y - middle) >= 0.25 * line_height)
                      & (y > upper[x]) & (y < lower[x])
                      & (x >= 0.10 * line_height) & (x <= width - 0.10 * line_height)
                      & on_stroke[x] & ~np.isin(np.arange(1, len(stats)+1), other_ids))
        sufficient = np.count_nonzero(candidates) >= max(2, round(width / (24 * line_height)))
        extend_top = sufficient and np.any(candidates & (y < reach - 0.5))
        extend_bottom = sufficient and np.any(candidates & (y > height - reach - 0.5))
        if not (extend_top or extend_bottom):
            return pieces.cut(self.image, piece, near)[0]

        margin = 0.38 * line_height
        top = (_paths(ink, upper, top_last, max(0, reach-margin), line_height)
               if extend_top else np.full(width, reach))
        bottom = (_paths(ink, bottom_first, lower, min(height-1, height-reach-1+margin), line_height)
                  if extend_bottom else np.full(width, height-reach))
        ordinate = np.arange(height)[:, None]
        masked = (ordinate < top) | (ordinate > bottom) | protected
        local[masked] = 255
        begin, end = top.min(), bottom.max() + 1
        active = np.flatnonzero((ink & ~masked).any(axis=1))
        if active.size:
            begin, end = max(begin, active[0]-2), min(end, active[-1]+3)
        return Image.fromarray(local[begin:end])

    def _limits(self, index, centre_x, centre_y, dy, line_height, reach, cosine, sine):
        """Areas a neighbouring line claims in the current line's frame."""
        width, height = centre_x.size, dy.shape[0]
        middle = height / 2
        upper, lower = np.zeros(width), np.full(width, height-1, dtype=float)
        neighbour = np.zeros((height, width), dtype=bool)
        x0, y0, x1, y1 = self.boxes[index]
        for j, (px0, py0, px1, py1) in enumerate(self.boxes):
            if j == index or px1 <= x0-reach or x1+reach <= px0 or py1 <= y0-2*reach or y1+2*reach <= py0:
                continue
            other = self.detections[j]
            oc, os = math.cos(other.angle), math.sin(other.angle)
            parallel = cosine * oc + sine * os
            if parallel < 0.7:
                continue
            ox, oy = centre_x-other.centre[0], centre_y-other.centre[1]
            axis = oc * ox + os * oy
            shared = np.abs(axis) < other.width / 2
            peer_bend = np.array([other.offset(x) for x in axis]) if other.bend else 0
            peer = (-os * ox + oc * oy - peer_bend) / -parallel
            core = max(1.0, other.height * 0.23)
            neighbour |= shared & (np.abs(dy - peer) <= core)
            above = shared & (peer < -0.30 * line_height)
            below = shared & (peer > 0.30 * line_height)
            upper[above] = np.maximum(upper[above], middle + peer[above] + core)
            lower[below] = np.minimum(lower[below], middle + peer[below] - core)
        return upper, lower, neighbour
