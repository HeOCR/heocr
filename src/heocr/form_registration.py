"""Verify visible fields on a known printed sheet. Never supply text from a template.

The catalog consists of local reference rasters and labelled pixel rectangles.
All matching uses the original page, independently of OCR orientation and text.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

_LONG_EDGE = 1684
_MIN_SUPPORT = 40


def _box_sum(a, radius):
    # Integral image with one extra zero row and column.
    p = np.pad(a, ((radius + 1, radius),) * 2).cumsum(0, dtype=np.float64).cumsum(1)
    n = 2 * radius + 1
    return p[n:, n:] - p[:-n, n:] - p[n:, :-n] + p[:-n, :-n]


def _features(gray, count):
    """Harris corners with locally normalized 4 x 4 gradient histograms."""
    image = Image.fromarray(gray).filter(ImageFilter.GaussianBlur(1))
    y, x = np.gradient(np.asarray(image, dtype=np.float32))
    xx, xy, yy = _box_sum(x * x, 2), _box_sum(x * y, 2), _box_sum(y * y, 2)
    score = xx * yy - xy * xy - 0.045 * (xx + yy) ** 2
    del xx, xy, yy
    score[:20] = score[-20:] = score[:, :20] = score[:, -20:] = 0
    # A coarse local maximum prevents long rules and dense lines from monopolizing the budget.
    peaks = np.clip(16 * np.log1p(np.maximum(score, 0) / 1e4), 0, 255).astype(np.uint8)
    high = peaks.copy()
    for axis in (0, 1):
        view = high if axis == 0 else high.T
        fixed = view.copy()
        for shift in range(1, 4):
            np.maximum(view[shift:], fixed[:-shift], out=view[shift:])
            np.maximum(view[:-shift], fixed[shift:], out=view[:-shift])
    v, u = np.nonzero((peaks == high) & (peaks > 10))
    best = np.argsort(-score[v, u], kind="stable")[:count]
    v, u = v[best], u[best]
    offsets = np.arange(-9, 10, 6)
    rows, cols = v[:, None, None] + offsets[None, :, None], u[:, None, None] + offsets
    # Histogram the positive component along each of eight directions.
    hist = []
    for a in np.arange(8) * np.pi / 4:
        band = x * np.float32(np.cos(a)) + y * np.float32(np.sin(a))
        hist.append(_box_sum(np.maximum(band, 0), 4)[rows, cols])
    features = np.stack(hist, axis=-1).reshape(len(v), 128).astype(np.float32)
    features -= features.mean(axis=1, keepdims=True)
    features /= np.maximum(1e-6, np.linalg.norm(features, axis=1, keepdims=True))
    return np.column_stack([u, v]), features


def _project(points, matrix):
    p = points @ matrix[:2, :2].T + matrix[:2, 2]
    w = points @ matrix[2, :2] + matrix[2, 2]
    return p / np.where(np.abs(w) > 1e-8, w, np.nan)[..., None]


def _system(src, dst):
    x, y = src.T
    zero = np.zeros(len(x))
    one = np.ones(len(x))
    a = np.column_stack([x, y, one, zero, zero, zero, -x * dst[:, 0], -y * dst[:, 0]])
    b = np.column_stack([zero, zero, zero, x, y, one, -x * dst[:, 1], -y * dst[:, 1]])
    return np.stack([a, b], axis=1)


def _matrix(src, dst):
    coeff = np.linalg.lstsq(_system(src, dst).reshape(-1, 8), dst.ravel(), rcond=None)[0]
    return np.append(coeff, 1).reshape(3, 3)


def _fit(src, dst):
    """Seed with spatially consistent displacements, then refine projective inliers."""
    diff = dst - src
    # Neighboring votes form a consensus even when a peak straddles a bin boundary.
    votes = np.floor(diff / 64).astype(int)
    bins, counts = np.unique(votes, axis=0, return_counts=True)
    center = bins[counts.argmax()]
    near = np.max(np.abs(votes - center), axis=1) <= 1
    if near.sum() < _MIN_SUPPORT:
        return None
    rng = np.random.default_rng(9)
    # Triples give affine seeds. The final fit is always a homography.
    ids = rng.choice(np.flatnonzero(near), size=(600, 3))
    triples = np.column_stack([src, np.ones(len(src))])
    ids = ids[np.abs(np.linalg.det(triples[ids])) > 2_000]
    if not len(ids):
        return None
    coeff = np.linalg.solve(triples[ids], dst[ids])
    errors = triples @ coeff - dst
    good = np.sum(errors**2, axis=2) < 15**2
    best = good[good.sum(axis=1).argmax()]
    for tolerance in (10, 6, 5, 5):
        if best.sum() < 12:
            return None
        matrix = _matrix(src[best], dst[best])
        best = np.linalg.norm(_project(src, matrix) - dst, axis=1) <= tolerance
    if best.sum() < _MIN_SUPPORT:
        return None
    return _matrix(src[best], dst[best]), best


def _pairs(a, b):
    if len(a) < _MIN_SUPPORT or len(b) < 2:
        return np.array([], int), np.array([], int)
    scores = a @ b.T
    j = scores.argmax(axis=1)
    i = np.arange(len(j))
    first = scores[i, j].copy()
    scores[i, j] = -np.inf
    # Unit descriptors give squared Euclidean distance 2 * (1 - cosine).
    good = np.maximum(0, 1 - first) < 0.75**2 * (1 - scores.max(axis=1))
    return i[good], j[good]


def _correlation(a, b):
    a = a.astype(np.float32) - np.mean(a)
    b = b.astype(np.float32) - np.mean(b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.sum(a * b) / denom) if denom > 0 else 0.0


def _corners(box):
    left, top, right, bottom = box
    return np.array([[left, top], [right, top], [right, bottom], [left, bottom]])


def _area(corners):
    edges = np.roll(corners, -1, axis=0) - corners
    following = np.roll(edges, -1, axis=0)
    cross = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
    return float((cross[0] + cross[2]) / 2) if (cross > 0).all() else 0.0


def _rectify(photo, size, matrix):
    # Pillow maps pixel corners. Our control points are at pixel centers.
    offset = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
    coeff = offset @ matrix @ np.linalg.inv(offset)
    if abs(coeff[2, 2]) < 1e-8:
        raise np.linalg.LinAlgError("degenerate form transform")
    return np.asarray(
        photo.transform(
            size,
            Image.Transform.PERSPECTIVE,
            (coeff / coeff[2, 2]).ravel()[:8],
            resample=Image.Resampling.BILINEAR,
            fillcolor=0,
        )
    )


def _body_score(gray, warped):
    h, w = gray.shape
    body = np.s_[round(0.12 * h) : round(0.85 * h), round(0.135 * w) : round(0.865 * w)]

    def smooth(a):
        return np.asarray(Image.fromarray(a).filter(ImageFilter.GaussianBlur(1)))[body]

    a, b = smooth(gray), smooth(warped)
    valid = np.asarray(Image.fromarray(b).filter(ImageFilter.BoxBlur(7))) > 70
    return _correlation(a[valid], b[valid]) if valid.mean() >= 0.5 else 0.0


def _blocked(warped):
    # A 7px dark core excludes ordinary strokes. Extend by a 4px guard on either side.
    core = _box_sum(warped < 75, 3) == 49
    return _box_sum(core, 7) > 0


def _supported(gray, warped, box):
    x, y, right, bottom = box
    ref = gray[y + 3 : bottom - 3, x + 4 : right - 4]
    if ref.std() <= 5:
        return False
    # Check the interior, excluding shared rulings, over a +/-3 pixel displacement.
    window = warped[y:bottom, x + 1 : right - 1]
    patches = np.lib.stride_tricks.sliding_window_view(window, ref.shape)
    if ref.size > 32_768:
        return any(_correlation(ref, patch) >= 0.45 for row in patches for patch in row)
    a = ref.astype(np.float32) - np.float32(ref.mean())
    b = patches.astype(np.float32)
    b -= b.mean(axis=(2, 3), keepdims=True)
    numer = np.einsum("ijkl,kl->ij", b, a)
    denom = np.sqrt(np.einsum("ijkl,ijkl->ij", b, b)) * np.linalg.norm(a)
    return bool(np.any((denom > 0) & (numer >= 0.45 * denom)))


@dataclass
class _Template:
    key: str
    gray: np.ndarray
    fields: list[tuple[str, np.ndarray]]
    points: np.ndarray
    descriptors: np.ndarray


def _compare(template, photo, points, descriptors, transform):
    i, j = _pairs(template.descriptors, descriptors)
    if len(i) < _MIN_SUPPORT:
        return 0, 0.0, None
    # Only one vote per detected corner. Repeated cells cannot manufacture support.
    _, unique = np.unique(j, return_index=True)
    if len(unique) < _MIN_SUPPORT:
        return 0, 0.0, None
    src, dst = template.points[i[unique]], points[j[unique]]
    fit = _fit(src, _project(dst, transform))
    if fit is None:
        return 0, 0.0, None
    matrix, mask = fit
    matrix = np.linalg.inv(transform) @ matrix
    count = int(mask.sum())
    h, w = template.gray.shape
    corners = _corners([0, 0, w, h])
    if not np.isfinite(matrix).all() or np.any(corners @ matrix[2, :2] + matrix[2, 2] <= 1e-6):
        return count, 0.0, None
    area = _area(_project(corners, matrix))
    total = photo.width * photo.height
    if not 0.2 * total < area < 3 * total:
        return count, 0.0, None
    # Require support in two dimensions, not just a single matching rule.
    support = dst[mask]
    centered = support - support.mean(axis=0)
    axis = np.linalg.eigh(centered.T @ centered)[1]
    if np.prod(np.ptp(centered @ axis, axis=0)) < 0.02 * total:
        return count, 0.0, None
    warped = _rectify(photo, (w, h), matrix)
    return count, _body_score(template.gray, warped), matrix


def _match(template, photo, points, descriptors):
    # A quarter turn maps (x,y) to (y,w-1-x). Rotating the descriptors avoids
    # re-extracting features or rotating the actual image supplied to OCR.
    best = (0, 0.0, None)
    transform = np.eye(3)
    w, h = photo.size
    for turn in range(4):
        if turn:
            rotate = np.array([[0, 1, 0], [-1, 0, w - 1], [0, 0, 1]])
            transform = rotate @ transform
            w, h = h, w
            hist = np.rot90(descriptors.reshape(-1, 4, 4, 8), axes=(1, 2))
            descriptors = np.roll(hist, -2, axis=3).reshape(-1, 128)
        candidate = _compare(template, photo, points, descriptors, transform)
        if candidate[1] >= 0.30:
            return candidate
        if candidate[0] > best[0]:
            best = candidate
    return best


def _select(scores):
    ranked = sorted(scores, key=lambda s: s[1], reverse=True)
    peak = max(1, ranked[0][1])
    top = sorted(ranked[:4], key=lambda s: s[1] / peak + 4 * s[2], reverse=True)
    template, count, ncc, matrix = top[0]
    second = max((s[1] for s in ranked if s[0] is not template), default=0)
    rival = max((s[2] for s in top[1:]), default=0.0)
    if (
        matrix is not None
        and count >= _MIN_SUPPORT
        and ncc >= 0.30
        and (count >= 2 * second or ncc - rival >= 0.05)
    ):
        return template, matrix
    return None


def _read(path, limit):
    with path.open("rb") as fh:
        data = fh.read(limit + 1)
    if len(data) > limit:
        raise ValueError("form catalog file exceeds size limit")
    return data


def _identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[\w-]{1,80}", value):
        raise ValueError("expected a form identifier, not a path")
    return value


def _load(root, record):
    key = _identifier(record["id"])
    name = record["image"]
    if not isinstance(name, str) or not re.fullmatch(r"[\w-]+\.png", name):
        raise ValueError("form template must be a sibling PNG")
    path = root / name
    if path.is_symlink() or not path.is_file():
        raise ValueError("expected a regular form template image")
    data = _read(path, 8 << 20)
    if hashlib.sha256(data).hexdigest() != record["sha256"]:
        raise ValueError("form template SHA-256 mismatch")
    with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
        if min(image.size) < 100 or max(image.size) > _LONG_EDGE or image.mode != "L":
            raise ValueError("expected an 8-bit grayscale form template, 100 to 1684 pixels per axis")
        gray = np.asarray(image)
    fields = []
    seen = set()
    items = record["fields"]
    if not isinstance(items, list) or not 1 <= len(items) <= 1024:
        raise ValueError("expected 1 to 1024 fields per form")
    for item in items:
        fid = _identifier(item["id"])
        if fid in seen:
            raise ValueError("duplicate form field identifier")
        seen.add(fid)
        box = np.asarray(item["box"], dtype=float)
        if box.shape != (4,) or not np.isfinite(box).all():
            raise ValueError("expected four finite field coordinates")
        x, y, right, bottom = box
        if not (
            0 <= x < right <= gray.shape[1]
            and 0 <= y < bottom <= gray.shape[0]
            and right - x >= 10
            and bottom - y >= 8
        ):
            raise ValueError("field too small or outside template")
        fields.append((fid, box))
    if sum((b[2] - b[0]) * (b[3] - b[1]) for _, b in fields) > gray.size:
        raise ValueError("total field area exceeds template area")
    return _Template(key, gray, fields, *_features(gray, 1750))


class FormCatalog:
    """A reusable index of local printed forms for :func:`heocr.extract`.

    Supply a JSON manifest and its sibling grayscale PNG files. Field rectangles
    are in reference pixels. A match only verifies geometry, never a field value.
    """

    def __init__(self, manifest: str | Path):
        path = Path(manifest)
        try:
            records = json.loads(_read(path, 2 << 20))["templates"]
            if not isinstance(records, list) or not 1 <= len(records) <= 16:
                raise ValueError("expected 1 to 16 form templates")
            self._templates = [_load(path.parent, r) for r in records]
        except (KeyError, TypeError, OverflowError, RecursionError) as exc:
            raise ValueError("invalid form template catalog") from exc
        if len({t.key for t in self._templates}) != len(records):
            raise ValueError("duplicate form template identifier")

    def register(self, image: Image.Image, width: float, height: float) -> dict | None:
        """Return accepted quadrilaterals in page points, or None on abstention."""
        if min(image.size) < 48:
            return None
        photo = image.copy() if image.mode == "L" else image.convert("L")
        photo.thumbnail((_LONG_EDGE, _LONG_EDGE), Image.Resampling.LANCZOS)
        points, descriptors = _features(np.asarray(photo), 2600)
        if len(points) < _MIN_SUPPORT:
            return None
        # Check the photographed orientation first. On a sideways capture rotate the
        # gradient bins and their positions, keeping the output in the original frame.
        scores = []
        for template in self._templates:
            try:
                scores.append((template, *_match(template, photo, points, descriptors)))
            except np.linalg.LinAlgError:
                return None
        result = _select(scores)
        if result is None:
            return None
        template, matrix = result
        warped = _rectify(photo, template.gray.shape[::-1], matrix)
        blocked = _blocked(warped)
        accepted, rejected = [], []
        for fid, box in template.fields:
            corners = _project(_corners(box), matrix)
            rect = np.rint(box).astype(int)
            x, y, right, bottom = rect
            if not (np.all(corners >= 0) and np.all(corners < photo.size)):
                reason = "clipped"
            elif blocked[y : bottom + 1, x : right + 1].any():
                reason = "obstructed"
            elif not _supported(template.gray, warped, rect):
                reason = "unverified"
            else:
                quad = corners * [width / photo.width, height / photo.height]
                accepted.append({"id": fid, "quad": quad.round(4).tolist()})
                continue
            rejected.append({"id": fid, "reason": reason})
        return {"template": template.key, "accepted": accepted, "rejected": rejected}
