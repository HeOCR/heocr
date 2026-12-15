"""Whether a scan table at the head of a page goes on from the one at the foot of the page before: the scan-table
detector's link head (``models_data/scan_tables.onnx``, v1.3; optional: ``ocr_scan_tables`` with ``join_tables``).

A table's description has two parts. Its ink (``signature``) is measured while the page's image is at hand, for each
scan table near the top or bottom of the page. The rest comes from the table block as read: the numbers that open its
rows, its first row's labels and its column edges. For two such tables on adjacent pages, ``link_features`` compares
them, and the head gives a logit. Nothing about the page's place in a file or a reference is used.

This is the detector's reference I/O (v1.3), the same arithmetic, so that its threshold holds.
"""

from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher

LINK_DIM = 68  # values the link head takes for a pair of tables
LOGIT_CUT = 4.401722192764282  # the head's threshold, fixed on calibration pages before any comparison
VETO = -12.0  # at or below this, the head is sure two scan tables are not one: a join by heocr's rules is undone
FOOT, HEAD = 0.72, 0.28  # shares of the page's height: a table ends below the first, or starts above the second
WIDTH = 1040  # pixels: the page is measured at this width


def _runs(mask):
    import numpy as np

    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return list(zip(edges[::2], edges[1::2]))


def _peaks(hist, threshold):
    import numpy as np

    return np.asarray([(a + b - 1) / 2 for a, b in _runs(hist > threshold)], dtype=np.float32)


def near_edge(box) -> bool:
    """A table box (shares of the page) that could end a page's table or start one."""
    return box[3] >= FOOT or box[1] <= HEAD


def signature(image, box):
    """The ink of a table (``box``: shares of the upright page ``image``): its rules and their spacing, where its words
    start, its line pitch, and its density."""
    import numpy as np
    from PIL import Image

    w = WIDTH
    h = round(w * image.height / image.width)
    x0, y0, x1, y1 = np.rint(np.clip(box, 0, 1) * [w, h, w, h]).astype(int)
    x0 = max(0, x0 - 12)
    x1 = min(w, x1 + 12)
    page = image.convert("L").resize((w, h), Image.Resampling.BILINEAR)
    crop = page.crop((x0, y0, x1, y1))
    lo, hi = np.percentile(np.asarray(crop)[::3, ::3], [4, 80])
    black = hi - max(25., (hi - lo) * .34)
    # The skew of the table, from every other row and column of its ink.
    gray = np.asarray(crop)
    yy, xx = np.where(gray[::2, ::2] < black)
    loss, slope = -1., 0.
    for delta in np.linspace(-.035, .035, 71):
        rows = np.bincount(np.rint(yy + delta * xx + 30).astype(int))
        cols = np.bincount(np.rint(xx - delta * yy + int(.04 * h) + 2).astype(int))
        score = rows @ rows + cols @ cols
        if score > loss:
            loss, slope = score, delta
    pix = np.asarray(crop.rotate(-np.degrees(slope), resample=Image.Resampling.BILINEAR, fillcolor=255))
    ink = pix < black
    # Rules, and the spacing between them, which does not depend on where each page was scanned.
    hp, vp = ink.mean(axis=1), ink.mean(axis=0)
    hs, vs = _peaks(hp, .48), _peaks(vp, .49)
    mask = ink.copy()
    mask[hp > .38, :] = False
    mask[:, vp > .44] = False
    # Where words start: right edges that repeat are columns, also with no rule between them.
    right = mask[:, :-1] & ~mask[:, 1:]
    starts = right.sum(0)
    whitespace = np.cumsum(np.pad(mask.astype("int16"), ((0, 0), (0, 15))), axis=1, dtype=np.int32)
    clear = (whitespace[:, 14:14 + len(starts)] - whitespace[:, :len(starts)]) == 0
    anchors = (right & clear).sum(0)
    smooth = np.convolve(anchors, [1, 2, 3, 2, 1], mode="same")
    peaks = []
    for j in np.argsort(-smooth):
        if smooth[j] < 16 or len(peaks) == 4:
            break
        if all(abs(int(j) - k) > 70 for k in peaks):
            peaks.append(int(j))
    peaks = np.sort(peaks).astype(float)
    # The type's size and the leading, from the rows of ink.
    profiles = []
    for band in np.array_split(mask, 7, axis=1):
        z = band.mean(axis=1)
        z -= z.mean()
        ac = np.correlate(z, z, "full")[len(z) - 1:len(z) + 39]
        profiles.append(np.pad(ac / (ac[0] + 1e-8), (0, 40 - len(ac))))
    ac = np.mean(profiles, axis=0)
    pitch = int(np.argmax(ac[15:34])) + 15
    profile = np.zeros(w + 1)
    profile[x0:x0 + len(anchors)] = np.minimum(anchors, 90)
    profile = np.convolve(profile, [1, 2, 3, 4, 3, 2, 1], mode="same")
    profile = profile / (np.linalg.norm(profile) + 1e-6)
    return vs, hs, peaks, ac, pitch, profile, np.array([vp.max(), hp.max(), mask.mean() * 5,
                                                        np.mean(mask[:, 1:] != mask[:, :-1]) * 8,
                                                        np.mean(mask[1:] != mask[:-1]) * 8])


NUMBER = re.compile(r"(?<![0-9/])(?:\d{1,3}[.])?(\d{1,3})[.)](?!\d)")


def _numbers(rows):
    """The run of item numbers that open the rows (``1.``, ``2)``, also ``1.14.``): first, last, length, share."""
    stream = []
    for row in rows:
        raw = " ".join(cell.text for cell in row[:2])
        for hit in NUMBER.finditer(raw):
            n = int(hit.group(1))
            if n and (not stream or stream[-1] != n):
                stream.append(n)
    if not stream:
        return (0, 0, 0, 0)
    runs = []
    for j, n in enumerate(stream):
        path = max((runs[i] for i in range(j) if 0 < n - stream[i] <= 3), key=len, default=[])
        runs.append(path + [n])
    best = max(runs, key=len)
    return best[0], best[-1], len(best), len(best) / len(stream)


def describe(page, table):
    """A table block (with its ``_scan_signature``) on its page, for ``link_features``; None when it cannot be."""
    import numpy as np

    if table._scan_signature is None:
        return None
    box = np.asarray(table.bbox, dtype=float) / np.array([page.width, page.height] * 2)
    rows = table.cells or []
    if (not np.isfinite(box).all() or np.any(box < -.05) or np.any(box > 1.05) or len(rows) < 2
            or (box[2] - box[0]) < .10 or (box[3] - box[1]) < .08):
        return None
    head = [" ".join(cell.text.casefold().split()) for cell in rows[0]]
    labels = " ".join(head)
    header = bool(labels.strip()) and not any(ch.isdigit() for ch in labels) and len(labels.split()) <= 10
    cuts = [sorted({round(v / page.width, 5) for cell in row if cell.bbox for v in cell.bbox[::2]}) for row in rows]
    edges = max(Counter(tuple(x) for x in cuts).items(), key=lambda x: x[1])[0]
    return box, _numbers(rows), head, header, edges, table._scan_signature


def _spacing(x, y):
    import numpy as np

    if min(len(x), len(y)) < 2:
        return [0., 0., 0.]
    a, b = np.diff(x), np.diff(y)
    err = np.abs(a[:, None] - b).min(axis=1)
    return [float(np.min(err) <= 2), float(np.mean(err <= 3)), np.exp(-np.mean(err) / 6)]


def _alignment(a, b):
    """How well strips of the two word-start profiles agree on one shift (each page is scanned at its own offset)."""
    import numpy as np

    stripes = []
    for lo, hi in [(40, 443), (443, 785), (785, 1001)]:
        x, y = a[lo:hi], b[lo - 32:hi + 32]
        stripes.append(np.correlate(y, x, "valid") / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-8))
    stripes = np.asarray(stripes)
    best = np.argmax(stripes.mean(axis=0))
    match = stripes[:, best]
    return [*match, match.mean(), match.min(), np.max(stripes.min(axis=0)),
            np.max(np.prod(stripes, axis=0)), np.sort(match)[1], abs(best - 32) / 32]


def link_features(earlier, later):
    """The head's input for two ``describe`` results in reading order."""
    import numpy as np

    a, (sa, ea, na, qa), ha, la, ca, (va, ua, xa, aa, pa, da, ta) = earlier
    b, (sb, eb, nb, qb), hb, lb, cb, (vb, ub, xb, ab, pb, db, tb) = later
    gap = sb - ea
    serial = [na > 1, nb > 1, min(na, nb, 6) / 6, min(qa, qb), sb == 1, sa == 1,
              bool(na * nb and gap == 1), bool(na * nb and 1 <= gap <= 3), bool(na * nb and gap <= 0),
              bool(na * nb and abs(gap - 1) > 2), bool(min(na, nb) >= 3 and gap == 1)]
    s, t = " ".join(ha), " ".join(hb)
    corr = SequenceMatcher(None, s, t).ratio() if s and t else 0
    header = [la, lb, la and lb, len(ha) == len(hb), corr, la and lb and corr > .77, la and lb and corr < .5,
              min(1, len(s) / 60), min(1, len(t) / 60)]
    columns = [len(ca) == len(cb), abs(len(ca) - len(cb)) / 4]
    if len(ca) == len(cb) and len(ca) >= 3:
        err = np.abs(np.asarray(ca) - cb)
        dw = abs(np.diff(ca) - np.diff(cb))
        columns.extend([err.max() * 12, err.mean() * 15, dw.max() * 20, dw.mean() * 25])
    else:
        columns.extend([1] * 4)
    geometry = [1 - a[3], b[1], abs(a[0] - b[0]) * 12, abs(a[2] - b[2]) * 12, abs((a[2] - a[0]) - (b[2] - b[0])) * 15]
    ink = [len(va) >= 2, len(vb) >= 2, len(ua) >= 3, len(ub) >= 3, (len(va) >= 2) == (len(vb) >= 2),
           (len(ua) >= 3) == (len(ub) >= 3), min(len(va), len(vb), 3) / 3, min(len(ua), len(ub), 6) / 6,
           *_spacing(va, vb), *_spacing(xa, xb), np.max(np.correlate(da, db, "full")[len(db) - 41:len(db) + 40]),
           pa == pb, abs(pa - pb) / 5, np.abs(aa - ab).mean() * 10, np.abs(aa[15:34] - ab[15:34]).mean() * 10,
           np.linalg.norm(aa[15:34] - ab[15:34]),
           np.dot(aa[15:34], ab[15:34]) / (1e-6 + np.linalg.norm(aa[15:34]) * np.linalg.norm(ab[15:34])),
           *abs(ta - tb), np.mean(abs(ta - tb)), abs(len(va) - len(vb)) / 4]
    out = np.clip(np.array(serial + header + columns + geometry + ink + _alignment(da, db), dtype=np.float32), -1, 1)
    if out.shape != (LINK_DIM,) or not np.isfinite(out).all():
        raise ValueError(f"link features: {out.shape}")
    return out


def edge(blocks, page, *, bottom: bool):
    """The page's one scan table that ends low enough (``bottom``) or starts high enough to be a part; else None."""
    choices = [b for b in blocks if b.kind == "table" and b.bbox and b.role == "body" and not b.half
               and (b.bbox[3] >= FOOT * page.height if bottom else b.bbox[1] <= HEAD * page.height)]
    return choices[0] if len(choices) == 1 and choices[0]._scan_signature is not None else None


def logits(pairs) -> list[float]:
    """The head's logit for each (earlier, later) pair of ``describe`` results."""
    import numpy as np

    from heocr.pdf import scantables

    if not pairs:
        return []
    features = np.stack([link_features(a, b) for a, b in pairs])
    (out,) = scantables._session(scantables.PATH).run(
        ["continuation_logit"], {"page_ink": np.zeros((1, 1, scantables.HEIGHT, scantables.WIDTH), dtype=np.float32),
                                 "pair_features": features})
    return [float(v) for v in out[:, 0]]
