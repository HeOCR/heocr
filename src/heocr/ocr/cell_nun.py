"""Distinguish a clipped final nun from the vav beside it in a Hebrew cell."""

import re


def _descends(image, word):
    """Use the other letters of this word as the baseline and the adjacent vav as a ruler."""
    import numpy as np

    x, y, right, bottom = map(round, word.bbox)
    if not (0 <= x < right <= image.width and 0 <= y <= bottom - 20 and bottom == image.height):
        return False
    ink = np.asarray(image.crop((x, y, right, bottom)).convert("L")) < 160
    edges = np.flatnonzero(np.diff(np.r_[False, ink.any(axis=0), False].astype(int)))
    if len(edges) != 2 * len(word.text):
        return False  # touching letters or a split stroke
    glyphs = [ink[:, a:b] for a, b in edges.reshape(-1, 2)]
    last, vav = glyphs[:2]  # left to right
    height = len(ink)
    baseline = int(np.where(vav)[0][-1]) + 1
    if not (0.15 * baseline <= height - baseline <= 0.45 * baseline):
        return False
    if any(abs(int(np.where(g)[0][-1]) + 1 - baseline) > 1 for g in glyphs[2:]):
        return False
    width = last.shape[1]
    if not (2 <= width <= 0.3 * baseline and abs(width - vav.shape[1]) <= 1):
        return False
    # Both uprights start at the roof. Only the final stroke continues at
    # full weight to the cut, without a gap or a change of column.
    return all(g.all(axis=0).sum() >= g.shape[1] / 2 for g in (last, vav[:baseline]))


def clipped_nun(image, lines, text):
    """Change only an aligned last row retained verbatim from the word reader."""
    prefix, sep, row = text.rpartition("\n")
    if not sep or "וו" not in row:
        return text
    line = lines[-1]
    words = line.words
    if (line.text != row or row != " ".join(w.text for w in words)
            or not re.fullmatch(r"[א-ת]+(?: [א-ת]+)+", row)
            or any(w.inserted for w in words)
            or any(a.bbox[0] <= b.bbox[2] for a, b in zip(words, words[1:]))):
        return text
    tokens = [w.text[:-1] + "ן" if re.fullmatch(r"[א-ת]{2,}וו", w.text) and _descends(image, w)
              else w.text for w in words]
    return prefix + sep + " ".join(tokens)
