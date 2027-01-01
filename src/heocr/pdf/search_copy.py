"""Keep native type once when an invisible search copy is superimposed on it."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import ctypes
import re


def ink(raw, obj, mode):
    """True for painted text, False for search text, None for uncertain or clipping modes."""
    if mode == 3:
        return False
    if mode not in (0, 1, 2):
        return None
    colors = (raw.FPDFPageObj_GetFillColor, raw.FPDFPageObj_GetStrokeColor)
    rgba = [ctypes.c_uint() for _ in range(4)]
    for get in (colors if mode == 2 else (colors[mode],)):
        if not get(obj, *rgba):
            return None
        if rgba[3].value:
            return True
    return False


def _string(group):
    return "".join(a.text for a in sorted(group, key=lambda a: a.cx))


def _bounds(group):
    return (min(a.x0 for a in group), min(a.y0 for a in group),
            max(a.x1 for a in group), max(a.y1 for a in group))


def _same(first, second):
    # PDF text can hold a Hebrew run in either direction. Never equate reversed digits.
    return first == second or (first.isalpha() and first == second[::-1] and any("א" <= c <= "ת" for c in first))


def remove_copies(text):
    """Return counts of discarded characters and conflicting runs. Never remove painted atoms.

    A close registration is sufficient for a single pair. Some search layers
    instead compress every label into a narrow strip centred in its cell.
    Only trust this looser geometry with redundant evidence across the page.
    """
    if not text.search_runs or len(text.atoms) > 40000:
        return 0, 0
    visible, copies = defaultdict(list), defaultdict(list)
    for a in text.atoms:
        if not a.is_space and a.run[0] not in text.unknown_runs:
            (copies if a.run[0] in text.search_runs else visible)[a.run].append(a)
    if not copies or not visible:
        return 0, 0
    # Match the extents of complete objects, never a shared prefix or a neighbouring cell.
    boxes = defaultdict(list)
    for group in visible.values():
        box = _bounds(group)
        boxes[round(box[0]), round(box[1])].append((box, group))
    drop = {}
    budget = 20 * len(text.atoms)
    for run, group in copies.items():
        box = _bounds(group)
        x, y = round(box[0]), round(box[1])
        bins = [boxes.get((i, j), ()) for i in range(x - 1, x + 2) for j in range(y - 1, y + 2)]
        budget -= sum(map(len, bins))
        if budget < 0:
            return 0, 0
        candidates = [other for nearby in bins for bounds, other in nearby
                      if all(abs(a - b) <= 0.75 for a, b in zip(box, bounds))]
        if len(candidates) == 1 and "\ufffd" not in _string(candidates[0]):
            drop[run] = not _same(_string(group), _string(candidates[0]))
    _compressed(visible, copies, drop)
    if not drop:
        return 0, 0
    text.atoms = [a for a in text.atoms if a.run not in drop]
    return sum(len(copies[k]) for k in drop), sum(drop.values())


def _compressed(visible, copies, drop):
    if len(copies) < 8:
        return
    painted = sorted((a for g in visible.values() for a in g), key=lambda a: a.cy)
    ys = [a.cy for a in painted]
    letters = Counter(a.text for a in painted if a.text.isalnum())
    repeated = Counter(a.text for g in copies.values() for a in g if a.text.isalnum())
    if not letters or sum((letters & repeated).values()) < 0.9 * max(letters.total(), repeated.total()):
        return
    # Do not turn a page with many objects on top of one another into a quadratic search.
    budget = 200 * len(painted)
    matches = {}
    placeholders = {}
    anchors = []
    fonts = Counter()
    for run, group in copies.items():
        left, top, right, bottom = _bounds(group)
        y = (top + bottom) / 2
        width = right - left
        # A period stretched across the width of an otherwise blank entry
        # can be an accessibility placeholder. Never use it as a match.
        if len(group) == 1 and group[0].text == "." and width > 2 * (bottom - top):
            placeholders[run] = (top, bottom)
            continue
        if bottom - top > 3 or width <= 0:
            continue
        lo, hi = bisect_left(ys, y - 16), bisect_right(ys, y + 16)
        budget -= hi - lo
        if budget < 0:
            return
        # A centred half-width search box may describe right-aligned print.
        margin = width * 0.65 + 2
        near = [a for a in painted[lo:hi] if left - margin <= a.cx <= right + margin
                and abs(a.cy - y) <= 1.6 * (a.y1 - a.y0) and a.y1 - a.y0 >= 2 * (bottom - top)]
        # A search row can be displaced by one baseline. Neighbouring
        # rows corroborate the layer, never certify agreement on this row.
        tight = _string([a for a in near if a.y0 - 1 <= y <= a.y1 + 1])
        word = _string(group)
        same = _contains(tight, word)
        if sum(c.isalnum() for c in word) >= 3 and (
            same or _contains(_string([a for a in near if a.y1 + 1 < y]), word)
            or _contains(_string([a for a in near if a.y0 - 1 > y]), word)
        ):
            anchors.append(y)
            fonts[run[1]] += 1
        matches[run] = same, bool(near)
    if len(set(round(y / 10) for y in anchors)) < 3 or len(anchors) < len(matches) * 0.55:
        return
    anchors.sort()
    for run, (same, close) in matches.items():
        if fonts[run[1]] >= 3 and (same or close):
            drop[run] = not same
    for run, (top, bottom) in placeholders.items():
        if fonts[run[1]] >= 3 and bisect_right(anchors, bottom) > bisect_left(anchors, top):
            drop[run] = True


def _contains(shown, word):
    if not any(c.isdigit() for c in word):
        return word in shown or (word.isalpha() and word[::-1] in shown and any("א" <= c <= "ת" for c in word))
    if re.search(r"(?<![\d.,+-])" + re.escape(word) + r"(?![\d.,])", shown):
        return True
    if word.startswith("(") and word.endswith(")") and word[1:-1].replace(",", "").isdigit():
        return ")" + word[1:-1] + "(" in shown
    return False
