"""Keep a damaged layer's settled figures in their own OCR slots, never as extra text."""

from collections import Counter, defaultdict
from itertools import pairwise
import re

from heocr import repairs

# Bound pair comparisons on a dense page. Over budget, keep the warning.
_MAX_PAIRS = 250_000
_FIGURE = re.compile(r"[0-9]+(?:[.,:/-][0-9]+)*")


def _printed(run):
    # PDFium can supply the two numbers on an RTL line in either order.
    # Read the glyphs of this number only, from the left as printed.
    atoms = sorted(run, key=lambda a: a.x0)
    value = "".join(a.text for a in atoms)
    if not _FIGURE.fullmatch(value) or any(a.unsure_digit or a.reflected_number for a in atoms):
        return None
    if any(a.cx >= b.x0 or b.x0 - a.x1 > .4 * min(a.height, b.height) for a, b in pairwise(atoms)):
        return None
    return value, (atoms[0].x0, min(a.y0 for a in atoms), atoms[-1].x1, max(a.y1 for a in atoms))


def _overlaps(a, b):
    return all(min(a[i + 2], b[i + 2]) - max(a[i], b[i]) >= .5 * min(a[i + 2] - a[i], b[i + 2] - b[i])
               for i in (0, 1))


def _partner(value, box, hits):
    if not 1 <= len(hits) <= 2:
        return None
    line, start = hits[0]
    other, end = hits[-1]
    if line is not other:
        return None
    if len(hits) == 2:
        # A single hyphenated number can come back in two adjacent pieces,
        # even in reverse word order. Never join two neighbouring amounts.
        a, b = sorted((start["bbox"], end["bbox"]))
        if ("-" not in value or not line.text[start["end"]:end["start"]].isspace()
                or not 0 <= b[0] - a[2] <= .5 * min(a[3] - a[1], b[3] - b[1])):
            return None
    left = min(item["bbox"][0] for _, item in hits)
    right = max(item["bbox"][2] for _, item in hits)
    old = line.text[start["start"]:end["end"]]
    overlap = min(right, box[2]) - max(left, box[0])
    if overlap < .78 * max(right - left, box[2] - box[0]):
        # A list label's OCR box includes the full stop. Allow its extra
        # width only for a leading digit almost entirely inside that box.
        if not (len(value) == len(old) == 1 and start["start"] == 0 and line.text[1:3] == ". "
                and overlap >= .9 * (box[2] - box[0]) and overlap >= .6 * (right - left)):
            return None
    if any(line.text[item["start"]:item["end"]] != item["text"] or not _FIGURE.fullmatch(item["text"])
           for _, item in hits):
        return None
    if re.sub(r"[0-9\s]", "", old) != re.sub("[0-9]", "", value):
        return None
    return line, start, end, old


def retain(blocks, runs):
    """Return the count and character delta. Require unique partners in both directions."""
    lines = [line for block in blocks if block.lines and block.text == "\n".join(l.text for l in block.lines)
             for line in block.lines]
    slots = [(line, item) for line in lines for item in line.number_boxes or ()]
    if not slots or len(slots) * len(runs) > _MAX_PAIRS:
        return 0, 0
    claims = Counter()
    pairs = []
    for run in runs:
        printed = _printed(run)
        if printed is None:
            continue
        value, box = printed
        hits = [(line, item) for line, item in slots if _overlaps(box, item["bbox"])]
        claims.update(id(item) for _, item in hits)
        pair = _partner(value, box, hits)
        if pair:
            pairs.append((value, *pair))
    unique = [(v, line, a, b, old) for v, line, a, b, old in pairs if claims[id(a)] == claims[id(b)] == 1]
    confirmed = {v for v, _, _, _, old in unique if old == v}
    edits = defaultdict(list)
    for value, line, first, last, old in unique:
        if old == value:
            continue
        delta = len(value) - len("".join(old.split()))
        # A clipped prefix can be absent from the picture. Require the same
        # complete number independently read at another place before extending it.
        if abs(delta) > 1 or ((delta or first is not last) and value not in confirmed):
            continue
        if not delta and first is last and re.sub("[0-9]", "#", value) != re.sub("[0-9]", "#", old):
            continue  # moving a decimal point or changing the grouping needs stronger evidence
        edits[id(line)].append((first, last, old, value))
    count = difference = 0
    for block in blocks:
        changes = Counter()
        for line in block.lines or ():
            # Edit right to left in the string so that earlier offsets stay valid.
            for first, last, old, value in sorted(edits.get(id(line), ()), key=lambda e: -e[0]["start"]):
                start, end = first["start"], last["end"]
                line.text = line.text[:start] + value + line.text[end:]
                shift = len(value) - len(old)
                for item in line.number_boxes:
                    if item["start"] >= end:
                        item["start"] += shift
                        item["end"] += shift
                if first is not last:
                    line.number_boxes.remove(last)
                    first["bbox"] = [*map(min, first["bbox"][:2], last["bbox"][:2]),
                                     *map(max, first["bbox"][2:], last["bbox"][2:])]
                first.update(text=value, end=start + len(value))
                changes[old, value] += 1
                difference += len(value) - len("".join(old.split()))
                count += 1
        if changes:
            block.text = "\n".join(line.text for line in block.lines)
            block.repairs.extend(repairs.record(repairs.OCR_LAYER_FIGURES, changes))
    return count, difference
