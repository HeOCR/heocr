"""Reading order for plain RTL prose beside short, anchored margin headings."""

from dataclasses import replace
import re
from statistics import median

from heocr.ocr.layout import _HEBREW

_GROUPED_AMOUNT = re.compile(r"\d{1,3}(?:[,.]\d{3})+(?:\.\d+)?")


def _middle(line):
    return (line.bbox[1] + line.bbox[3]) / 2


def _has_amount_rows(lines):
    return sum(len(_GROUPED_AMOUNT.findall(l.text)) >= 2 for l in lines) >= 2


def margin_headings(lines, width, page_height):
    """Place a recurring rail of short headings before their body lines."""
    if len(lines) < 12 or _has_amount_rows(lines):
        return None
    height = median(line.bbox[3] - line.bbox[1] for line in lines)
    if height <= 0:
        return None
    body = [line for line in lines if _middle(line) < .90 * page_height]
    long = [line for line in body if line.bbox[2] - line.bbox[0] >= .41 * width
            and len(_HEBREW.findall(line.text)) >= 20]
    if len(long) < 7:
        return None
    left, right = min(l.bbox[0] for l in long), max(l.bbox[2] for l in long)
    if right - left < .54 * width:
        return None
    for edge, note_end, body_end in ((left, 2, 0), (right, 0, 2)):
        sign = -1 if note_end == 2 else 1
        notes = [l for l in body if sign * (l.bbox[note_end] - edge) >= .40 * height]
        if len(notes) < 2 or any(l.bbox[2] - l.bbox[0] > .17 * width
                                or len(l.words) > 6 or len(_HEBREW.findall(l.text)) < 3 for l in notes):
            continue
        note_ids = {id(l) for l in notes}
        flow = [l for l in body if id(l) not in note_ids and sign * (l.bbox[body_end] - edge) <= .55 * height]
        if len(flow) + len(notes) != len(body):
            continue
        spaced = _attach(flow, notes, height)
        if spaced is None:
            continue
        tail = [l for l in lines if _middle(l) >= .90 * page_height]
        ordered = [l for l, _ in spaced] + sorted(tail, key=lambda l: (round(_middle(l) / height), l.text.isdecimal()))
        if [id(l) for l in ordered] == [id(l) for l in lines]:
            return None
        return [replace(l, paragraph=(f"margin:{i}", "0")) if i is not None else l
                for l, i in spaced] + ordered[len(spaced):]
    return None


def _attach(flow, notes, height):
    # Multiline labels keep their own flow; the top line must meet a distinct opening row.
    clusters = []
    for note in sorted(notes, key=_middle):
        if clusters and _middle(note) - _middle(clusters[-1][-1]) <= height:
            clusters[-1].append(note)
        else:
            clusters.append([note])
    if not 2 <= len(clusters) <= 12 or any(len(group) > 3 for group in clusters):
        return None
    by_line = {}
    ties = []
    for i, group in enumerate(clusters):
        # Column heads printed next to a clause start align at the top, even with smaller type.
        center = group[0].bbox[1]
        nearest = min(flow, key=lambda row: abs(row.bbox[1] - center))
        distance = abs(nearest.bbox[1] - center)
        if distance > .65 * height or id(nearest) in by_line:
            return None
        ties.append(nearest.bbox[2])
        by_line[id(nearest)] = [(l, i) for l in group]
    if max(ties) - min(ties) > 3.5 * height:
        return None
    ordered = []
    for l in sorted(flow, key=_middle):
        ordered.extend(by_line.get(id(l), ()))
        ordered.append((l, None))
    return ordered


def column_order(image, lines, *, reread=None):
    """Follow sustained prose columns across verified vertical gutters."""
    if not 16 <= len(lines) <= 180 or _has_amount_rows(lines):
        return None
    height = median(l.bbox[3] - l.bbox[1] for l in lines)
    if height <= 0:
        return None
    result = _cut_columns(image, lines, height)
    if result is None:
        return None
    head, right, left, tail = result
    body = [right, left]
    for i, lane in enumerate(body):
        # An independent second seam must agree with the full-height first cut.
        inner = _cut_columns(image, lane, height)
        if inner is not None and not (inner[0] or inner[3]):
            body[i:i + 1] = [inner[1], inner[2]]
            break
    # Brief side-by-side groups can be notices, report summaries, or cells.
    # Demand sustained overlap before replacing their established traversal.
    top = max(min(l.bbox[1] for l in group) for group in body)
    bottom = min(max(l.bbox[3] for l in group) for group in body)
    if bottom - top < .35 * image.height:
        return None
    body_order = [id(l) for group in body for l in group]
    body_ids = set(body_order)
    if body_order == [id(l) for l in lines if id(l) in body_ids]:
        return None
    if reread is not None and len(body) == 3:
        reread(body)
    groups = [head, *body, tail]
    return [replace(l, paragraph=(f"column:{i}:{l.paragraph[0]}", l.paragraph[1]))
            for i, group in enumerate(groups) for l in sorted(group, key=_middle)]


def _cut_columns(image, lines, height):
    from heocr.ocr.magazine import _fragment, _words_on_sides

    first, last = min(l.bbox[0] for l in lines), max(l.bbox[2] for l in lines)
    width = last - first
    if width < 18 * height:
        return None
    cuts = set()
    step = max(1, height / 3)
    for line in lines:
        points = [line.bbox[0] - height / 2, line.bbox[2] + height / 2]
        words = sorted(line.words, key=lambda w: w.bbox[0])
        points.extend((a.bbox[2] + b.bbox[0]) / 2 for a, b in zip(words, words[1:])
                      if b.bbox[0] - a.bbox[2] >= 1.5 * height)
        cuts.update(round(x / step) * step for x in points if first + .21 * width < x < last - .21 * width)
    proposals = []
    for x in cuts:
        left, right, crossing = [], [], []
        for line in lines:
            if line.bbox[2] <= x - .30 * height:
                left.append(line)
            elif line.bbox[0] >= x + .30 * height:
                right.append(line)
            elif (split := _words_on_sides(line, x, height)) is not None:
                left.append(_fragment(line, split[0]))
                right.append(_fragment(line, split[1]))
            else:
                crossing.append(line)
        a, b = _prose_band(left, height), _prose_band(right, height)
        if a is None or b is None or min(a[1], b[1]) - max(a[0], b[0]) < 8 * height:
            continue
        top, bottom = min(a[0], b[0]), max(a[1], b[1])
        head = [l for l in crossing if l.bbox[3] < top]
        tail = [l for l in crossing if l.bbox[1] > bottom]
        if len(head) + len(tail) != len(crossing):
            continue
        for lane in (left, right):
            head.extend(l for l in lane if l.bbox[3] < top - 1.5 * height)
            tail.extend(l for l in lane if l.bbox[1] > bottom + 1.5 * height)
        outside = {id(l) for l in (*head, *tail)}
        left, right = ([l for l in lane if id(l) not in outside] for lane in (left, right))
        gap_left = max(l.bbox[2] for l in left)
        gap_right = min(l.bbox[0] for l in right)
        if gap_right - gap_left < .70 * height:
            continue
        proposals.append(((min(a[2], b[2]), gap_right - gap_left), gap_left, gap_right,
                          top, bottom, (head, right, left, tail)))
    for _, lo, hi, top, bottom, groups in sorted(proposals, key=lambda p: p[0], reverse=True):
        if _white_gutter(image, lo, hi, top, bottom):
            return groups
    return None


def _prose_band(lines, height):
    if len(lines) < 7:
        return None
    prose = [l for l in lines if len(l.words) >= 5 and len(_HEBREW.findall(l.text)) >= 20
             and sum(c.isdigit() for c in l.text) <= 4 and l.bbox[2] - l.bbox[0] >= 7 * height]
    if len(prose) < 7 or len(prose) < .65 * len(lines):
        return None
    return min(l.bbox[1] for l in prose), max(l.bbox[3] for l in prose), len(prose)


def _white_gutter(image, lo, hi, top, bottom):
    from PIL import Image

    start, stop = round(.75 * lo + .25 * hi), round(.25 * lo + .75 * hi)
    if stop <= start:
        return False
    strip = image.crop((start, int(top), stop, round(bottom))).convert("L")
    background = max(strip.resize((1, 24), Image.Resampling.BOX).tobytes())
    if background < 190:
        return False
    ink = strip.point(lambda p: 255 if p <= background - 35 else 0)
    return max(ink.resize((1, 24), Image.Resampling.BOX).tobytes()) <= 12


def reread_split_columns(image, source, columns, engine, dpi, expired, *, exclude=()):
    """Re-read three fused lanes only when both cuts remain clear on the raster."""
    from heocr.ocr.tesseract import OcrUnavailable

    if len(columns) != 3 or any(len(lane) < 7 for lane in columns):
        return 0
    height = median(l.bbox[3] - l.bbox[1] for lane in columns for l in lane)
    boxes = [[min(l.bbox[0] for l in lane), min(l.bbox[1] for l in lane),
              max(l.bbox[2] for l in lane), max(l.bbox[3] for l in lane)] for lane in columns]
    top, bottom = max(b[1] for b in boxes), min(b[3] for b in boxes)
    if bottom - top < 8 * height:
        return 0
    gutters = [(left[2], right[0]) for right, left in zip(boxes, boxes[1:])]
    if any(hi - lo < height or not _white_gutter(image, lo, hi, top, bottom)
           for lo, hi in gutters):
        return 0
    cuts = [(lo + hi) / 2 for lo, hi in gutters]
    if any(sum(line.bbox[0] < x - height and line.bbox[2] > x + height for line in source) < 2
           for x in cuts):
        return 0
    # Pad within each column and stop at the adjacent gutter. An inset anywhere
    # in the proposed crop defeats this route.
    edges = [image.width, *cuts, 0]
    crops = [(max(round(b[0] - height), round(edges[i+1])),
              max(0, round(b[1] - height / 2)),
              min(round(b[2] + height), round(edges[i])),
              min(image.height, round(b[3] + height / 2))) for i, b in enumerate(boxes)]
    if any(max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])
           for a in crops for b in exclude):
        return 0
    count = 0
    for old, box in zip(columns, crops, strict=True):
        if expired():
            break
        try:
            read = engine.recognize(image.crop(box), dpi=dpi, psm=6)
        except OcrUnavailable:
            continue
        count += _recover_words(old, read.lines, box[0], box[1], height)
    return count


def _recover_words(old, fresh, x, y, height):
    """Keep every original word. Confirm added words against their physical line."""
    count = 0
    for i, line in enumerate(old):
        if (not line.words or line.text != " ".join(w.text for w in line.words)
                or line.marks_turned or line.marks_unsure or line.number_readings or line.latin_runs_reread):
            continue
        close = [l for l in fresh if abs(_middle(l) + y - _middle(line)) <= .46 * height]
        if len(close) != 1:
            continue
        candidate = close[0]
        delta = len(candidate.words) - len(line.words)
        if not 1 <= delta <= 2 or candidate.text != " ".join(w.text for w in candidate.words):
            continue
        anchored, extra = [], []
        for w in candidate.words:
            match = len(anchored)
            if (match < len(line.words) and w.text == line.words[match].text
                    and abs(w.bbox[0] + x - line.words[match].bbox[0]) <= height):
                anchored.append(line.words[match])
            elif (w.confidence >= 90 and _HEBREW.fullmatch(w.text[:1])
                  and (w.bbox[2] + x <= line.bbox[0] or w.bbox[0] + x >= line.bbox[2])):
                coords = [a + (y if j % 2 else x) for j, a in enumerate(w.bbox)]
                word = replace(w, bbox=coords)
                extra.append((match, word))
            else:
                break
        else:
            if len(anchored) == len(line.words) and len(extra) == delta:
                from heocr.ocr.magazine import _fragment

                for at, word in reversed(extra):
                    anchored.insert(at, word)
                old[i] = _fragment(line, anchored)
                count += delta
    return count
