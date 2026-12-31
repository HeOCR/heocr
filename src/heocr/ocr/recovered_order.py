"""Position body print recovered from the ink removed as a possible stamp."""

from statistics import median


def _ruled(image, scale, left, top, right, bottom):
    """Reject table borders, ruling and underlines in the gap."""
    import numpy as np

    box = tuple(round(v * scale) for v in (left, top, right, bottom))
    dark = np.asarray(image.crop(box).convert("L")) < 150
    if not dark.size or dark.mean(axis=0).max() > .75:
        return True
    # Dense Hebrew print can cover most of a row, but leaves spaces.
    run = b"\x01" * max(1, round(dark.shape[1] / 6))
    return any(run in row.tobytes() for row in dark)


def _words(text):
    return sum(any("א" <= c <= "ת" for c in word) for word in text.split())


def place(blocks, first, image, scale):
    """Move an intact suffix only when it fills a gap in a single column.

    The ordinary pass must have seen print at the join. A stamp on its
    own, or one across an already complete paragraph, isn't a gap.
    """
    start = len(blocks)
    while start > first and "ocr_stamp_text" in blocks[start - 1].flags:
        if "ocr_stamp_text_reconciled" in blocks[start - 1].flags:
            break
        start -= 1
    if start == len(blocks) or start <= first:
        return
    tail = blocks[start:]
    if any(b.kind != "text" or not b.lines for b in tail):
        return
    lines = [line for b in tail for line in b.lines]
    if len(lines) < 2 or any(not line.bbox for line in lines):
        return
    width, height = image.width / scale, image.height / scale
    boxes = [line.bbox for line in lines]
    top, bottom = boxes[0][1], boxes[-1][3]
    left, right = min(b[0] for b in boxes), max(b[2] for b in boxes)
    h = median(b[3] - b[1] for b in boxes)
    if not (.13 * height < top < bottom < .85 * height and h > 0
            and right - left >= .48 * width and left < .35 * width and right > .65 * width):
        return
    # Require a paragraph. Short introductory lines can travel
    # with it, at the same right margin. No short trailing signature.
    if any(b[2] - b[0] <= .35 * width or _words(line.text) < 5
           for b, line in zip(boxes[-2:], lines[-2:])):
        return
    if any(abs(b[2] - right) > h or _words(line.text) < 2
           for b, line in zip(boxes[:-2], lines[:-2])):
        return
    if any(not .6 * h <= b[3] - b[1] <= 1.5 * h for b in boxes):
        return
    if any(not -.25 * h <= b[1] - a[3] <= h for a, b in zip(boxes, boxes[1:])):
        return

    cut = _gap(blocks[first:start], top, bottom, left, right, h, image, scale)
    if cut is not None:
        cut += first
        blocks[cut:] = tail + blocks[cut:start]


def _gap(ordinary, top, bottom, left, right, h, image, scale):
    # Find one cut in reading order. Small pieces beside the recovered
    # lines stay with their original block. Never split an existing block.
    anchor = False
    above = below = cut = None
    width = image.width / scale
    for i, block in enumerate(ordinary):
        if not block.bbox:
            return
        _, y, _, base = block.bbox
        if y >= bottom:
            if cut is None:
                cut = i
            if below is None and _words(block.text) >= 2:
                below = block
            continue
        if cut is not None or base > bottom + .4 * h:
            return
        if base <= top:
            if _words(block.text) >= 2:
                above = block
            continue
        if block.kind != "text" or not block.lines:
            return
        for line in block.lines:
            if not line.bbox:
                return
            a, _, b, u = line.bbox
            if u <= top:
                if _words(line.text) >= 2:
                    above = block
                continue
            if b - a > .3 * width or ((b < left - h or a > right + h) and _words(line.text)):
                return
        anchor |= "covered_by_stamp" in block.flags
    if not anchor or above is None or below is None:
        return
    for block in (above, below):
        if (block.kind != "text" or not block.lines or "ocr_stamp_text" in block.flags
                or abs(block.bbox[2] - right) > .14 * width):
            return
    y0 = min(top, above.bbox[3])
    y1 = below.bbox[1]
    if top - y0 > 3.5 * h or y1 - bottom > 3.5 * h:
        return
    if any(b.kind == "table" and b.bbox[1] < y1 and b.bbox[3] > y0 for b in ordinary):
        return
    if not _ruled(image, scale, left, y0, right, y1):
        return cut
