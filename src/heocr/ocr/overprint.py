"""Print under stamps, signatures and shading in another ink (``ocr_under_stamps``).

A stamp over a name joins its letters, and Tesseract misreads the line or drops it. The stamp's ink is coloured, or paler
than the print. Where such ink crosses the print, it is taken out of the image Tesseract reads; the print itself is left
as it is. What the stamp says is read on its own, so that nothing is lost. Words under a stamp that the reading is not
sure of are reported as covered.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from statistics import mean

from heocr.ocr.tesseract import OcrLine, OcrUnavailable
from heocr.ocr.tickboxes import _blobs

COLOUR = 45  # spread between a pixel's channels, above the paper's own, from which it is coloured ink
PRINT = 0.2  # share of the way from the print's level (0) to the paper's (1) up to which a pixel is print
PALE = 0.8  # and up to which it is ink at all
OUT = 0.42  # ink paler than this is taken out
MIN_PATCH_PT = (16.0, 9.0)  # a stamp, a signature or a shaded field is at least this wide and high
SOLID = 0.4  # share of a patch in pale ink from which it is shading
STAMP_PT = (42.0, 20.0)  # anything else is at least this wide and high
JOIN_PT = 5.0  # marks this near each other belong together
MERGE_PT = 9.0  # and patches this near are one
MAX_PATCH_PT = (330.0, 170.0)  # larger is a picture or a coloured page
MAX_PATCHES = 12
MAX_SHARE = 0.10  # of the page in other ink: above this it is the page that is pale or coloured
CROSSED = 0.012  # share of a patch that is print: a patch with none covers nothing and stays
MORE = 4.0  # and that share is this many times what it is in the rest of the page
PALE_LETTERS = 0.07  # share of a page's letters that are pale to the core: above this its print is uneven, and only colour counts
TOUCH_PT = 1.5  # ... or coloured ink lies against the print over this many square points: a stamp may catch one letter only
AWAY = 0.4  # share of a patch's other ink that stands clear of the print
STAMP_SURE = 85.0  # mean confidence from which the stamp's own text is given
COVERED_BELOW = 70.0  # a word under a patch read with less confidence is reported
ALTERNATIVE_GAIN = 15.0  # confidence points needed to replace a weak first reading
BLOCK_PSM = 6


@dataclass
class Patch:
    bbox: tuple[int, int, int, int]  # pixels
    kind: str  # pale: told from the print by its level; colour: by its colour alone


def _levels(gray) -> tuple[float, float] | None:
    import numpy as np

    sample = gray[::5, ::5]
    paper = float(np.percentile(sample, 80))
    dark = sample[sample < paper - 70]
    return (float(np.percentile(dark, 12)), paper) if dark.size > 40 else None


def _spread(image):
    import numpy as np
    from PIL import ImageChops

    if image.mode in ("L", "1", "I", "I;16"):
        return None
    red, green, blue = image.convert("RGB").split()
    most, least = (chop(chop(red, green), blue) for chop in (ImageChops.lighter, ImageChops.darker))
    spread = np.asarray(ImageChops.subtract(most, least)).astype(np.int16)
    return spread - int(np.percentile(spread[::5, ::5], 60))


def _grown(mask, by: int):
    """The mask with ``by`` pixels more on every side (a box blur is many times faster than a maximum filter)."""
    import numpy as np
    from PIL import Image, ImageFilter

    by = min(by, 7)  # beyond this a single pixel is lost in the blur's rounding
    return np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.BoxBlur(by))) > 0


def _merged(boxes: list[list[int]], near: int, largest: tuple[float, float]) -> list[list[int]]:
    """Boxes near each other as one, unless that would be larger than a stamp can be: two stamps may touch."""
    boxes = [list(b) for b in boxes]
    i = 0
    while i < len(boxes):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            both = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
            if (a[0] - near <= b[2] and b[0] - near <= a[2] and a[1] - near <= b[3] and b[1] - near <= a[3]
                    and both[2] - both[0] <= largest[0] and both[3] - both[1] <= largest[1]):
                boxes[i] = both
                del boxes[j]
                i = -1
                break
        i += 1
    return boxes


def _unevenly_printed(share, dpi: float) -> bool:
    """Whether the page's own print is pale in places, as with worn toner or a faint copy: then pale ink is print."""
    import numpy as np

    pt = dpi / 72
    factor = max(1, round(dpi / 150))
    heights = 3.5 * pt, 24 * pt
    letters = pale = 0
    marks = [b for b in _blobs(share < PALE, factor) if heights[0] <= b[3] - b[1] <= heights[1] and b[2] - b[0] <= 3 * heights[1]]
    for x0, y0, x1, y1 in marks[::max(1, len(marks) // 900)]:
        inside = share[y0:y1, x0:x1]
        ink = inside[inside < PALE]
        if ink.size < 12:
            continue
        letters += 1
        pale += float(np.percentile(ink, 12)) > PRINT
    return letters >= 20 and pale > PALE_LETTERS * letters


def take_out(image, dpi: float, grey: bool = True) -> tuple[object, list[Patch]]:
    """``(the image without other ink over its print, where that was)``; the image itself when there is none.
    Without ``grey`` only coloured ink counts: a thin line of a faint or copied page is pale too, a colour is not print."""
    import numpy as np
    from PIL import Image

    gray = np.asarray(image.convert("L")).astype(np.float32)
    levels = _levels(gray)
    if levels is None:
        return image, []
    dark, paper = levels
    share = (gray - dark) / max(1.0, paper - dark)
    spread = _spread(image)
    coloured = (spread > COLOUR) & (share < 0.9) if spread is not None else np.zeros(gray.shape, dtype=bool)
    if not grey and not coloured.any():
        return image, []
    if not grey or _unevenly_printed(share, dpi):
        pale = np.zeros(gray.shape, dtype=bool)
    else:
        pale = (share >= PRINT) & (share <= PALE) & ~_grown(share < PRINT, max(1, round(dpi / 150)))  # a letter's rim is pale too
    other = pale | coloured
    if not 0 < other.mean() <= MAX_SHARE:
        return image, []
    pt = dpi / 72
    factor = max(2, round(JOIN_PT * pt / 2))
    height, width = gray.shape[0] // factor * factor, gray.shape[1] // factor * factor
    tiles = other[:height, :width].reshape(height // factor, factor, width // factor, factor).mean(axis=(1, 3)) >= 0.1
    marks = [[v * factor for v in b] for b in _blobs(tiles, 1)]
    marks = [m for m in marks if (m[2] - m[0]) >= 0.5 * MIN_PATCH_PT[0] * pt or (m[3] - m[1]) >= 0.7 * MIN_PATCH_PT[1] * pt]
    grow = round(2 * pt)
    print_ = (share < PRINT) & ~coloured
    clear_of_print = other & ~_grown(print_, max(2, round(dpi / 50)))
    merged = _merged(marks, round(MERGE_PT * pt), (MAX_PATCH_PT[0] * pt, MAX_PATCH_PT[1] * pt))
    elsewhere = np.ones(gray.shape, dtype=bool)
    for x0, y0, x1, y1 in merged:
        elsewhere[max(0, y0 - grow):y1 + grow, max(0, x0 - grow):x1 + grow] = False
    ink = (other | print_) & elsewhere
    usual = float((clear_of_print & elsewhere).sum() / ink.sum()) if ink.sum() > 2000 else 1.0
    patches: list[Patch] = []
    out = None
    for x0, y0, x1, y1 in sorted(merged, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1])):
        wide, high = (x1 - x0) / pt, (y1 - y0) / pt
        if wide < MIN_PATCH_PT[0] or high < MIN_PATCH_PT[1] or wide > MAX_PATCH_PT[0] or high > MAX_PATCH_PT[1] or len(patches) >= MAX_PATCHES:
            continue
        x0, y0, x1, y1 = max(0, x0 - grow), max(0, y0 - grow), min(gray.shape[1], x1 + grow), min(gray.shape[0], y1 + grow)
        part = np.s_[y0:y1, x0:x1]
        s, c, g = share[part], coloured[part], gray[part]
        if pale[part].mean() < SOLID and (wide < STAMP_PT[0] or high < STAMP_PT[1]):
            continue  # neither shading nor as large as a stamp
        # A stamp's ink lies on the print and leaves it darker; a coloured pen can be as dark as the print.
        by_colour = bool(c.any()) and c.sum() > 0.6 * other[part].sum() and float(np.median(s[c])) < PRINT + 0.05
        core = (s < PRINT) & (~c if by_colour else True)
        touch = int((_grown(core, max(1, round(dpi / 150))) & c).sum())
        if touch < TOUCH_PT * pt * pt and core.mean() < CROSSED:
            continue
        apart = float(clear_of_print[part].sum())
        if apart < AWAY * other[part].sum() or apart < MORE * usual * (other[part] | core).sum():
            continue  # thin, light print: its pale pixels and its dark ones are the same strokes, here as elsewhere
        kept = _grown(core, 1)
        cleared = np.clip(s / OUT, 0, 1) * (paper - dark) + dark
        cleared = np.where(c if by_colour else c & (s > PRINT), paper, cleared)
        cleared = np.where(kept, np.minimum(cleared, g) if not by_colour else np.where(c, cleared, g), cleared)
        if not grey:
            cleared = np.where(_grown(c, 1), cleared, g)  # nothing but the colour and its rim
        if out is None:
            out = gray.copy()
        out[part] = np.maximum(cleared, g)
        patches.append(Patch((x0, y0, x1, y1), "colour" if by_colour else "pale"))
    if out is None:
        return image, []
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)), patches


def stamp_lines(engine, image, cleaned, patches: list[Patch], dpi: float, stop=lambda: False) -> list[OcrLine]:
    """What the stamps themselves say, where it reads surely: the places' ink without the print that was kept."""
    import numpy as np
    from PIL import Image

    gray, kept = np.asarray(image.convert("L")).astype(np.float32), np.asarray(cleaned.convert("L")).astype(np.float32)
    found = []
    for patch in patches:
        if stop():
            break
        x0, y0, x1, y1 = patch.bbox
        part = np.s_[y0:y1, x0:x1]
        paper = float(np.percentile(gray[part], 90))
        own = np.where(kept[part] < paper - 60, paper, gray[part])
        if (own < paper - 25).mean() < 0.01:
            continue
        try:
            reading = engine.recognize(Image.fromarray(np.clip(own, 0, 255).astype(np.uint8)), dpi=round(dpi), psm=BLOCK_PSM)
        except OcrUnavailable:
            continue
        for line in reading.lines:
            letters = sum(ch.isalnum() for ch in line.text)
            if (letters >= 4 and letters >= 0.75 * len(line.text.replace(" ", "")) and line.confidences
                    and sum(line.confidences) / len(line.confidences) >= STAMP_SURE):
                move = lambda b: [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0]
                found.append(replace(line, bbox=move(line.bbox), words=[replace(w, bbox=move(w.bbox)) for w in line.words]))
    return found


def check_stamp_phone(lines, image, engine, reader, scale, stop):
    """Recheck one international phone number on the original, unmasked image."""
    import re

    from PIL import ImageOps

    for line in lines:
        if (len(line.words) < 2 or line.number_readings or line.numbers_replaced
                or line.text != " ".join(w.text for w in line.words)):
            continue
        label, word = line.words[-2:]
        match = re.fullmatch(r"(\+?[0-9]{1,3}-[0-9]{1,3}-)([0-9]{6,8})", word.text)
        if (not match or not re.fullmatch(r"(?:tel|fax|phone)\.?:?", label.text, re.I)
                or any(w.inserted or w.unconfirmed for w in (label, word))
                or label.confidence < 80 or not 0 <= word.confidence < 95):
            continue
        x, y, right, bottom = map(round, word.bbox)
        h = bottom - y
        pad = round(h / 4)
        if (not 16 <= h <= 96 or not 4 * h <= right - x <= 16 * h
                or not 0 < x - label.bbox[2] <= h or abs(bottom - label.bbox[3]) > h / 4
                or x < pad or y < pad or right + pad > image.width or bottom + pad > image.height):
            continue
        if stop():
            return
        tile = ImageOps.autocontrast(image.crop((x - pad, y - pad, right + pad, bottom + pad)).convert("L"))
        vote, = reader.read_many([tile])
        if (not vote or (vote.confidence or 0) < .98 or not vote.text.startswith(match[1])
                or not re.fullmatch(r"[0-9]+", vote.text[len(match[1]):])
                or len(vote.text) != len(word.text) or sum(a != b for a, b in zip(word.text, vote.text)) != 1
                or stop()):
            return
        # Require the least certain digit of the subscriber number to
        # pass independently of the mean confidence of the phone crop.
        subscriber = vote.text[len(match[1]):]
        if not vote.figures or vote.figures[-1][0] != subscriber or vote.figures[-1][1] < .98:
            return
        try:
            other = engine.recognize(tile, dpi=round(scale * 72), psm=7)
        except OcrUnavailable:
            return
        if len(other.lines) != 1 or len(other.lines[0].words) != 1:
            return
        check = other.lines[0].words[0]
        if check.text != vote.text or check.confidence < 85 or check.inserted or check.unconfirmed:
            return
        line.number_readings.append({
            "first": word.text, "second": vote.text, "first_confidence": word.confidence,
            "second_confidence": round(100 * vote.figures[-1][1], 1), "second_model": "crnn",
            "bbox": [round(v / scale, 2) for v in word.bbox], "used": True,
        })
        line.numbers_replaced += 1
        line.words[-1] = replace(word, text=vote.text, confidence=check.confidence)
        line.text = " ".join(w.text for w in line.words)
        return


def _same_row(a, b):
    return all(
        min(a[axis + 2], b[axis + 2]) - max(a[axis], b[axis])
        >= share * max(a[axis + 2] - a[axis], b[axis + 2] - b[axis]) > 0
        for axis, share in enumerate((0.90, 0.85))
    )


def coalesce(ordinary, stamps, first_lines, scale):
    """Use a strong alternative in place when it rereads a complete weak paragraph."""
    raw = defaultdict(list)
    for line in first_lines:
        if line.confidences:
            raw[line.text].append(([v / scale for v in line.bbox], mean(line.confidences)))

    def weak(line, stronger):
        scores = [confidence for box, confidence in raw.get(line.text, ()) if _same_row(line.bbox, box)]
        return len(scores) == 1 and scores[0] <= STAMP_SURE - 10 and stronger - scores[0] >= ALTERNATIVE_GAIN

    def anchors(block):
        return {word for word in block.text.split() if len(word) >= 3 and word.isalpha()}

    def digits(text):
        return [ch for ch in text if ch.isdecimal()]

    matches = {}
    for i, new in enumerate(stamps):
        stronger = (new.ocr or {}).get("mean_confidence")
        if not new.lines or len(new.lines) < 2 or stronger is None or stronger < STAMP_SURE:
            continue
        choices = [
            j for j, old in enumerate(ordinary)
            if old.kind == "text" and old.source == "ocr" and "covered_by_stamp" in old.flags
            and old.lines and len(old.lines) == len(new.lines)
            and len(anchors(old) & anchors(new)) >= 2
            and all(_same_row(a.bbox, b.bbox) and weak(a, stronger) and digits(a.text) == digits(b.text)
                    for a, b in zip(old.lines, new.lines))
        ]
        if len(choices) == 1:
            matches[i] = choices[0]

    use = Counter(matches.values())
    replacements = {j: i for i, j in matches.items() if use[j] == 1}
    if not replacements:
        return ordinary + stamps, 0
    expanded = list(ordinary)
    removed = 0
    for j, i in replacements.items():
        removed += sum(not ch.isspace() for ch in ordinary[j].text)
        expanded[j] = stamps[i]
        expanded[j].flags.append("ocr_stamp_text_reconciled")
    expanded.extend(stamp for i, stamp in enumerate(stamps) if i not in replacements.values())
    return expanded, removed


def covered(lines, patches: list[Patch]) -> list[list[float]]:
    """The boxes of the words under a patch that were not read surely."""
    out = []
    for line in lines:
        for word in line.words:
            a0, b0, a1, b1 = word.bbox
            if word.confidence < COVERED_BELOW and any(
                    min(a1, p.bbox[2]) - max(a0, p.bbox[0]) > 0.3 * (a1 - a0) and min(b1, p.bbox[3]) - max(b0, p.bbox[1]) > 0.3 * (b1 - b0)
                    for p in patches):
                out.append(list(word.bbox))
    return out


def _border_ink(original, cleaned, patch, boxes):
    """The stamp has a frame. Its left rule only breaks up after ink removal."""
    import numpy as np

    left, top, right, bottom = patch.bbox
    width, height = right - left, bottom - top
    if not (0 <= left < right <= original.width and 0 <= top < bottom <= original.height
            and 0 < width <= 768 and height <= 768 and .5 * height <= width <= 2 * height):
        return False
    x, y, end, base = boxes[-1]
    h = base - y
    start, stop = boxes[0][1] - h // 2 - top, base + h // 2 - top
    if not (0 < start < stop < height and stop - start >= .4 * height
            and left <= x < end <= left + .2 * width and 2 <= end - x <= h / 2):
        return False
    # Follow the stroke beyond both ends of the stack. An isolated numeral
    # beside a frame must not qualify just because a border is nearby.
    ink = np.asarray(original.crop(patch.bbox).convert("L")) < 128
    through = ink[start:stop].all(axis=0)
    stroke = through[x - left:end - left]
    if stroke.sum() < max(2, .5 * len(stroke)) or through[-(width // 5):].sum() < 2:
        return False
    if (ink[:start].mean(axis=1) >= .8).sum() < 2:
        return False
    kept = np.asarray(cleaned.crop((x, start + top, end, stop + top)).convert("L")) < 128
    # A surviving fragment must overlap the rule within the digit box.
    fragment = kept[y - top - start:base - top - start, stroke]
    return bool(fragment.mean() >= .25 and (kept[:, stroke].mean(axis=0) < .9).all())


def _fragment_stack(lines, scale):
    """A close stack of aligned, single-character boxes with only a final 1 left."""
    if (len(lines) < 4 or lines[-1].text != "1" or any(line.text for line in lines[:-1])
            or any(line._inserted or line._scan_verified or line.number_boxes or line.words
                   or len(line._words) != 1 for line in lines)):
        return None
    token, confidence = lines[-1]._words[0]
    if token != "1" or not 0 <= confidence < STAMP_SURE:
        return None
    for line in lines[:-1]:
        token, confidence = line._words[0]
        if len(token) != 1 or token.isdecimal() or not 0 <= confidence < COVERED_BELOW:
            return None
    boxes = [tuple(round(v * scale) for v in line.bbox) for line in lines]
    x, y, _, base = boxes[-1]
    h = base - y
    if not 8 <= h <= 96:
        return None
    for left, top, right, bottom in boxes:
        if abs(left - x) > .1 * h or not .7 * h <= bottom - top <= 1.3 * h or not 0 < right - left <= 1.5 * h:
            return None
    if any(not 0 <= b[1] - a[3] <= h / 2 for a, b in zip(boxes, boxes[1:])):
        return None
    return boxes


def review_border(blocks, patches, original, cleaned, scale):
    """Reject a lone 1 from a stack of weak fragments along a stamp edge."""
    from heocr import repairs

    removed = 0
    for block in blocks:
        lines = block.lines
        if (block.kind != "text" or (block.ocr or {}).get("engine") != "crnn"
                or "covered_by_stamp" not in block.flags or "crnn_empty_line" not in block.flags
                or block.checks or block.repairs or not lines or block.text != "\n".join(line.text for line in lines)):
            continue
        boxes = _fragment_stack(lines, scale)
        if not boxes or not any(_border_ink(original, cleaned, patch, boxes)
                                for patch in patches if patch.kind == "pale"):
            continue
        digit = lines[-1]
        digit.text = ""
        digit._scan_digits = ()
        digit._words = ()
        block.text = "\n".join(line.text for line in lines)
        block.repairs.extend(repairs.record(repairs.OCR_STAMP_BORDER, Counter({("1", ""): 1})))
        removed += 1
    return removed
