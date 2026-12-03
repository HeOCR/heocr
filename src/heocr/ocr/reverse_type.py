"""Recover bright Hebrew print from dark, nearly even editorial regions."""

from __future__ import annotations

from dataclasses import replace
import re
from statistics import median

from heocr.ocr.tesseract import OcrUnavailable

_HEBREW = re.compile(r"[א-ת]+")


def _on_page(line, dx, dy):
    def shifted(box):
        return [box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy]

    return replace(line, bbox=shifted(line.bbox),
                   words=[replace(word, bbox=shifted(word.bbox)) for word in line.words])


def _match(line, existing):
    """A reading occupying the same physical line, including a truncated one."""
    a, b = line.bbox, existing.bbox
    return (min(a[3], b[3]) - max(a[1], b[1]) >= .55 * min(a[3] - a[1], b[3] - b[1])
            and min(a[2], b[2]) - max(a[0], b[0]) >= .55 * min(a[2] - a[0], b[2] - b[0]))


def recover(image, box, existing, engine, dpi, *, surrounding=()) -> int:
    """Add missing white lines or extend a truncated reading that it corroborates."""
    from PIL import Image, ImageDraw

    if not hasattr(engine, "recognize"):
        return 0
    gray = image if image.mode == "L" else image.convert("L")
    rim = max(1, round(dpi / 75))
    x0, y0, x1, y1 = (round(box[0]) + rim, round(box[1]) + rim, round(box[2]) - rim, round(box[3]) - rim)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return 0
    crop = gray.crop((x0, y0, x1, y1))
    tone = sorted(crop.resize((24, 24), Image.Resampling.BOX).tobytes())
    dark = median(tone)
    if dark > 175 or tone[430] - tone[80] > 25:
        return 0
    light = crop.point(lambda value: 255 if value >= dark + 50 else 0)
    bright = light.histogram()[255]
    if not .008 <= bright / (light.width * light.height) <= .24:
        return 0
    # The visible bright ink must extend beyond previously read lines. This
    # avoids rereading boxes the regular recognizer already read in full.
    outside = light.copy()
    mask = ImageDraw.Draw(outside)
    for line in [*existing, *surrounding]:
        boxes = [word.bbox for word in line.words] or [line.bbox]
        for a, b, c, d in boxes:
            mask.rectangle((round(a) - x0 - 2, round(b) - y0 - 2, round(c) - x0 + 2, round(d) - y0 + 2), fill=0)
    if outside.histogram()[255] < max(10, bright * .035):
        return 0
    border = max(8, round(dpi / 12))
    patch = Image.new("L", (crop.width + 2 * border, crop.height + 2 * border), 255)
    patch.paste(crop.point(lambda value: 255 - min(255, max(0, round((value - dark) * 3)))), (border, border))
    try:
        reread = engine.recognize(patch, dpi=dpi, psm=6)
    except OcrUnavailable:
        return 0

    added = 0
    for candidate in reread.lines:
        text = _HEBREW.findall(candidate.text)
        if len(text) < 2 or sum(map(len, text)) < 8 or not candidate.confidences or median(candidate.confidences) < 80:
            continue
        line = _on_page(candidate, x0 - border, y0 - border)
        if not (x0 <= line.bbox[0] < line.bbox[2] <= x1 and y0 <= line.bbox[1] < line.bbox[3] <= y1):
            continue
        # A line can cross the panel boundary in the original OCR. Its text
        # still exists in the surrounding flow, even without a panel assignment.
        if any(_match(line, other) for other in surrounding):
            continue
        matches = [i for i, other in enumerate(existing) if _match(line, other)]
        if not matches:
            existing.append(line)
        elif len(matches) == 1:
            i = matches[0]
            previous = _HEBREW.findall(existing[i].text)
            if not previous or len(text) <= len(previous) or previous != text[-len(previous):]:
                continue
            existing[i] = line
        else:
            continue
        added += 1
    if added:
        existing.sort(key=lambda line: (line.bbox[1], -line.bbox[2]))
    return added
