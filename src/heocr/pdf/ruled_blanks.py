"""Writing lines next to Hebrew prompts on scans. Use the layout cue in Word only."""
import re

from PIL import Image

from heocr.contract import time_up


def _empty_rule(image, box, scale):
    """Look left from the colon on the unmasked page, before undoing deskew.

    Require one thin, continuous rule near the baseline. Check the *whole*
    writing space, including both ends, for a mark or a joining table border.
    """
    left, top, _, bottom = (round(v * scale) for v in box)
    height = bottom - top
    minimum = max(round(36 * scale), 4 * height)
    if not (10 <= height <= 32 * scale and minimum <= left <= image.width
            and height <= top and bottom + height <= image.height):
        return False
    # A little room for the edge of the colon. The rule must end before it.
    right = left - max(1, round(.16 * height))
    strip = image.crop((0, top - height, right, bottom + height)).convert("L")
    ink = strip.point(lambda p: 255 if p < 225 else 0)
    baseline = ink.crop((0, round(1.6 * height), right, round(2.4 * height)))
    columns = baseline.resize((right, 1), Image.Resampling.BOX).tobytes()
    columns = columns.rstrip(b"\x00")
    start, end = columns.rfind(b"\x00") + 1, len(columns)
    if end - start < minimum or start < height or not 0 < right - end <= height:
        return False
    # Most of the span must be distinct from the paper. Include lighter
    # pixels when testing for pen strokes, joins and breaks in the line.
    core = strip.crop((start, 0, end, strip.height)).point(lambda p: 255 if p < 192 else 0)
    if core.resize((core.width, 1), Image.Resampling.BOX).tobytes().count(0) > core.width // 2:
        return False
    bounds = ink.crop((start - height, 0, right, strip.height)).getbbox()
    if (not bounds or bounds[0] < height or bounds[2] > end - start + height
            or bounds[3] - bounds[1] > .5 * height):
        return False
    # A sloping rule looks thick over its full length. Check short stretches
    # too, allowing for a blurred edge on either side.
    for x in range(start, end, height):
        part = ink.crop((x, 0, min(x + height, end), strip.height)).getbbox()
        if not part or part[3] - part[1] > .25 * height + 3:
            return False
    return True


def locate(doc, blocks, image, scale):
    """Mark only prompts whose physical lines can still be located in the editable copy."""
    candidates = []
    for block in blocks:
        if block.kind != "text" or block.role != "body" or block.source != "ocr" or block.note_refs:
            continue
        for line in block.lines or ():
            text = line.text.strip()
            if line.direction != "rtl" or not text.endswith(":") or not re.search("[א-ת]", text):
                continue
            if len(text.split()) > 8 or any(c in text[:-1] for c in "_:…☑☐☒□■❏❑") or ".." in text:
                continue
            if time_up(doc):
                return
            if _empty_rule(image, line.bbox, scale):
                candidates.append(line)
    # Do not turn a solitary decorative rule after a heading into an answer.
    if len(candidates) == 1 and not (
        re.search(r"\b(?:שם|תאריך|כתובת|חתימה|טלפון|דוא״ל|מיקוד)\b", candidates[0].text)
        or any("טופס" in block.text for block in blocks)
    ):
        return
    for line in candidates:
        if "ocr_ruled_blank" not in line.flags:
            line.flags.append("ocr_ruled_blank")
