"""Opt-in flags for numbers the OCR text may have missed (``ocr_flag_numbers``). Flags only: no text changes.

A number that OCR drops leaves nothing in the text to check, so the page image is asked again, in two places:

- **A scanned table cell** with ink: the number model (``eng``) reads the cell's crop. When it reads more numbers
  than the cell's text holds, one of them not in the text, the cell is flagged ``number_possibly_missed`` and keeps
  both readings. A digit read differently is a disagreement, which other checks flag, not a missing number. A
  number read where the cell's own reading has a confident Hebrew word is ignored: ``eng`` reads letters as digits.
- **Ink outside every word read** on the page: the number model reads each such region, with the words already
  read painted out. When it reads a number there, an ``unread`` entry ``number_possibly_missed`` gives the
  word's box and both readings (the page's reading of it is empty).

A flag says that two readings differ, not that a number is missing: the second reading can be wrong. No flag
says nothing is missing. The thresholds are provisional, set on made-up pages, and not measured on a held-out
set yet.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from math import isfinite
from statistics import median

from heocr.ocr.regions import INK_LEVEL
from heocr.ocr.tesseract import OcrLine, OcrResult

FLAG = "number_possibly_missed"
SKIPPED = "number_check_not_run"
MIN_CONFIDENCE = 60.0  # a number the second reading gives with less confidence raises no flag
MAX_REGIONS = 24  # regions read per page, those with the most ink first
LINE_HEIGHT_PT = 11.0  # a line's height when the page gave no word to measure one by

# One word that is a number, with the signs and punctuation printed against it.
_NUMBER_WORD = re.compile(r"[(\[₪$€+\-−–]*\d(?:[\d.,/:\-]*\d)?[%₪$€)\].,:]*")
_HEBREW_WORD = re.compile(r"[\u05d0-\u05ea]{2,}")
_DIGIT_RUN = re.compile(r"\d(?:[\d.,/:\-]*\d)?")


_TOKENS = re.compile(r"\S+")
_LOCATED_NUMBER = re.compile(r"[+\-−–%‰]*\d+(?:[.,/:\-–]\d+)*[%‰\-−–]*")


def number_locations(text, words, box_in_page):
    """Locate whole-word numbers in emitted text, combining boxes for a joined token.

    A number embedded in a word, or a rewritten run without a verifiable word
    join, has no box. Currency characters count as part of a whole numeric token.
    The caller supplies the same box projection used for the rest of the record.
    """
    evidence = []
    index = 0
    for token in _TOKENS.finditer(text):
        spelling = token.group()
        joined = ""
        boxes = []
        while len(joined) < len(spelling) and index < len(words):
            word = words[index]
            joined += word.text
            boxes.append(word.bbox)
            index += 1
        if joined != spelling:
            # A different logical order or a rewritten word invalidates the alignment.
            return []
        numeric = spelling.lstrip("([")
        start = token.start() + len(spelling) - len(numeric)
        numeric = numeric.rstrip(")].,:")
        # Currency signs obey the same boundary rules as percent marks.
        normalized = "".join("%" if unicodedata.category(ch) == "Sc" else ch for ch in numeric)
        if not _LOCATED_NUMBER.fullmatch(normalized):
            continue
        if not all(len(box) == 4 and all(map(isfinite, box)) and box[0] < box[2] and box[1] < box[3] for box in boxes):
            continue
        union = [min(b[0] for b in boxes), min(b[1] for b in boxes),
                 max(b[2] for b in boxes), max(b[3] for b in boxes)]
        mapped = box_in_page(union)
        if mapped is not None and mapped[0] < mapped[2] and mapped[1] < mapped[3]:
            evidence.append({"text": numeric, "start": start, "end": start + len(numeric), "bbox": mapped})
    return evidence if index == len(words) else []


def priority(text: str) -> int:
    """Order optional checks by evidence of a critical number in the first read."""
    from heocr.ocr.plusminus import number_value

    for word in text.split():
        if (value := number_value(word.strip("()[],:;"))) and (value["sign"] or value["unit"]):
            return 0
    return 1 if re.search(r"\d", text) or not text.strip() else 2


def _digits(text: str) -> str:
    return "".join(ch for ch in text if ch.isdigit())


def missing_numbers(text: str, result) -> list:
    """The number words of a second reading (``OcrResult``), read with enough confidence, whose digits ``text``
    does not have. A number split or punctuated differently in ``text`` still counts as there; a repeated one
    must be there as many times."""
    have = Counter(_digits(run) for run in _DIGIT_RUN.findall(text))
    joined = _digits(text)
    found = []
    for line in result.lines:
        for word in line.words:
            shown = word.text.strip("|")
            if word.confidence < MIN_CONFIDENCE or not _NUMBER_WORD.fullmatch(shown):
                continue
            digits = _digits(shown)
            if have[digits]:
                have[digits] -= 1
            elif len(digits) < 3 or digits not in joined or any(digits == _digits(run) for run in _DIGIT_RUN.findall(text)):
                found.append(word)
    return found


def missing_in_cell(text: str, result, cell_result) -> list:
    """``missing_numbers`` for a table cell: none unless the second reading has more numbers than ``text``, and
    none read over a word that the cell's own reading (``cell_result``, same crop) holds as confident Hebrew."""
    hebrew = [word.bbox for line in cell_result.lines for word in line.words
              if word.confidence >= MIN_CONFIDENCE and _HEBREW_WORD.search(word.text) and not _digits(word.text)]
    kept = [OcrLine(line.text, line.bbox, words=[word for word in line.words if not any(_mostly_inside(word.bbox, box) for box in hebrew)])
            for line in result.lines]
    numbers = [word for line in kept for word in line.words
               if word.confidence >= MIN_CONFIDENCE and _NUMBER_WORD.fullmatch(word.text.strip("|"))]
    if len(numbers) <= len(_DIGIT_RUN.findall(text)):
        return []
    return missing_numbers(text, OcrResult(kept))


def _mostly_inside(box, other) -> bool:
    """Whether more than half of ``box`` lies in ``other``."""
    width = max(0.0, min(box[2], other[2]) - max(box[0], other[0]))
    height = max(0.0, min(box[3], other[3]) - max(box[1], other[1]))
    return width * height > 0.5 * max((box[2] - box[0]) * (box[3] - box[1]), 1e-9)


def reading(model: str, words) -> dict:
    """A second reading as the record keeps one: the number words that raised the flag."""
    return {"model": model, "text": " ".join(word.text.strip("|") for word in words),
            "confidence": round(sum(word.confidence for word in words) / len(words), 2)}


def line_height(words_px: list, scale: float) -> float:
    heights = [box[3] - box[1] for box in words_px if box[3] > box[1]]
    return median(heights) if heights else LINE_HEIGHT_PT * scale


def paint_out(gray, boxes_px: list, pad: int):
    """A copy of a grey page with the boxes painted white."""
    from PIL import ImageDraw

    rest = gray.copy()
    draw = ImageDraw.Draw(rest)
    for x0, y0, x1, y1 in boxes_px:
        draw.rectangle([x0 - pad, y0 - pad, x1 + pad, y1 + pad], fill=255)
    return rest


def regions(rest, height: float, *, priority=None) -> tuple[list[tuple[int, int, int, int]], bool]:
    """Boxes of ink shaped like a word or a few words in an image with everything read painted out, those with
    the most ink first, and whether more than ``MAX_REGIONS`` were found. Ink closer than about a word space on
    one line is one region. Rules (thinner or taller than text), specks and large pictures are left out."""
    from PIL import Image

    ink = rest.point(lambda v: 255 if v < INK_LEVEL else 0)
    if not ink.getbbox():
        return [], False
    step = max(2, round(height / 8))
    cols, rows = max(1, ink.width // step), max(1, ink.height // step)
    small = ink.resize((cols, rows), Image.BOX).point(lambda v: 255 if v >= 16 else 0).tobytes()
    reach = max(1, round(0.7 * height / step))  # a gap this wide, in cells, is bridged along a row
    runs: list[tuple[int, int, int]] = []  # (row, first, last)
    parent: list[int] = []

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    above: list[int] = []
    for r in range(rows):
        line, here, c = small[r * cols:(r + 1) * cols], [], 0
        while c < cols:
            if not line[c]:
                c += 1
                continue
            first = last = c
            while c < cols and c - last <= reach:
                if line[c]:
                    last = c
                c += 1
            here.append(len(runs))
            runs.append((r, first, last))
            parent.append(len(parent))
            c = last + 1
        for i in here:
            for j in above:
                if runs[j][1] <= runs[i][2] + 1 and runs[i][1] <= runs[j][2] + 1:
                    parent[root(j)] = root(i)
        above = here
    groups: dict[int, list[int]] = {}
    for i, (r, first, last) in enumerate(runs):
        box = groups.setdefault(root(i), [first, r, last, r])
        box[:] = [min(box[0], first), min(box[1], r), max(box[2], last), max(box[3], r)]
    kept = []
    sx, sy = ink.width / cols, ink.height / rows
    for first, top, last, bottom in groups.values():
        window = ink.crop((int(first * sx), int(top * sy), min(ink.width, round((last + 1) * sx)),
                           min(ink.height, round((bottom + 1) * sy))))
        tight = window.getbbox()
        if tight is None:
            continue
        x0, y0 = int(first * sx) + tight[0], int(top * sy) + tight[1]
        x1, y1 = int(first * sx) + tight[2], int(top * sy) + tight[3]
        dark = window.histogram()[255]
        if not (0.35 * height <= y1 - y0 <= 2.2 * height and 0.15 * height <= x1 - x0 <= 25 * height):
            continue
        if dark < max(12, 0.03 * height * height):
            continue
        kept.append((dark, (x0, y0, x1, y1)))
    def order(item):
        ink, box = item
        tier = priority(box) if priority is not None else 0
        return tier, -ink, box[1], box[0]

    kept.sort(key=order)
    return [box for _, box in kept[:MAX_REGIONS]], len(kept) > MAX_REGIONS


def region_crop(rest, box, height: float):
    """The padded region image and the page-pixel origin of its top-left corner."""
    from PIL import ImageOps

    pad = max(2, round(0.2 * height))
    x0, y0, x1, y1 = box
    left, top = max(0, x0 - pad), max(0, y0 - pad)
    crop = rest.crop((left, top, min(rest.width, x1 + pad), min(rest.height, y1 + pad)))
    border = max(4, round(0.4 * height))
    return ImageOps.expand(crop, border=border, fill=255), (left - border, top - border)


def project_word_box(box, origin, size, scale):
    """Place a word box from a padded crop inside the source bounds in page points."""
    if len(box) != 4 or not all(map(isfinite, box)):
        return None
    ox, oy = origin
    width, height = size
    x0, y0, x1, y1 = box
    x0, x1 = max(0, x0 + ox), min(width, x1 + ox)
    y0, y1 = max(0, y0 + oy), min(height, y1 + oy)
    if x0 >= x1 or y0 >= y1:
        return None
    return [v / scale for v in (x0, y0, x1, y1)]
