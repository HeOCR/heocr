"""Recover a single missing row between two agreed lines of pointed verse."""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import replace
from difflib import SequenceMatcher
from itertools import pairwise
from statistics import median

from heocr.contract import Block, Line, Page


def _middle(line: Line) -> float:
    return (line.bbox[1] + line.bbox[3]) / 2


def _letters(line: Line) -> str:
    return "".join(c for c in line.text if "א" <= c <= "ת")


def _agrees(line: Line, other: Line, height: float) -> bool:
    if len(line.text) > 256 or abs(_middle(line) - _middle(other)) > .35 * height:
        return False
    if max(abs(line.bbox[i] - other.bbox[i]) for i in (0, 2)) > height:
        return False
    return SequenceMatcher(None, _letters(line), _letters(other)).ratio() >= .75


def _verse(lines: list[Line], width: float) -> bool:
    # A stanza can have a ragged margin. Require a common column and a
    # regular step, allowing the detector's boxes to include vowel marks.
    for line in lines:
        x, y, right, bottom = line.bbox
        if not 0 < bottom - y < (right - x) / 3 or right - x > .8 * width:
            return False
        if len(line.text) > 256 or len(_letters(line)) < 8 or any(c.isalnum() and not "א" <= c <= "ת" for c in line.text):
            return False
        if sum("\u05b0" <= c <= "\u05bc" for c in line.text) < 4:
            return False
    left = max(row.bbox[0] for row in lines)
    right = min(row.bbox[2] for row in lines)
    if right - left < .5 * median(row.bbox[2] - row.bbox[0] for row in lines):
        return False
    steps = [_middle(b) - _middle(a) for a, b in pairwise(lines)]
    height = lines[1].bbox[3] - lines[1].bbox[1]
    return .7 * height <= min(steps) and max(steps) <= min(1.5 * height, 1.3 * min(steps))


def recover(blocks: list[Block], pieces: list[Block], page: Page) -> None:
    """Keep the page reading, filling only empty slots with an existing piece.

    The alternate pass may group a whole stanza into one paragraph where
    the page pass saw several. Match physical lines across block boundaries.
    """
    if page.route != "ocr" or "ocr_short_for_ink" not in page.flags or any(
        b.kind != "text" or not b.lines or b.source != "ocr" for b in blocks
    ):
        return
    rows = [line for b in blocks for line in b.lines]
    centres = [_middle(line) for line in rows]
    if any(a >= b for a, b in pairwise(centres)):  # multiple columns or competing rows
        return

    # Proposals are keyed by the preceding line, across paragraph boundaries.
    slots: dict[int, Line | None] = {}
    for piece in pieces:
        if piece.kind != "text" or not piece.lines or piece.repairs or piece.checks:
            continue
        for i in range(1, len(piece.lines) - 1):
            before, line, after = triple = piece.lines[i - 1:i + 2]
            pos = bisect_left(centres, _middle(line))
            if not 0 < pos < len(rows):
                continue
            top, bottom = rows[pos - 1], rows[pos]
            # The ordinary line boxes must actually leave room for a row.
            height = line.bbox[3] - line.bbox[1]
            if bottom.bbox[1] - top.bbox[3] < .65 * height or not _verse(triple, page.width):
                continue
            if not (_agrees(top, before, height) and _agrees(bottom, after, height)):
                continue
            if _letters(line) in (_letters(top), _letters(bottom)):
                continue
            slots[id(top)] = line if id(top) not in slots else None

    if not slots:
        return

    added = 0
    for block in blocks:
        if not block.ocr or block.repairs or block.checks or "line_router" in block.ocr:
            continue
        if block.text != "\n".join(row.text for row in block.lines):
            continue
        merged, extra = [], []
        for line in block.lines:
            merged.append(line)
            if (missing := slots.get(id(line))) is not None:
                merged.append(replace(missing, flags=[*missing.flags, "ocr_verse_recovered"]))
                extra.append(missing)
        if not extra:
            continue
        block.lines = merged
        block.text = "\n".join(row.text for row in merged)
        block.bbox = [op(row.bbox[i] for row in merged) for i, op in enumerate((min, min, max, max))]
        block.ocr.update(words=len(block.text.split()), mean_confidence=None)
        block.flags.append("ocr_verse_recovered")
        page.coverage["chars_ocr"] += sum(not c.isspace() for row in extra for c in row.text)
        added += len(extra)
    if added:
        page.flags.append("ocr_verse_recovered")
        page.signals["ocr_verse_recovered"] = added
