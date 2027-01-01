"""Consolidate review notices after reading, including any page retries."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import io
import re

from heocr.contract import Cell, Document, Unread

# Independent switches for paired reads. No change to the recognition path.
TABLE_LABELS = True
GROUP_PICTURES = True
BLANK_PICTURES = True

_NOT_NUMBER = "table_cell_not_a_number"
_LETTERS = "אבגדהוזחטיכלמנסעפצקרשת"


def _labels(rows: list[list[Cell]]):
    # Repeated subheadings below merged headings, before the first data row.
    for i in range(1, min(len(rows), 3)):
        row = rows[i]
        above = [re.sub(r"\(\d+\)$", "", c.text.strip()) for c in rows[i - 1] if c.text.strip()]
        if not above or any(re.search(r"\d", t) or not re.search("[א-ת]{2}", t) for t in above):
            break
        if not (any("merged_above" in (c.flags or []) for c in row) or any(c.colspan > 1 for c in rows[i - 1])):
            continue
        cells = [c for c in row if c.text.strip()]
        labels = [re.split(r"[\s:|]+", c.text.strip()) for c in cells]
        half = len(labels) // 2
        if not half or labels[:half] != labels[half:] or (half == 1 and len(labels[0]) < 2):
            continue
        if all(re.fullmatch("[א-ת]{2,}", w) for words in labels for w in words):
            yield from cells

    # A list in the index column. Require both a numbered series and a
    # consecutive alphabetic series beside merged descriptions.
    if len(rows) < 5 or not rows[0] or not rows[1]:
        return
    a, b = (row[0].text.strip() for row in rows[:2])
    if not all(re.fullmatch("[0-9]{1,6}", t) for t in (a, b)) or int(b) != int(a) + 1:
        return
    for start, row in enumerate(rows):
        if not row or row[0].text.strip() != "א":
            continue
        run = []
        for letter, part in zip(_LETTERS, rows[start:start + len(_LETTERS)]):
            if len(part) < 2 or part[1].colspan < 2 or not re.search("[א-ת]{2}", part[1].text):
                break
            label = part[0]
            if label.colspan != 1 or label.rowspan != 1 or label.text.strip() != letter:
                break
            run.append(label)
        if len(run) >= 3:
            yield from run


def _label_boxes(doc: Document):
    counts = Counter()
    labels = set()
    for block in doc.blocks:
        if not block.cells:
            continue
        for row in block.cells:
            for cell in row:
                if cell.bbox:
                    counts[block.page, tuple(cell.bbox)] += 1
        for cell in _labels(block.cells):
            if cell.bbox and _NOT_NUMBER in (cell.flags or []):
                labels.add((block.page, tuple(cell.bbox)))
    return {key for key in labels if counts[key] == 1}


def _empty(data: bytes, reason: str) -> bool:
    if reason == "image_format_not_supported":
        # Only a literal empty SVG viewport. No parsing, references or styles.
        return len(data) < 256 and bool(re.fullmatch(
            rb"""<svg xmlns=(['"])http://www\.w3\.org/2000/svg\1 viewBox=(['"])0 0 [0-9]+ [0-9]+\2></svg>""", data))
    if reason not in ("image_blank", "image_too_small"):
        return False
    from PIL import Image

    try:
        # Greyscale or flattening can hide a pale or transparent drawing.
        # Check the original channels, bounded to a single small still.
        with Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "BMP", "GIF")) as im:
            if im.format == "GIF":
                return im.size == (1, 1) and not im.is_animated
            return (im.width * im.height <= 4_000_000 and getattr(im, "n_frames", 1) == 1
                    and im.getcolors(1) is not None)
    except (OSError, SyntaxError, ValueError):
        return False


def picture(doc: Document, item: Unread, data: bytes, slide: int | None,
            crop: tuple[float, ...] | None = (0, 0, 0, 0)) -> None:
    if BLANK_PICTURES and _empty(data, item.reason):
        item._empty_picture = True
    # Unknown insets cannot establish that two occurrences show the same pixels.
    elif GROUP_PICTURES and crop is not None:
        where = f"picture {doc._picture_count}"
        if slide is not None:
            where = f"slide {slide} ({where})"
        item._picture = hashlib.sha256(data).digest(), crop, where
    doc.unread.append(item)


def finish(doc: Document) -> None:
    """Keep original block and cell evidence, including Markdown comments."""
    labels = _label_boxes(doc) if TABLE_LABELS and any(u.reason == _NOT_NUMBER for u in doc.unread) else set()
    places = defaultdict(list)
    kept = []
    for item in doc.unread:
        if item._empty_picture:
            continue
        if item.reason == _NOT_NUMBER and item.bbox and (item.page, tuple(item.bbox)) in labels:
            continue
        if item._picture:
            digest, crop, where = item._picture
            group = places[digest, crop, item.reason, item.detail]
            group.append(where)
            if len(group) > 1:
                continue
        kept.append(item)
    if len(kept) == len(doc.unread):
        return
    for i, item in enumerate(kept):
        if item._picture:
            digest, crop, _ = item._picture
            group = places[digest, crop, item.reason, item.detail]
            if len(group) > 1:
                prefix = f"{item.detail.rstrip('.')}. " if item.detail else ""
                kept[i] = replace(item, detail=prefix + "See " + ", ".join(group))
    doc._markdown_unread = tuple(doc.unread)
    doc.unread = kept
