"""Present consecutive printed scan labels as literal, editable Word list items."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import replace
from itertools import groupby

# Do not treat a bare digit, year, amount, date or decimal as an item number.
_PART = r"[1-9][0-9]?"
_LABEL = re.compile(
    rf"(?:(?:{_PART}\.){{2}}{_PART}\.?|{_PART}\.{_PART}\.|"
    rf"(?:{_PART}|[א-י])[.)]|\((?:{_PART}|[א-י])\))(?=\s|[א-ת]|$)"
)
_MONEY = re.compile(r"""(?:ש[״"]?ח|שקל(?:ים)?|דולר(?:ים)?|אירו|אלף|מיליון|מיליארד|אחוז(?:ים)?)(?![א-ת])""")


def _scope(block):
    if (block.kind == "text" and block.role == "body" and block.source == "ocr"
            and block.page is not None
            and not (block.label or block.note_refs or block.note_id or block.fields or block.bidi_runs)
            and "ocr_rows" not in block.flags and "label_suffix_nothing" not in block.flags):
        return block.page, block.half
    return None


def _start(text, following):
    m = _LABEL.match(text.lstrip())
    if not m:
        return None
    # A dotted date with a short year or a decimal at the end of a
    # sentence is ambiguous even if the last two digits increment.
    if re.search(r"\.[0-9]{2}\.?$", m[0]):
        return None
    rest = m.string[m.end():]
    separate = not rest.strip()
    item = (following if separate else rest).lstrip()
    if not re.match("[א-ת]{2}", item) or _MONEY.match(item):
        return None
    return m[0], item, separate


def _sequence(label):
    digits = label.strip("().")
    prefix, _, last = digits.rpartition(".")
    family = prefix, label.startswith("("), label[-1] if label[-1] in ".)" else ""
    return family, int(last) if last.isdigit() else ord(last)


def _verified(lines):
    """Require a second aligned sibling in the same column, in order."""
    previous = None
    run = []
    keys = set()
    starts = {}
    for i, line in enumerate(lines):
        after = lines[i + 1] if i + 1 < len(lines) else None
        start = _start(line.text, after.text if after else "")
        if not start:
            continue
        label, item, separate = start
        # Paragraph joining can append words. Require the complete original
        # line and refuse an ambiguous start, even if it occurs across a table.
        key = label, item.split(maxsplit=1)[0]
        starts[key] = None if key in starts else item
        if not line.bbox:
            continue
        x, y, right, bottom = line.bbox
        h = bottom - y
        if h <= 0:
            continue
        if separate:
            # A label on its own must stand beside its item, never above it.
            if not after or not after.bbox:
                continue
            _, top, edge, base = after.bbox
            if (base <= top or min(bottom, base) - max(y, top) < h / 2
                    or not 0 < x - edge <= 6 * max(h, base - top)):
                continue
            h = max(h, base - top)
        group, n = _sequence(label)
        linked = False
        if previous:
            old_index, detached, old_group, number, r, t, height = previous
            unit = max(height, h)
            if (group == old_group and n == number + 1 and abs(right - r) <= unit
                    and unit / 2 < y - t <= 12 * unit):
                linked = True
        if not linked:
            run = [key]
        else:
            run.append(key)
            # Two numbered headings separated by prose are weak evidence.
            if len(run) == 3 or (len(run) == 2 and (i == old_index + 1 or detached or separate)):
                keys.update(run)
            elif len(run) > 3:
                keys.add(key)
        previous = i, separate, group, n, right, y, h
    return {key: (item if key in keys else None) for key, item in starts.items()}


def _items(group, labels):
    # A label can be the last line in one joined paragraph, its text the
    # first line in the next. Keep all other paragraph boundaries intact.
    lines = [(i, text) for i, block in enumerate(group) for text in block.text.split("\n")]
    items = {}
    for j, (_, text) in enumerate(lines):
        start = _start(text, lines[j + 1][1] if j + 1 < len(lines) else "")
        if start:
            label, item, separate = start
            first = labels.get((label, item.split(maxsplit=1)[0]))
            if first and (first == item or item.startswith(first + " ")):
                items[j] = start
    i = 0
    while i < len(lines):
        index, text = lines[i]
        block = group[index]
        if i in items:
            label, item, separate = items[i]
            i += 2 if separate else 1
            # Keep intervening wraps with their item if two labels bound
            # them in the same paragraph. Never absorb trailing prose.
            j = i
            while (j < len(lines) and lines[j][0] == lines[i - 1][0] and j not in items
                   and re.match("[א-ת]{2}", lines[j][1].lstrip())):
                j += 1
            if j in items and lines[j][0] == lines[i - 1][0]:
                item = " ".join([item, *(line for _, line in lines[i:j])])
                i = j
            yield replace(block, kind="list_item", label=label, text=item, lines=None)
        else:
            j = i + 1
            while j < len(lines) and lines[j][0] == index and j not in items:
                j += 1
            raw = "\n".join(line for _, line in lines[i:j])
            yield block if raw == block.text else replace(block, text=raw, lines=None)
            i = j


def scan_items(original, paragraphs):
    """Consult original boxes but only split the text the writer would use."""
    verified = defaultdict(dict)
    for scope, blocks in groupby(original, _scope):
        if scope is not None:
            lines = [line for block in blocks for line in block.lines or ()]
            if lines:
                page = verified[scope]
                for key, first in _verified(lines).items():
                    page[key] = None if key in page else first
    for scope, blocks in groupby(paragraphs, _scope):
        if verified.get(scope):
            yield from _items(list(blocks), verified[scope])
        else:
            yield from blocks
