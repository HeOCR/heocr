"""Present consecutive printed scan labels as literal, editable Word list items."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from itertools import groupby

# Do not treat a bare digit, year, amount, date or decimal as an item number.
_PART = r"[1-9][0-9]?"
_LETTERS = "אבגדהוזחטיכלמנסעפצקרשת"
_BULLETS = "•▪◦●‣–‒⁃○■◆"
_LABEL = re.compile(
    rf"(?:[{_BULLETS}]|(?:{_PART}\.){{2}}{_PART}\.?|{_PART}\.{_PART}\.|"
    rf"(?:{_PART}|[{_LETTERS}])[.)]|\((?:{_PART}|[{_LETTERS}])\))(?=\s|[א-ת]|$)"
)
_MONEY = re.compile(r"""(?:ש[״"]?ח|שקל(?:ים)?|דולר(?:ים)?|אירו|אלף|מיליון|מיליארד|אחוז(?:ים)?)(?![א-ת])""")


def _scope(block):
    if (block.kind == "text" and block.role == "body" and block.source == "ocr"
            and block.page is not None
            and not (block.label or block.note_refs or block.note_id or block.fields or block.bidi_runs)
            and "ocr_rows" not in block.flags and "label_suffix_nothing" not in block.flags):
        return (block.half,)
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
    if not re.match(r"[א-ת][\u0591-\u05bd\u05bf-\u05c7]*[א-ת]", item) or _MONEY.match(item):
        return None
    return m[0], item, separate


def _sequence(label):
    if label in _BULLETS:
        return label, None
    digits = label.strip("().")
    prefix, _, last = digits.rpartition(".")
    family = prefix, last.isdigit(), label.startswith("("), label[-1] if label[-1] in ".)" else ""
    return family, int(last) if last.isdigit() else _LETTERS.index(last)


@dataclass
class _Row:
    block: int
    text: str
    page: int
    box: list[float] | None
    joined: bool = False


def _rows(original, group):
    """Match by position, including repeats. Never recover text from the boxes."""
    rows = []
    source = iter((b.page, line) for b in original for line in b.lines or ())
    for i, block in enumerate(group):
        for text in block.text.split("\n"):
            if not text.strip():
                rows.append(_Row(i, text, block.page, None))
                continue
            page, line = next(source, (None, None))
            if page != block.page:
                return
            # A joined paragraph can contain more than one original line.
            # Split only at known marker positions, with exact text on both sides.
            display = text.strip()
            start = offset = 0
            box = line.bbox
            while True:
                part = line.text.strip()
                if not part or not display.startswith(part, offset):
                    return
                offset += len(part)
                if offset == len(display):
                    break
                if display[offset] != " ":
                    return
                offset += 1
                page, line = next(source, (None, None))
                if page != block.page:
                    return
                if _LABEL.match(line.text.lstrip()):
                    rows.append(_Row(i, display[start:offset - 1], page, box, start > 0))
                    start, box = offset, line.bbox
            rows.append(_Row(i, display[start:] if start else text, page, box, start > 0))
    if next(source, None) is None:
        return rows


def _marker(rows, i):
    row = rows[i]
    after = rows[i + 1] if i + 1 < len(rows) else None
    start = _start(row.text, after.text if after else "")
    if not start or not row.box:
        return None
    label, item, separate = start
    x, y, right, bottom = row.box
    h = bottom - y
    if h <= 0 or right <= x:
        return None
    if separate:
        if not after or not after.box or row.page != after.page:
            return None
        _, top, edge, base = after.box
        if (base <= top or min(bottom, base) - max(y, top) < h / 2
                or not 0 < x - edge <= 6 * max(h, base - top)):
            return None
    return label, item, separate


def _wrapped(rows):
    """A wrap starts inside its marker and stays in the same paragraph."""
    first = rows[0]
    return bool(first.box) and all(r.block == first.block and r.box and first.box[2] - r.box[2] >= first.box[3] - first.box[1]
               for r in rows[1:])


def _complete(rows, markers):
    """Validate the entire run before styling any item, including sibling sublists."""
    stack = []
    levels = {}
    previous = None
    for i, start in markers:
        if not start:
            return {}
        row = rows[i]
        _, y, right, bottom = row.box
        h = bottom - y
        family, number = _sequence(start[0])
        if previous is not None:
            prior = rows[previous]
            if row.page == prior.page:
                if not h / 2 < y - prior.box[1] <= 12 * h:
                    return {}
            elif row.page != prior.page + 1 or len(markers) < 3:
                return {}
        # In Hebrew the right edge recedes for a child and returns for a sibling.
        while stack and right > stack[-1][0] + h:
            if stack.pop()[-1] < 2:
                return {}
        if stack and abs(right - stack[-1][0]) <= h:
            edge, old_family, last, count = stack[-1]
            if family != old_family or (number is not None and number != last + 1):
                return {}
            stack[-1] = edge, family, number, count + 1
        else:
            if levels and not stack:
                return {}
            stack.append((right, family, number, 1))
        levels[i] = (start, len(stack) - 1)
        previous = i
    if any(count < 2 for _, _, _, count in stack):
        return {}
    if len(markers) == 2:
        (i, a), (j, b) = markers
        if j != i + 1 and not (a[2] or b[2] or _wrapped(rows[i:j])):
            return {}  # two headings separated by ordinary prose
    return levels


def _verified(rows):
    markers = []
    found = {}
    for i, row in enumerate(rows):
        if not _LABEL.match(row.text.lstrip()):
            continue
        if markers:
            prev = markers[-1][0]
            old = rows[prev]
            # A large vertical gap or unrelated prose across a page turn
            # ends the run. Never infer a missing number in the middle.
            if (row.page != old.page and any(r.text.strip() for r in rows[prev + 1:i])
                    and not _wrapped(rows[prev:i])
                    or row.page == old.page and old.box and row.box
                    and row.box[1] - old.box[1] > 12 * (old.box[3] - old.box[1])):
                found.update(_complete(rows, markers))
                markers = []
        markers.append((i, _marker(rows, i)))
    found.update(_complete(rows, markers))
    return found


def _items(group, rows, items):
    i = 0
    while i < len(rows):
        row = rows[i]
        block = group[row.block]
        if i not in items:
            j = i + 1
            while j < len(rows) and rows[j].block == row.block and j not in items:
                j += 1
            raw = "\n".join(r.text for r in rows[i:j])
            yield block if raw == block.text else replace(block, text=raw, lines=None)
            i = j
            continue
        (label, item, separate), depth = items[i]
        i += 1
        if separate:
            if rows[i].block != row.block:
                # The label already has a real paragraph boundary. Keep it.
                yield replace(block, kind="list_item", level=depth, label=label, text="", lines=None)
                continue
            i += 1
        # Consume only manual lines within this paragraph. A flush tail
        # after the last item might be the prose following the list.
        j = i
        while (j < len(rows) and rows[j].block == row.block and j not in items
               and re.match("[א-ת]{2}", rows[j].text.lstrip())):
            j += 1
        bounded = j in items and rows[j].block == row.block
        while i < j:
            box = rows[i].box
            if not bounded and (not box or row.box[2] - box[2] < row.box[3] - row.box[1]):
                break
            item += " " + rows[i].text.strip()
            i += 1
        yield replace(block, kind="list_item", level=depth, label=label, text=item, lines=None)


def scan_items(original, paragraphs):
    """Use the reading view as the authority for paragraph and page boundaries."""
    sources = [(k, list(g)) for k, g in groupby(original, _scope)]
    groups = [(k, list(g)) for k, g in groupby(paragraphs, _scope)]
    if [k for k, _ in sources] != [k for k, _ in groups]:
        for _, group in groups:
            yield from group
        return
    for (scope, blocks), (_, group) in zip(sources, groups):
        rows = _rows(blocks, group) if scope is not None else None
        if not rows:
            yield from group
            continue
        items = _verified(rows)
        if items and all(not row.joined or i in items for i, row in enumerate(rows)):
            yield from _items(group, rows, items)
        else:
            yield from group
