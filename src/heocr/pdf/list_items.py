"""Numbered and bulleted list items in a PDF text layer, as ``list_item`` blocks (on by default).

A PDF has no list structure: its reader keeps a numbered list as the lines of one text block. This
pass splits such a block where the lines carry an explicit marker, so a reader gets each item with its
``label`` and ``level`` as DOCX lists do. The block text is not changed: the plain-text view keeps the
original blocks (``doc._plain_blocks``), and the Markdown and Word views write the label before the item.

Conservative rules, because a wrong split cannot be seen in the text any more:

- the marker is a dotted number (``1.``, ``1.1.``, ``2.3)``), a number in parentheses, or a Hebrew letter
  with a point (``א.``) at the start of a line, followed by a space and text;
- a block is split only if at least two lines are markers and the markers count on: at one depth each
  marker is the previous one plus one, a deeper marker starts at 1 under it (``1.`` then ``1.1.``), and
  a shallower one continues its own depth. Any other order leaves the block as it is;
- the lines before the first marker stay a text block; a line after a marker joins that item only if its
  start edge is indented from the item's marker (a hanging indent) and it follows closely; anything
  else ends the list and is a text block again.

With ``wide`` (the default of ``extract``, ``pdf_wide_lists``) these are lists too:

- a line that starts with a bullet sign (``•``, ``▪``, or ``o`` on a page with other bullets) followed by words. A dash or
  an asterisk is not a bullet: signatures, attendance lists and notes start with them too;
- each numbered or lettered sequence by itself, on a page or over to the next one, so one stray number does not hide
  a page's lists, and a lettered list may stand inside a numbered one. Letters go on as Hebrew numerals (``י.``,
  ``יא.``) or as the alphabet, also in parentheses, or are small Latin letters. The next number of a list may
  lack the space after it (``2.text``). The markers of a sequence start at one edge, so a number that a wrapped
  sentence happens to put at the start of a line does not count;
- a line under an item that starts at the marker's own edge, when the line before it is full (typed clauses have no
  hanging indent);
- a new paragraph under an item, when it is indented to the item's text, or when the numbering goes on after it and it does
  not start at the margin as body text does. If neither shows, it is no part of the item. It stays a paragraph: a
  ``list_item`` of its own with the item's level, no label and the flag ``list_item_paragraph``.

A sequence ends where more than two lines of other text, or a table, stand between two markers: numbered headings with
their sections between them are not a list. A line with dot leaders (a table of contents) is never an item.
"""

from dataclasses import replace
import re
from statistics import median

from heocr.contract import Block, Document, Line
from heocr.pdf.document_roles import _split_safe

_DOTTED = re.compile(r"^(\d{1,3}(?:\.\d{1,3})*[.)]|\d{1,3}(?:\.\d{1,3})+)\s+(?=\S)")
_PAREN = re.compile(r"^\((\d{1,3})\)\s+(?=\S)")
_ALPHABET = "אבגדהוזחטיכלמנסעפצקרשת"  # no final forms: a final letter is never a list marker
_LETTER = re.compile(rf"^([{_ALPHABET}])[.)]\s+(?=\S)")
_LETTERS = re.compile(rf"^(\(?)([{_ALPHABET}]{{1,2}})([.)])\s+(?=\S)")
_BULLETS = "•●▪◦■◼□➢✓✔❖◆♦➤►‣⁃∙"
_BULLET = re.compile(rf"^([{_BULLETS}])\s*(?=\S)")
_RTL_PAREN = re.compile(rf"^([1-9][0-9]?|[{_ALPHABET}])\(\s+(?=[א-ת])")
_CLOSE = re.compile(r"^(\d{1,3}[.)])(?=[^\W\d_])")  # no space: only as the next number of a list
_LATIN = re.compile(r"^([a-z])[.)]\s+(?=\S)")
_SMALL_BULLET = re.compile(r"^(o)\s+(?=[^\Wa-z_])")
_WORD = re.compile(r"[^\W\d_]{2}")
_LEADER = re.compile(r"\.{5}|(?:\. ){5}|…{2}")  # a table of contents
_LOOSE = 2  # lines of other text that may stand between two items of a sequence; numbered headings have more
_EDGE = 6.0  # points: how far apart the markers of one sequence may start
_FULL = 0.03  # share of the block's width: what a line may lack beyond its next word and still be full
_TIGHT = 1.9  # line pitches: the most a continuation line may be below the line before it
_INDENT = 2.5  # points: how far a continuation line must start inside its marker's edge
_APART = 1.3  # times the usual line spacing: further down is a new paragraph
_BELOW = 4.5  # line heights, top to top: the most a paragraph of an item is below the line before it
_COLUMN = 60.0  # points: how far apart two blocks of one column may start
_SHORT = 0.6  # share of its column: a line that ends before this ends a paragraph, whatever the next word
_DEEP = 3.0  # line heights: how much further in than the item's text a paragraph of it may start (a first-line indent)


def _marker(text: str):
    """(label, number path, kind, rest) for a line that starts with a marker, else None."""
    m = _DOTTED.match(text)
    if m:
        return (text[: m.end()].rstrip(), tuple(int(n) for n in m.group(1).rstrip(".)").split(".")), "num",
                text[m.end():])
    m = _PAREN.match(text)
    if m:
        return text[: m.end()].rstrip(), (int(m.group(1)),), "paren", text[m.end():]
    m = _LETTER.match(text)
    if m:
        return text[: m.end()].rstrip(), (_ALPHABET.index(m.group(1)) + 1,), "letter", text[m.end():]
    return None


def _counts_on(paths: list[tuple[int, ...]]) -> bool:
    last: dict[int, tuple[int, ...]] = {}
    for path in paths:
        depth = len(path)
        if depth > 1 and last.get(depth - 1) != path[:-1]:
            return False
        previous = last.get(depth)
        if previous is None:
            if path[-1] != 1 and depth > 1:
                return False
        elif previous[:-1] != path[:-1] or path[-1] != previous[-1] + 1:
            return False
        last[depth] = path
        for deeper in [d for d in last if d > depth]:
            del last[deeper]
    return True


def _numeral(letters: str) -> int | None:
    """The value of one or two letters as a Hebrew numeral (יא = 11, טו = 15), None if they are no numeral below 100."""
    values = [_ALPHABET.index(c) + 1 if _ALPHABET.index(c) < 9 else (_ALPHABET.index(c) - 8) * 10 for c in letters]
    if len(values) == 1:
        return values[0]
    tens, ones = values
    if letters in ("טו", "טז"):
        return tens + ones
    return tens + ones if 10 <= tens < 100 and ones < 10 and tens + ones not in (15, 16) else None


def _wide_marker(text: str, rtl: bool = False):
    """As :func:`_marker`, and bullets, letters in parentheses and numerals of two letters. The path of a letter
    holds its value as a numeral; a single letter's place in the alphabet is a second one."""
    if _LEADER.search(text):
        return None
    if (m := _BULLET.match(text) or _SMALL_BULLET.match(text)):
        rest = text[m.end():]
        if _WORD.search(rest) and not any(c in _BULLETS for c in rest):
            return m.group(1), (0,), "small bullet" if m.group(1) == "o" else "bullet", rest
        return None
    # A mirrored closing parenthesis can arrive as an opening one. Keep its
    # spelling and require a sequence with the same marker and starting edge.
    if rtl and (m := _RTL_PAREN.match(text)):
        token = m.group(1)
        value, kind = (int(token), "num(") if token.isdigit() else (_numeral(token), "letter(")
        return token + "(", (value,), kind, text[m.end():]
    if (m := _LETTERS.match(text)) and (value := _numeral(m.group(2))) is not None:
        if m.group(1) and m.group(3) == ".":
            return None
        return text[: m.end()].rstrip(), (value,), "letter" + m.group(1) + m.group(3), text[m.end():]
    if m := _LATIN.match(text):
        return text[: m.end()].rstrip(), (ord(m.group(1)) - 96,), "latin", text[m.end():]
    if m := _CLOSE.match(text):
        return m.group(1), (int(m.group(1)[:-1]),), "num", text[m.end():]
    return _marker(text)


def _follows(style: str, last: tuple[int, ...], path: tuple[int, ...]) -> bool:
    if last[:-1] != path[:-1]:
        return False
    if style.startswith("letter") and last[0] >= 10 and path[0] == last[0] + 10:
        return True  # י, כ, ל: the order of the alphabet
    return path[-1] == last[-1] + 1


def _sequences(lines: list[tuple[Line, bool, int]], loose: dict[int, int] | None = None) -> dict[int, tuple]:
    """The lines (with their direction and page) that are list items, as ``id(line)`` -> marker with its level: bullets, and
    the sequences of at least two numbers or letters of one kind and one starting edge that count on, on a page or over
    to the next one. ``2.1.`` right under ``2.`` counts on too. ``loose`` counts, for each line, the lines
    before it that belong to no item: a sequence breaks where more than ``_LOOSE`` of them stand between two markers."""
    found = [(line, rtl, page, m) for line, rtl, page in lines if (m := _wide_marker(line.text, rtl))]
    # Numbered notes below a table can arrive as ordinary body blocks. Only
    # extend the marker vocabulary at the page's usual text size or larger.
    pages = {page for _, _, page, m in found if m[0].endswith("(") or m[0] == "◼"}
    if pages:
        heights = {page: [] for page in pages}
        for line, _, page in lines:
            if page in pages:
                heights[page].append(line.bbox[3] - line.bbox[1])
        minimum = {page: 0.9 * median(sizes) for page, sizes in heights.items()}
        found = [(line, rtl, page, m) for line, rtl, page, m in found
                 if not (m[0].endswith("(") or m[0] == "◼") or line.bbox[3] - line.bbox[1] >= minimum[page]]
    lists: list[dict] = []
    member: set[int] = set()
    for line, rtl, page, (_, path, style, _) in found:
        if style.endswith("bullet"):
            continue
        edge, home = _edge(line, rtl), None
        near = [known for known in reversed(lists) if known["style"] == style and known["rtl"] == rtl and page - known["page"] <= 1
                and (loose is None or loose[id(line)] - loose[id(known["line"])] <= _LOOSE)]
        for known in near:
            if len(known["path"]) == len(path) and abs(known["edge"] - edge) <= _EDGE and _follows(style, known["path"], path):
                home = known
                member |= {id(known["line"]), id(line)}
                break
        if home is None and _CLOSE.match(line.text):
            continue
        if home is None:
            home = {"style": style, "rtl": rtl, "edge": edge}
            lists.append(home)
            parent = next((known for known in near if len(path) > 1 and path[-1] == 1 and known["path"] == path[:-1]), None)
            if parent is not None:
                member |= {id(parent["line"]), id(line)}
        home.update(path=path, page=page, line=line)
    bulleted = {page for _, _, page, m in found if m[2] == "bullet"}
    marks: dict[int, tuple] = {}
    for line, _, page, m in found:
        if m[2] == "small bullet":
            if page in bulleted:
                marks[id(line)] = (*m, 1)
        elif m[2] == "bullet" or id(line) in member:
            marks[id(line)] = (*m, len(m[1]) - 1)
    return marks


def _edge(line: Line | Block, rtl: bool) -> float:
    return line.bbox[2] if rtl else line.bbox[0]


def _valid(found) -> bool:
    """Whether the markers of a run of blocks are one kind and count on."""
    if len(found) < 2 or len({m[2] for m in found}) != 1:
        return False
    if found[0][2] == "num":
        return _counts_on([m[1] for m in found])
    return all(b[1][0] == a[1][0] + 1 for a, b in zip(found, found[1:]))


def _full(line: Line, after: Line, block: Block, rtl: bool) -> bool:
    """Whether the line breaks because the first word of the line ``after`` it would not have fitted."""
    x0, _, x1, _ = block.bbox
    words = after.text.split()
    word = (len(words[0]) + 1) / max(len(after.text), 1) * (after.bbox[2] - after.bbox[0]) if words else 0.0
    return (line.bbox[0] - x0 if rtl else x1 - line.bbox[2]) <= word + _FULL * (x1 - x0)


def _inward(line: Line, edge: float, rtl: bool) -> float:
    """How far the line starts inside ``edge``, in reading direction."""
    return edge - line.bbox[2] if rtl else line.bbox[0] - edge


def _usual_step(lines: list[Line]) -> float:
    """The closest spacing of the block's lines, top to top: what two lines of one paragraph have."""
    height = median(line.bbox[3] - line.bbox[1] for line in lines)
    steps = [b.bbox[1] - a.bbox[1] for a, b in zip(lines, lines[1:])]
    return min((step for step in steps if step >= 0.8 * height), default=1.5 * height)


def _columns(blocks: list[Block], safe: list[bool]) -> dict[int, float]:
    """The width of the text column each safe block stands in, by ``id``: the page's longest reach from about the block's
    own starting edge. A block with something beside it has only its own width."""
    out: dict[int, float] = {}
    for block, ok in zip(blocks, safe, strict=True):
        if not ok:
            continue
        rtl = block.direction == "rtl"
        x0, y0, x1, y1 = block.bbox
        out[id(block)] = x1 - x0
        page = [(b, good) for b, good in zip(blocks, safe, strict=True) if b.page == block.page and b is not block and b.bbox]
        if any(b.bbox[1] < y1 and b.bbox[3] > y0 and (b.bbox[2] <= x0 if rtl else b.bbox[0] >= x1) for b, _ in page):
            continue
        for b, good in page:
            if good and (b.direction == "rtl") == rtl and abs(b.bbox[2] - x1 if rtl else b.bbox[0] - x0) <= _COLUMN:
                out[id(block)] = max(out[id(block)], x1 - b.bbox[0] if rtl else b.bbox[2] - x0)
    return out


def _short(line: Line, block: Block, width: float) -> bool:
    """Whether the line stops well before the end of its column, so that it ends a paragraph. A short block cannot show it itself."""
    return _inward(line, _edge(block, block.direction == "rtl"), block.direction == "rtl") + line.bbox[2] - line.bbox[0] < _SHORT * width


def _breaks(before: Line, line: Line, block: Block, step: float, width: float) -> bool:
    """Whether a new paragraph starts at ``line``: the line before it is short, or it stands further down or further in."""
    rtl = block.direction == "rtl"
    return (not _full(before, line, block, rtl) or _short(before, block, width) or line.bbox[1] - before.bbox[1] > _APART * step
            or _inward(line, _edge(before, rtl), rtl) >= _INDENT)


def _text_inset(lines: list[Line], label: str, rtl: bool) -> float:
    """How far inside its marker's edge the text of an item starts: its wrapped lines show it, else the marker's share of the line."""
    first = lines[0]
    hanging = [inset for line in lines[1:] if (inset := _inward(line, _edge(first, rtl), rtl)) >= _INDENT]
    return hanging[0] if hanging else (len(label) + 1) / max(len(first.text), 1) * (first.bbox[2] - first.bbox[0])


def _goes_on(blocks: list[Block], safe: list[bool], accepted: dict[int, tuple]) -> set[int]:
    """The items (``id`` of their first line) that another item of their own list follows."""
    found = [(line, _edge(line, b.direction == "rtl"), b.page, accepted[id(line)])
             for b, ok in zip(blocks, safe, strict=True) if ok for line in b.lines if id(line) in accepted]
    return {id(line) for i, (line, edge, page, mark) in enumerate(found)
            if any(later[2] == mark[2] and abs(x - edge) <= _EDGE and 0 <= at - page <= 1
                   and (_follows(mark[2], mark[1], later[1]) if mark[1] != (0,) else later[0] == mark[0])
                   for _, x, at, later in found[i + 1:])}


def _nested(blocks: list[Block], safe: list[bool], accepted: dict[int, tuple], widths: dict[int, float]) -> list[list | None]:
    """The pieces of each safe block, with the paragraphs that belong to an item as ``paragraph`` pieces that hold its marker.

    A paragraph belongs to the item above it when it is indented to the item's text, or when the numbering goes on after
    it and it does not start at the margin, as body text does. Every line of it must. If neither shows, it is no part of the
    item and ends the list there. The margin is the outermost edge of the page's lines, and the edge of the text above
    its first item."""
    ongoing = _goes_on(blocks, safe, accepted)
    margins: dict[int, list[float]] = {}
    listed: set[int] = set()
    for block, ok in zip(blocks, safe, strict=True):
        if not ok:
            continue
        rtl = block.direction == "rtl"
        for line in block.lines:
            edges = margins.setdefault(block.page, [_edge(line, rtl)])
            edges[0] = (max if rtl else min)(edges[0], _edge(line, rtl))
            if id(line) in accepted:
                listed.add(block.page)
            elif block.page not in listed:
                edges.append(_edge(line, rtl))

    out: list[list | None] = []
    items: list[dict] = []  # the open item and the ones it stands in
    for block, ok in zip(blocks, safe, strict=True):
        if not ok:
            if block.role == "body":
                items = []
            out.append(None)
            continue
        rtl = block.direction == "rtl"
        step = _usual_step(block.lines)
        pieces: list = []
        out.append(pieces)
        for kind, lines, mark in _pieces(block, accepted, widths[id(block)]):
            if kind == "item":
                edge = _edge(lines[0], rtl)
                items = [item for item in items if item["page"] == block.page and item["rtl"] == rtl
                         and _inward(lines[0], item["edge"], rtl) >= _INDENT]
                items.append({"page": block.page, "rtl": rtl, "edge": edge, "mark": mark, "on": id(lines[0]) in ongoing,
                              "text": _text_inset(lines, mark[0], rtl)})
                for item in items:
                    item["last"] = lines[-1]
                pieces.append((kind, lines, mark))
                continue
            starts = [0, *(n for n in range(1, len(lines)) if _breaks(lines[n - 1], lines[n], block, step, widths[id(block)])), len(lines)]
            for a, b in zip(starts, starts[1:]):
                part = lines[a:b]
                owner = _owner(part, items, block, margins[block.page])
                if owner is None:
                    items = []
                    if pieces and pieces[-1][0] == "text":
                        pieces[-1][1].extend(part)
                    else:
                        pieces.append(("text", list(part), None))
                    continue
                items = items[:items.index(owner) + 1]
                for item in items:
                    item["last"] = part[-1]
                pieces.append(("paragraph", part, owner["mark"]))
    return out


def _owner(part: list[Line], items: list[dict], block: Block, margins: list[float]) -> dict | None:
    """The innermost open item that the paragraph belongs to."""
    rtl = block.direction == "rtl"
    height = part[0].bbox[3] - part[0].bbox[1]
    if any(abs(_edge(line, rtl) - margin) < _INDENT for line in part for margin in margins):
        return None
    for item in reversed(items):
        if (item["page"] != block.page or item["rtl"] != rtl
                or not 0 <= part[0].bbox[1] - item["last"].bbox[1] <= _BELOW * height):
            continue
        insets = [_inward(line, item["edge"], rtl) for line in part]
        near = max(_INDENT, item["text"] - 0.35 * height)
        if min(insets) >= near and max(insets) <= item["text"] + _DEEP * height:
            return item
        if item["on"] and min(insets) > -_INDENT and max(insets) <= item["text"] + _DEEP * height:
            return item
    return None


def _pieces(block: Block, accepted: dict[int, tuple] | None = None, width: float = 0.0):
    lines = block.lines or []
    rtl = block.direction == "rtl"
    marks = [_marker(line.text) if accepted is None else accepted.get(id(line)) for line in lines]
    step = _usual_step(lines) if lines else 0.0
    heights = sorted(line.bbox[3] - line.bbox[1] for line in lines)
    pitch = heights[len(heights) // 2] or 1.0
    out: list[tuple[str, list[Line], tuple | None]] = []
    current = None
    last_bottom = 0.0
    for line, mark in zip(lines, marks, strict=True):
        if mark:
            current = ["item", [line], mark]
            out.append(current)
        elif (current is not None and current[0] == "item"
              and abs(_edge(line, rtl) - _edge(current[1][0], rtl)) >= _INDENT
              and (_edge(line, rtl) < _edge(current[1][0], rtl) if rtl else _edge(line, rtl) > _edge(current[1][0], rtl))
              and line.bbox[1] - last_bottom <= _TIGHT * pitch
              and (accepted is None or _full(current[1][-1], line, block, rtl) and not _short(current[1][-1], block, width)
                   and line.bbox[1] - current[1][-1].bbox[1] <= _APART * step)):
            current[1].append(line)
        elif (accepted is not None and current is not None and line.bbox[1] - last_bottom <= _TIGHT * pitch
              and abs(_edge(line, rtl) - _edge(current[1][-1 if len(current[1]) > 1 else 0], rtl)) < _INDENT
              and _full(current[1][-1], line, block, rtl) and not _short(current[1][-1], block, width)
              and line.bbox[1] - current[1][-1].bbox[1] <= _APART * step):
            current[1].append(line)
        else:
            if not out or out[-1][0] != "text":
                out.append(["text", [], None])
            out[-1][1].append(line)
            current = None
        last_bottom = line.bbox[3]
    return out


def _build(block: Block, lines: list[Line], flags: list[str], **kw) -> Block:
    bbox = [fn(line.bbox[i] for line in lines) for i, fn in enumerate((min, min, max, max))]
    return replace(block, text="\n".join(line.text for line in lines), lines=lines, bbox=bbox,
                   flags=[*block.flags, *flags], checks=None, repairs=[], **kw)


def _split(block: Block, depth_rank: list[int], pieces: list | None = None) -> list[Block] | None:
    """``pieces``: the wide rule's (``_nested``), whose markers hold their level."""
    wide = pieces is not None
    pieces = pieces if wide else _pieces(block)
    if all(kind == "text" for kind, _, _ in pieces):
        return None
    out: list[Block] = []
    for kind, lines, mark in pieces:
        if kind == "text":
            out.append(_build(block, lines, ["pdf_list_split"]))
            continue
        if kind == "paragraph":
            out.append(_build(block, lines, ["pdf_list_item", "list_item_paragraph"], kind="list_item", level=mark[4]))
            continue
        label, path, style, rest = mark[:4]
        item_lines = [replace(lines[0], text=rest), *lines[1:]]
        level = mark[4] if wide else depth_rank.index(len(path)) if style == "num" else 0
        close = wide and _CLOSE.match(lines[0].text)
        piece = _build(block, item_lines, ["pdf_list_item", *(["label_suffix_nothing"] if close else [])], kind="list_item", label=label, level=level)
        out.append(piece)
    # A block-level log has no line offsets: keep it once, on the first piece.
    out[0].checks = block.checks
    out[0].repairs = block.repairs
    return out


def _narrow(blocks: list[Block], safe: list[bool]) -> list[Block]:
    """The blocks with their lists split where all the markers of a page's run of blocks count on."""
    result: list[Block] = []
    start = 0
    while start < len(blocks):
        end = start + 1
        if safe[start]:
            while end < len(blocks) and safe[end] and blocks[end].page == blocks[start].page:
                end += 1
        run = blocks[start:end]
        found = [m for b in run if safe[start] for line in b.lines if (m := _marker(line.text))]
        if safe[start] and _valid(found):
            ranks = sorted({len(m[1]) for m in found})
            for block in run:
                result.extend(_split(block, ranks) or [block])
        else:
            result.extend(run)
        start = end
    return result


def _wide(blocks: list[Block], safe: list[bool]) -> list[Block]:
    """The blocks with their bulleted lists and each numbered or lettered sequence split."""
    lines = [(line, b.direction == "rtl", b.page) for b, ok in zip(blocks, safe, strict=True) if ok for line in b.lines]
    accepted = _sequences(lines)
    if not accepted:
        return blocks
    widths = _columns(blocks, safe)
    loose: dict[int, int] = {}
    count = 0
    for block, pieces in zip(blocks, _nested(blocks, safe, accepted, widths), strict=True):
        if pieces is None:  # a table between two numbered headings
            count += len(block.cells or block.lines or [block]) if block.role == "body" else 0
            continue
        for kind, piece, _ in pieces:
            for line in piece:
                loose[id(line)] = count
                count += kind == "text"
    accepted = _sequences(lines, loose)
    return [piece for block, pieces in zip(blocks, _nested(blocks, safe, accepted, widths), strict=True)
            for piece in (pieces and _split(block, [], pieces) or [block])]


def mark(doc: Document, wide: bool = True) -> bool:
    """Split the lists in text-layer blocks into list items. True if any block was split. ``wide`` is the module's second rule."""
    blocks = list(doc.blocks)
    safe = [b.page is not None and b.source == "text_layer" and _split_safe(b) for b in blocks]
    result = (_wide if wide else _narrow)(blocks, safe)
    changed = [id(b) for b in result] != [id(b) for b in blocks]
    if changed:
        if doc._plain_blocks is None:
            doc._plain_blocks = tuple(blocks)
        doc.blocks[:] = result
    return changed
