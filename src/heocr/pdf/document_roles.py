"""Conservative margin roles and physical page order for paginated OCR and PDFs."""

from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import replace
from itertools import groupby
import re

from heocr.contract import Block, Document, Line, Page
from heocr.pdf import running_titles

_ROLES = {"header": 0, "footnote": 2, "footer": 3}
_NOTE_START = re.compile(r"^\s*(?:[\[ (]?\d{1,2}[\].)]?|[*†‡]|[¹²³⁴⁵⁶⁷⁸⁹])\s+[^\W\d_]", re.UNICODE)


def _split_safe(block: Block) -> bool:
    return (block.kind == "text" and block.role == "body" and block.source in {"ocr", "text_layer"}
            and bool(block.lines) and not (block.note_refs or block.label or block.note_id)
            and block.text == "\n".join(line.text for line in block.lines))


def _role(line: Line, page: Page, body_top: float, body_bottom: float) -> str:
    x0, y0, x1, y1 = line.bbox
    height = page.height
    if not line.text.strip() or not 0 < y1 - y0 <= .026 * height:
        return "body"
    if y1 <= .068 * height and x1 - x0 <= .70 * page.width and body_top - y1 >= .015 * height:
        return "header"
    if y0 >= .945 * height and x1 - x0 <= .65 * page.width and y0 - body_bottom >= .022 * height:
        return "footer"
    if .86 * height <= y0 < .945 * height and y0 - body_bottom >= .032 * height and _NOTE_START.match(line.text):
        return "footnote"
    return "body"


def _group(block: Block, marks: list[str]) -> list[Block]:
    if len(set(marks)) == 1:
        role = marks[0]
        return [replace(block, role=role, flags=[*block.flags, "page_furniture"])] if role != "body" else [block]
    pieces = []
    for role, pairs in groupby(zip(marks, block.lines, strict=True), key=lambda pair: pair[0]):
        lines = [line for _, line in pairs]
        bbox = [fn(line.bbox[i] for line in lines) for i, fn in enumerate((min, min, max, max))]
        flags = [*block.flags, "document_role_line_split"]
        if role != "body":
            flags.append("page_furniture")
        pieces.append(replace(block, text="\n".join(line.text for line in lines), lines=lines, bbox=bbox,
                              role=role, flags=flags, checks=None, repairs=[]))
    # A block-level log has no line offsets. Keep it once, with the body when possible.
    keep = next((part for part in pieces if part.role == "body"), pieces[0])
    keep.checks = block.checks
    keep.repairs = block.repairs
    return pieces


_PAGE_NUMBER = re.compile(r"[-–—\[(]?\d{1,4}[-–—\])]?")
_PAGE_OF = re.compile(r"(?<!\S)\d{1,4}(\s*(?:/|מתוך|of)\s*)\d{1,4}(?!\S)")


def _key(text: str) -> str:
    """A margin line as it repeats from page to page: a page number at either end ("12", "(12)", "-12-", "- 12 -")
    or as "12 מתוך 40" / "12 of 40" / "12/40" is alike on every page, and any other number (an amount, a date inside
    a sentence) is part of the text."""
    words = _PAGE_OF.sub(r"0\g<1>0", text).split()
    while len(words) > 1 and not words[0].strip("-–—"):  # the dashes around "- 12 -"
        words = words[1:]
    while len(words) > 1 and not words[-1].strip("-–—"):
        words = words[:-1]
    if len(words) > 1:
        words = ["0" if k in (0, len(words) - 1) and _PAGE_NUMBER.fullmatch(word) else word
                 for k, word in enumerate(words)]
    elif words and _PAGE_NUMBER.fullmatch(words[0]):
        words = ["0"]
    return " ".join(words)


def _bounds(blocks: list[Block], page: Page) -> tuple[float, float] | None:
    candidates = [b for b in blocks if _split_safe(b)]
    # The middle text and any intervening table define where the body ends.
    middle = [line.bbox for block in candidates for line in block.lines
              if line.bbox[3] > .068 * page.height and line.bbox[1] < .86 * page.height]
    middle.extend(b.bbox for b in blocks if b.kind == "table" and b.bbox and b.bbox[1] < .86 * page.height)
    if len(middle) < 2:
        return None
    return min(box[1] for box in middle), max(box[3] for box in middle)


def _margin_keys(blocks: list[Block], page: Page) -> set[tuple[str, str]]:
    """The (role, text) of every header and footer candidate on a page."""
    bounds = _bounds(blocks, page)
    if bounds is None:
        return set()
    return {(role, _key(line.text)) for block in blocks if _split_safe(block) for line in block.lines
            if (role := _role(line, page, *bounds)) in ("header", "footer")}


def _edge_text(text: str) -> tuple[str, int | None] | None:
    """Keep the complete wording. A printed folio may be at either end."""
    words = text.strip(" –—-").split()
    number = None
    if words:
        for i in (0, -1):
            token = words[i].strip("-–—")
            if re.fullmatch(r"[0-9]{1,3}", token):
                number = int(token)
                words.pop(i)
                break
    title = " ".join(words)
    if not title:
        return ("", number) if number else None
    # A changing section label may count up once per page too.
    if number is not None and title in running_titles.SECTION_LABELS:
        return None
    if any(c.isdigit() for c in title):
        return None
    if not re.search("[א-ת]", title) and not (
        number is not None and len(words) >= 2 and re.search("[a-zA-Z]", title)
    ):
        return None
    return title, number


def _scan_edges(
    blocks: list[Block], page: Page, lines: list[Line],
) -> Iterator[tuple[str, Line, float, str, int | None]]:
    """One isolated outer line per end. Compare with the print below or above it."""
    for role in ("header", "footer"):
        top = role == "header"
        line = min(lines, key=lambda l: l.bbox[1]) if top else max(lines, key=lambda l: l.bbox[3])
        left, y0, right, y1 = line.bbox
        distance = (y1 if top else page.height - y0) / page.height
        if not (0 < distance <= .20 and 0 < y1 - y0 <= .032 * page.height
                and 0 < right - left <= .80 * page.width):
            continue
        if any(b.bbox and (b.bbox[1] < y1 if top else b.bbox[3] > y0)
               for b in blocks if b.source != "ocr" or not _split_safe(b)):
            continue
        gap = min((other.bbox[1] - y1 if top else y0 - other.bbox[3]
                   for other in lines if other is not line), default=-1)
        parsed = _edge_text(line.text)
        if parsed is None:
            continue
        title, number = parsed
        # A centred folio between dashes sometimes sits well above the bottom edge.
        if distance > .16 and (top or title or not re.fullmatch(r"[-–—] *[0-9]{1,3} *[-–—]", line.text.strip())):
            continue
        if not title and abs((left + right) / page.width - 1) > .28:
            continue
        if len(title) > 48 or (number is None and len(title) < 4):
            continue
        # A matching title *and* a counting folio are two independent signals.
        separation = 0 if title and number is not None else (.5 if number is not None else .75)
        if gap >= separation * (y1 - y0):
            yield role, line, distance, title, number


def _running_print(groups: dict[int, list[Block]], pages: dict[int, Page]) -> dict[int, dict[int, str]]:
    """Look for nearby repetitions and for corroboration across a whole volume.

    Opposite sides can carry different titles. Some scans store the leaves in reverse.
    Each decision belongs to the observed line, never to a predicted page number.
    """
    found: dict[int, dict[int, str]] = defaultdict(dict)
    if len(groups) < 3:
        return found
    heads: list[running_titles.Head] = []
    candidates = {}
    for i, blocks in groups.items():
        lines = [line for b in blocks if b.source == "ocr" and _split_safe(b) for line in b.lines
                 if line.text.strip()]
        if len(lines) < 5 or not any(len(line.text) >= 20 for line in lines):
            continue
        for role, line, distance, title, number in _scan_edges(blocks, pages[i], lines):
            candidates[i, role] = line, distance, title, number
        limit = min((b.bbox[1] for b in blocks if b.bbox and (b.source != "ocr" or not _split_safe(b))),
                    default=pages[i].height)
        if head := running_titles.top(pages[i], lines, limit):
            heads.append(head)
    for (i, role), (line, distance, title, number) in candidates.items():
        for step in ((1, -1) if number is not None else (0,)):
            matches = 0
            # A bounded neighbourhood keeps the comparison linear for long books.
            for delta in range(-6, 7):
                if not delta:
                    continue
                other = candidates.get((i + delta, role))
                if other is None:
                    continue
                _, other_distance, other_title, other_number = other
                expected = number + delta * step if number is not None else None
                if (other_title == title and other_number == expected
                        and abs(distance - other_distance) <= .045):
                    matches += 1
            if matches >= 2:
                found[i][id(line)] = role
                break
    for head in running_titles.repeated(heads):
        for part in head.parts:
            found[head.page][id(part)] = "header"
    return found


def _arrange(blocks: list[Block], page: Page, rtl: bool, repeated: set[tuple[str, str]],
             running: dict[int, str]) -> list[Block]:
    bounds = _bounds(blocks, page)
    if bounds is None:
        return blocks
    top, bottom = bounds
    new = []
    changed = False
    for block in blocks:
        if _split_safe(block):
            marks = [_role(line, page, top, bottom) for line in block.lines]
            # A header or footer repeats: a line in the margin band that no other page shares is a title or a note.
            marks = ["body" if role in ("header", "footer") and (role, _key(line.text)) not in repeated else role
                     for role, line in zip(marks, block.lines, strict=True)]
            if running:
                marks = [running.get(id(line), role) if role == "body" else role
                         for line, role in zip(block.lines, marks, strict=True)]
            if any(role != "body" for role in marks):
                new.extend(_group(block, marks))
                changed = True
                continue
        new.append(block)
    if not changed and not any(block.role in _ROLES for block in new):
        return blocks
    page.flags = [*page.flags, "document_roles_ordered"]
    # Preserve the established reading order within the body. Order tagged
    # furniture by position, with the declared direction for tied rows.
    def key(block):
        rank = _ROLES.get(block.role, 1)
        box = block.bbox
        return (rank, box[1], -box[2] if rtl else box[0]) if rank != 1 and box else (rank, 0, 0)
    return sorted(new, key=key)


def apply(doc: Document) -> None:
    capture = (doc._ocr_settings or {}).get("capture_type")
    if capture in {"phone", "camera-photo", "pixel", "iphone"}:
        return
    pages = {page.index: page for page in doc.pages if page.width > 0 and page.height > 0}
    groups = defaultdict(list)
    for block in doc.blocks:
        if block.page in pages:
            groups[block.page].append(block)
    seen: dict[tuple[str, str], set[int]] = defaultdict(set)
    for i, blocks in groups.items():
        for key in _margin_keys(blocks, pages[i]):
            seen[key].add(i)
    sides = Counter(i % 2 for i in groups)

    def repeats(found: set[int]) -> bool:
        # On at least two pages, and on half the pages of a long document; a running head that alternates
        # (the book's on one side, the chapter's on the other) is measured against the pages of its side.
        sides_found = {i % 2 for i in found}
        out_of = sides[sides_found.pop()] if len(sides_found) == 1 else len(groups)
        return len(found) >= max(2, -(-out_of // 2))

    repeated = {key for key, found in seen.items() if repeats(found)}
    running = _running_print(groups, pages)
    ordered = {i: _arrange(blocks, pages[i], doc._rtl, repeated, running.get(i, {}))
               for i, blocks in groups.items()}
    emitted = set()
    result = []
    for block in doc.blocks:
        if block.page not in ordered:
            result.append(block)
        elif block.page not in emitted:
            result.extend(ordered[block.page])
            emitted.add(block.page)
    if any("document_roles_ordered" in page.flags for page in doc.pages):
        if doc._plain_blocks is None:
            doc._plain_blocks = tuple(doc.blocks)
        doc.blocks[:] = result
