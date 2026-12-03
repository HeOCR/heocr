"""Conservative reading order for RTL editorial pages with visible insets."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import re
from statistics import median

from heocr.ocr.regions import paper_level

Box = tuple[float, float, float, float]
_HEBREW = re.compile(r"[א-ת]")
_PAGE_NUMBER = re.compile(r"[\s\u200e\u200f]*\d{1,4}[\s\u200e\u200f]*\Z")
_MIN_COLUMN_LINES = 4


def _x(box):
    return (box[0] + box[2]) / 2


def _y(box):
    return (box[1] + box[3]) / 2


def _overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0]))


@dataclass(frozen=True)
class _Panel:
    box: Box
    dark: bool


@dataclass
class EditorialOrder:
    groups: list[list]
    body: list[list]
    inset: _Panel | None
    panel_groups: list[tuple[_Panel, list, list]]
    captions: frozenset[int]

    @property
    def lines(self):
        return [line for group in self.groups for line in group]

    def paragraphs(self):
        """Give column boundaries their own paragraph identifiers."""
        return [replace(line, paragraph=(f"editorial:{i}", str(j)), picture_caption=id(line) in self.captions)
                for i, group in enumerate(self.groups) for j, line in enumerate(group)]

    def recover_reverse_type(self, image, engine, dpi) -> int:
        from heocr.ocr.reverse_type import recover

        added = 0
        for panel, lines, group in self.panel_groups:
            original_count = len(lines)
            others = [line for candidate in self.groups if candidate is not group for line in candidate]
            if panel.dark and (count := recover(image, panel.box, lines, engine, dpi, surrounding=others)):
                group[:original_count] = lines
                added += count
        return added

    def accepts_tables(self, tables, *, page_boxes=None) -> bool:
        """Only discard table proposals made from the prose around a visible inset."""
        if not tables:
            return True
        if self.inset is None:
            return False
        x0, y0, x1, y1 = self.inset.box
        for table in tables:
            readings = [(page_boxes[id(line)] if page_boxes is not None else line.bbox, line.text) for line in table.lines]
            boxes = [box for box, _ in readings]
            # A recognizer can find a stray digit in an illustration. A numeric
            # lane beside it or two numeric readings inside it remain table evidence.
            numbers = [box for box, text in readings if any(c.isdigit() for c in text)]
            if (len(numbers) > 1 or any(not x0 < _x(box) < x1 for box in numbers)
                    or min(_y(b) for b in boxes) < y0 or max(_y(b) for b in boxes) > y1
                    or not any(_x(b) < x0 for b in boxes) or not any(_x(b) > x1 for b in boxes)):
                return False
        return True


def _panels(image, height):
    """Solid non-paper regions from a coarse ink map. Text or rules cannot fill a tile."""
    from PIL import Image

    gray = image if image.mode == "L" else image.convert("L")
    paper = paper_level(gray)
    step = max(3, round(height * .52))
    w, h = (max(1, round(n / step)) for n in image.size)
    if w * h > 30_000:
        return []
    dx, dy = image.width / w, image.height / h
    tone = gray.resize((w, h), Image.Resampling.BOX).tobytes()
    filled = gray.point(lambda p: 255 if p < paper - 15 else 0).resize((w, h), Image.Resampling.BOX).tobytes()
    unseen = {(p % w, p // w) for p, v in enumerate(filled) if v >= 198}
    panels = []
    while unseen:
        seed = unseen.pop()
        run, queue = [seed], deque([seed])
        while queue:
            x, y = queue.popleft()
            for neighbor in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    queue.append(neighbor)
                    run.append(neighbor)
        if len(run) < 30:
            continue
        xs, ys = zip(*run)
        l, r, t, b = min(xs), max(xs) + 1, min(ys), max(ys) + 1
        if ((r - l) * dx < 5 * height or (b - t) * dy < 3 * height
                or (r - l) * dx > .82 * image.width or (b - t) * dy > .53 * image.height
                or len(run) < .69 * (r - l) * (b - t)):
            continue
        box = (l * dx, t * dy, r * dx, b * dy)
        panels.append(_Panel(box, median(tone[y * w + x] for x, y in run) < paper - 45))
    return sorted(panels, key=lambda panel: (panel.box[1], -panel.box[2]))


def _inside(box, panel, pad):
    l, t, r, b = panel.box
    return l - pad <= _x(box) <= r + pad and t - pad <= _y(box) <= b + pad and _overlap(box, panel.box) >= .72 * (box[2] - box[0])


def _caption(box, panel, height):
    l, _, r, b = panel.box
    return (panel.dark and -.35 * height <= box[1] - b <= 1.8 * height
            and box[0] >= l - .6 * height and box[2] <= r + .6 * height
            and box[3] - box[1] <= 1.2 * height)


def _words_on_sides(line, x, height):
    if (len(line.words) < 4 or line.text != " ".join(word.text for word in line.words)
            or line.marks_turned or line.marks_unsure or line.number_readings or line.numbers_replaced
            or line.latin_runs_reread):
        return None
    left = [word for word in line.words if word.bbox[2] <= x]
    right = [word for word in line.words if word.bbox[0] >= x]
    if (min(len(left), len(right)) < 2 or len(left) + len(right) != len(line.words)
            or min(w.bbox[0] for w in right) - max(w.bbox[2] for w in left) < 1.25 * height):
        return None
    return left, right


def _fragment(line, words):
    return replace(line, words=words, text=" ".join(w.text for w in words),
                   confidences=[w.confidence for w in words],
                   bbox=[min(w.bbox[0] for w in words), min(w.bbox[1] for w in words),
                         max(w.bbox[2] for w in words), max(w.bbox[3] for w in words)])


def _column_support(lines, height):
    prose = [line for line in lines if line.bbox[2] - line.bbox[0] >= 4 * height
             and len(_HEBREW.findall(line.text)) >= 9]
    if len(prose) < _MIN_COLUMN_LINES:
        return None
    return min(_y(line.bbox) for line in prose), max(_y(line.bbox) for line in prose)


def _columns(lines, height, depth=0):
    """Vertical cuts supported by two concurrent prose regions and a persistent gutter."""
    if len(lines) < _MIN_COLUMN_LINES or depth >= 2:
        return [lines]
    cuts = {line.bbox[0] - .45 * height for line in lines} | {line.bbox[2] + .45 * height for line in lines}
    for line in lines:
        words = sorted(line.words, key=lambda word: word.bbox[0])
        for a, b in zip(words, words[1:]):
            if b.bbox[0] - a.bbox[2] >= 1.25 * height:
                cuts.add((a.bbox[2] + b.bbox[0]) / 2)
    proposals = []
    for x in sorted(cuts):
        left = [line for line in lines if line.bbox[2] <= x - .35 * height]
        right = [line for line in lines if line.bbox[0] >= x + .35 * height]
        split = [line for line in lines if line.bbox[2] > x - .35 * height and line.bbox[0] < x + .35 * height]
        split_words = [_words_on_sides(line, x, height) for line in split]
        if any(words is None for words in split_words):
            continue
        for line, (lword, rword) in zip(split, split_words, strict=True):
            left.append(_fragment(line, lword))
            right.append(_fragment(line, rword))
        lt, rt = _column_support(left, height), _column_support(right, height)
        if lt is None or rt is None or min(lt[1], rt[1]) - max(lt[0], rt[0]) < 3.4 * height:
            continue
        width = min(line.bbox[0] for line in right) - max(line.bbox[2] for line in left)
        if width >= .7 * height:
            proposals.append(((len(split), -width, -min(len(left), len(right))), left, right))
    if not proposals:
        return [lines]
    _, left, right = min(proposals, key=lambda cut: cut[0])
    return _columns(right, height, depth + 1) + _columns(left, height, depth + 1)


def _separate_panels(lines, panels, height):
    """Separate a word group read across a panel boundary before making regions."""
    for line in lines:
        fragments = [line]
        for p in panels:
            l, t, r, b = p.box
            if not t <= _y(line.bbox) <= b:
                continue
            for x in (l, r):
                parts = []
                for piece in fragments:
                    sides = _words_on_sides(piece, x, height) if piece.bbox[0] < x < piece.bbox[2] else None
                    if sides:
                        parts.extend(_fragment(piece, words) for words in sides)
                    else:
                        parts.append(piece)
                fragments = parts
        yield from fragments


def _body_sections(lines, panels, image, height):
    """A clean horizontal gap can separate two supported sets of columns."""
    from PIL import Image

    intervals = sorted([(line.bbox[1], line.bbox[3]) for line in lines]
                       + [(p.box[1], p.box[3]) for p in panels])
    if not intervals:
        return []
    cuts, edge = [], intervals[0][1]
    for top, bottom in intervals[1:]:
        if top - edge >= 4.25 * height:
            cuts.append((edge, top))
        edge = max(edge, bottom)
    # Test wide gaps first. A picture occupying the band blocks this cut even
    # if the nearby lines stop, so their columns continue across the inset.
    separate = []
    for a, b in sorted(cuts, key=lambda gap: gap[0] - gap[1])[:4]:
        y = (a + b) / 2
        above = [line for line in lines if _y(line.bbox) < y]
        below = [line for line in lines if _y(line.bbox) >= y]
        if min(len(above), len(below)) < 2 * _MIN_COLUMN_LINES:
            continue
        crop = image.crop((0, round(a + height / 2), image.width, round(b - height / 2)))
        tone = crop.convert("L").resize((32, 4), Image.Resampling.BOX).tobytes()
        if min(tone) < max(tone) - 17:
            continue
        first, second = _columns(above, height), _columns(below, height)
        if len(first) > 1 and len(second) > 1:
            separate = [*first, *second]
            break
    return separate or _columns(lines, height)


def has_editorial_line_count(lines) -> bool:
    """Cheap rejection before inspecting the raster or checking the deadline."""
    return 8 <= len(lines) <= 240


def editorial_order(image, lines) -> EditorialOrder | None:
    """Return line groups only when visible editorial panels and columns corroborate the order."""
    if not has_editorial_line_count(lines):
        return None
    height = median(line.bbox[3] - line.bbox[1] for line in lines)
    if height <= 0:
        return None
    panels = _panels(image, height)
    if not any(panel.dark for panel in panels):
        return None

    ordered = sorted(_separate_panels(lines, panels, height), key=lambda line: (_y(line.bbox), -line.bbox[2]))
    groups = {panel: [] for panel in panels}
    captions = {panel: [] for panel in panels}
    outside = []
    for line in ordered:
        adjusted = next((p for p in panels if _inside(line.bbox, p, .48 * height)), None)
        if adjusted is not None:
            groups[adjusted].append(line)
        elif (caption := next((p for p in panels if _caption(line.bbox, p, height)), None)) is not None:
            captions[caption].append(line)
        else:
            outside.append(line)

    # An isolated title belongs to the whole section underneath it. This also
    # covers a headline crossing a gutter that only exists in its body.
    headers = []
    while len(headers) < 3 and len(outside) > 8:
        first, second = outside[:2]
        gap = second.bbox[1] - first.bbox[3]
        tall = first.bbox[3] - first.bbox[1] >= 1.48 * height
        if gap < (1.05 if tall else 2.1) * height:
            break
        headers.append(outside.pop(0))

    bottom_panel = next((p for p in panels if p.dark and groups[p] and p.box[1] >= .47 * image.height), None)
    end = bottom_panel.box[1] - .65 * height if bottom_panel else .87 * image.height
    footer, pages, ancillary, body = [], [], [], []
    for line in outside:
        y = _y(line.bbox)
        if y >= .78 * image.height and _PAGE_NUMBER.fullmatch(line.text):
            pages.append(line)
        elif y >= .88 * image.height:
            footer.append(line)
        elif y >= end:
            ancillary.append(line)
        else:
            body.append(line)

    # Light sidebars can corroborate a lane, but their text is read after the
    # body. Dark regions remain indivisible whether they contain text or a picture.
    sidebar = [line for p in panels if not p.dark and p.box[1] < end for line in groups[p]]
    cols = _body_sections(body + sidebar, [panel for panel in panels if panel.box[1] < end], image, height)
    if len(cols) < 2:
        return None
    side_ids = {id(line) for line in sidebar}
    main = [[line for line in sorted(col, key=lambda line: _y(line.bbox)) if id(line) not in side_ids] for col in cols]
    if not all(main) and not sidebar:
        return None
    inset = next((p for p in panels if p.dark and p.box[1] < end
                  and any(_x(line.bbox) < p.box[0] and p.box[1] <= _y(line.bbox) <= p.box[3] for line in body)
                  and any(_x(line.bbox) > p.box[2] and p.box[1] <= _y(line.bbox) <= p.box[3] for line in body)), None)
    # A sidebar or panel is read as one group with its caption, after the
    # overlapping columns. Detached matter and footer follow.
    panel_groups = [(p, groups[p], groups[p] + captions[p]) for p in panels]
    caption_ids = set()
    for p in panels:
        if not p.dark or any(len(_HEBREW.findall(ln.text)) >= 8 for ln in groups[p]):
            continue
        caption_ids.update(map(id, captions[p]))
        if captions[p]:
            continue
        # The coarse panel can end a tile before the printed picture edge.
        # A small line on the paper directly below it can still be a caption.
        nearby = [line for line in outside if .2 * height <= line.bbox[1] - p.box[3] <= 2.65 * height
                  and line.bbox[3] - line.bbox[1] < 1.18 * height
                  and len(_HEBREW.findall(line.text)) >= 8
                  and _overlap(line.bbox, p.box) >= .9 * (line.bbox[2] - line.bbox[0])]
        if nearby:
            caption_ids.add(id(min(nearby, key=lambda line: line.bbox[1])))
    in_column: dict[int, list[list]] = {}
    after_columns = []
    for panel, _, group in panel_groups:
        l, t, r, b = panel.box
        owners = []
        if any(id(line) in caption_ids for line in group):
            for i, column in enumerate(main):
                if not column:
                    continue
                left = min(line.bbox[0] for line in column)
                right = max(line.bbox[2] for line in column)
                if (min(right, r) - max(left, l) >= .82 * (r - l)
                        and column[0].bbox[1] < t - height and column[-1].bbox[3] > b + height):
                    owners.append(i)
        if len(owners) == 1:
            in_column.setdefault(owners[0], []).append(group)
        else:
            after_columns.append(group)
    flow = [group for i, col in enumerate(main) for group in [col, *in_column.get(i, [])]]
    return EditorialOrder([headers, *flow, *after_columns, ancillary, footer, pages],
                          main, inset, panel_groups, frozenset(caption_ids))
