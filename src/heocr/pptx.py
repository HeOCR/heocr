"""The PPTX route (D4e): our own reading of PresentationML, slide by slide.

- **Slides in order** (the presentation's slide list). Every block carries its slide's number
  (``slide``, from 1), and every slide read has a ``pages`` entry (blank, hidden and missing
  slides included), with ``document.page_count`` the length of the slide list. A slide hidden in
  the presentation is not read, as PowerPoint leaves it out when it prints or exports: it is one
  ``unread`` entry (``hidden_slide_not_read``). With ``pptx_hidden_slides`` it is read,
  and its blocks are flagged ``hidden_slide``.
- **Reading order by position:** a slide's shapes are grouped into rows (shapes whose vertical
  extents overlap by half the smaller one), rows top to bottom, and within a row right to left
  in an RTL deck (left to right otherwise). The title comes first. Groups are ordered the same way
  inside, with their child coordinates mapped to the slide. A placeholder without its own
  position takes its layout's, then its master's.
- **Text:** a block per paragraph, with line breaks and fields (slide number, date) kept. The
  title is a heading (level 1); explicit bullets (``buChar``) and numbering (``buAutoNum``) are
  labels. A paragraph's ``rtl`` decides its direction, else its first strong character. Footer,
  date and slide-number placeholders on a slide get the role ``footer``.
- **Tables** are table blocks, with ``gridSpan``/``rowSpan`` as spans and ``merged_above`` cells
  in the positions a merge covers in later rows, as in the other routes.
- **Speaker notes** get the role ``notes`` (the notes slide's body placeholder only).
- **Pictures** are read by OCR, as DOCX images are (D2e2a). SmartArt text is read from its data
  part (flagged ``from_smartart``). Charts, media and OLE objects go to ``unread``.
- **Hidden shapes** are read and flagged ``hidden_shape``, never dropped silently.
- **Limits:** at most ``max_pages`` slides (``contract.MAX_PAGES``); the rest are one ``unread``
  entry (``page_limit``).
"""

from __future__ import annotations

from heocr import office_switches

import math
import re
import zipfile
from collections import Counter
from dataclasses import dataclass, field

import defusedxml
from defusedxml import ElementTree

from heocr import repairs
from heocr.contract import Block, Cell, Document, Page, Unread, cap_span, page_limit
from heocr.docx.numformat import hebrew_letter, hebrew_numeral, latin_letter, roman
from heocr.docx.reader import DocxError, _Package, _picture_crop, image_blocks
from heocr.office_chart import read_chart
from heocr.office_text import OfficeText
from heocr.office_titles import mark as mark_titles

TOOL = "heocr.pptx"
P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
CH = "{http://schemas.openxmlformats.org/drawingml/2006/chart}"
DGM = "{http://schemas.openxmlformats.org/drawingml/2006/diagram}"
_STRICT = (
    (b"http://purl.oclc.org/ooxml/presentationml/main", b"http://schemas.openxmlformats.org/presentationml/2006/main"),
    (b"http://purl.oclc.org/ooxml/drawingml/main", b"http://schemas.openxmlformats.org/drawingml/2006/main"),
    (b"http://purl.oclc.org/ooxml/officeDocument/relationships", b"http://schemas.openxmlformats.org/officeDocument/2006/relationships"),
    (b"http://purl.oclc.org/ooxml/drawingml/diagram", b"http://schemas.openxmlformats.org/drawingml/2006/diagram"),
)
_URI_TABLE = "/drawingml/2006/table"
_URI_CHART = "/drawingml/2006/chart"
_URI_DIAGRAM = "/drawingml/2006/diagram"
MAX_GROUP_DEPTH = 100  # nested groups kept as structure; deeper shapes are read flat, with the last transform
COLUMN_OVERLAP = 0.65  # share of the wider text box covered by the narrower one
ROW_OVERLAP = 0.5  # shapes are on one row when their vertical extents overlap by this share of the smaller one
TITLE_TYPES = ("title", "ctrTitle")
FOOTER_TYPES = ("ftr", "dt", "sldNum")

_STRONG = re.compile(r"[A-Za-zÀ-ɏ֐-ࣿיִ-﷿ﹰ-ﻼ]")
_RTL_CHAR = re.compile(r"[֐-ࣿיִ-﷿ﹰ-ﻼ]")
_HEBREW = re.compile(r"[֐-׿]")

# a:buAutoNum schemes: (number renderer, before, after).
_AUTONUM = {
    "arabicPeriod": (str, "", "."), "arabicParenR": (str, "", ")"), "arabicParenBoth": (str, "(", ")"), "arabicPlain": (str, "", ""),
    "arabicDbPeriod": (str, "", "."), "arabicDbPlain": (str, "", ""),
    "alphaLcPeriod": (latin_letter, "", "."), "alphaLcParenR": (latin_letter, "", ")"), "alphaLcParenBoth": (latin_letter, "(", ")"),
    "alphaUcPeriod": (lambda v: latin_letter(v).upper(), "", "."), "alphaUcParenR": (lambda v: latin_letter(v).upper(), "", ")"),
    "alphaUcParenBoth": (lambda v: latin_letter(v).upper(), "(", ")"),
    "romanLcPeriod": (lambda v: roman(v).lower(), "", "."), "romanLcParenR": (lambda v: roman(v).lower(), "", ")"),
    "romanLcParenBoth": (lambda v: roman(v).lower(), "(", ")"),
    "romanUcPeriod": (roman, "", "."), "romanUcParenR": (roman, "", ")"), "romanUcParenBoth": (roman, "(", ")"),
    "hebrew2Minus": (hebrew_letter, "", "-"),
}


class PptxError(ValueError):
    pass


@dataclass
class _Item:
    """A shape on a slide, with its box in slide coordinates (EMU)."""

    element: object
    box: tuple[float, float, float, float] | None
    kind: str  # "sp", "grp", "table", "pic", "chart", "diagram", "other"
    children: list["_Item"] = field(default_factory=list)
    placeholder: str | None = None  # the placeholder's type ("body" when it has an index only)
    flattened: bool = False  # read beyond MAX_GROUP_DEPTH, without the deeper groups' own transforms


# A transform from a group's child coordinates to the slide's: x' = sx * x + tx, y' = sy * y + ty.
# Nested groups compose into one, so no chain of calls grows with the nesting.
Affine = tuple[float, float, float, float]


def _apply(transform: Affine | None, box):
    if transform is None or box is None:
        return box
    sx, sy, tx, ty = transform
    return (sx * box[0] + tx, sy * box[1] + ty, sx * box[2] + tx, sy * box[3] + ty)


def _xfrm(element) -> tuple[float, float, float, float] | None:
    """The box (x0, y0, x1, y1) of a shape's own transform, in its parent's coordinates."""
    for path in ("./" + P + "spPr/" + A + "xfrm", "./" + P + "grpSpPr/" + A + "xfrm", "./" + P + "xfrm"):
        xfrm = element.find(path)
        if xfrm is not None:
            off, ext = xfrm.find(A + "off"), xfrm.find(A + "ext")
            if off is not None and ext is not None:
                x, y = _num(off.get("x")), _num(off.get("y"))
                return (x, y, x + _num(ext.get("cx")), y + _num(ext.get("cy")))
    return None


def _num(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _nv(element):
    """The shape's non-visual properties (cNvPr) and its placeholder element, if any."""
    for child in element:
        if child.tag.startswith(P + "nv"):
            c_nv = child.find(P + "cNvPr")
            ph = child.find(P + "nvPr/" + P + "ph")
            return c_nv, ph
    return None, None


def _placeholder_key(ph) -> tuple[str, str | None]:
    kind = ph.get("type", "body" if ph.get("idx") is not None else "body")
    return kind, ph.get("idx")


class _Deck:
    def __init__(self, body: bytes, doc: Document) -> None:
        self.pkg = _Package(body)
        self.doc = doc
        self.repairs_on = doc.options.get("repairs", True)
        main = next((t for _, typ, t in self.pkg.rels("") if typ.endswith("/officeDocument")), "ppt/presentation.xml")
        root = self.xml(main)
        if root is None:
            raise PptxError("no presentation part")
        rels = {rid: (typ, target) for rid, typ, target in self.pkg.rels(main)}
        self.slides = []
        id_list = root.find(P + "sldIdLst")
        for sld in id_list if id_list is not None else []:
            typ, target = rels.get(sld.get(R + "id", ""), ("", ""))
            if typ.endswith("/slide"):
                self.slides.append(target)
        size = root.find(P + "sldSz")
        self.size = (
            max(_num(size.get("cx")) if size is not None else 0.0, 0.0) / 12700,
            max(_num(size.get("cy")) if size is not None else 0.0, 0.0) / 12700,
        )
        first = root.get("firstSlideNum") or ""
        self.first_number = int(first) if first.isdecimal() else 1
        self.rtl_attr = (root.get("rtl") or "").lower() in ("1", "true")
        self.default_style = root.find(P + "defaultTextStyle")
        self._layout_boxes: dict[str, dict] = {}
        self._templates = {}
        self._relationships: dict[str, dict[str, str]] = {}

    def read(self, name: str) -> bytes | None:
        data = self.pkg.read(name)
        if data is None:
            return None
        for strict, transitional in _STRICT:
            data = data.replace(strict, transitional)
        return data

    def xml(self, name: str | None):
        data = self.read(name) if name else None
        return ElementTree.fromstring(data) if data else None

    def rel(self, part: str, suffix: str) -> str | None:
        if part not in self._relationships:
            links: dict[str, str] = {}
            for _, kind, target in self.pkg.rels(part):
                links.setdefault(kind.rsplit("/", 1)[-1], target)
            self._relationships[part] = links
        return self._relationships[part].get(suffix)

    def template(self, part: str | None):
        if part not in self._templates:
            try:
                self._templates[part] = self.xml(part)
            except (DocxError, ElementTree.ParseError, defusedxml.DefusedXmlException):
                self._templates[part] = None
                self.doc.unread.append(Unread(scope="block", reason="pptx_template_unreadable",
                                              detail="slide layout or master could not be read"))
        return self._templates[part]

    def text_styles(self, part: str, shape) -> tuple:
        _, ph = _nv(shape)
        layout = self.rel(part, "slideLayout")
        master = self.rel(layout, "slideMaster") if layout else None
        styles = []
        category = "otherStyle"
        if ph is not None:
            kind, idx = _placeholder_key(ph)
            for name in (layout, master):
                root = self.template(name)
                tree = root.find(P + "cSld/" + P + "spTree") if root is not None else None
                style_by_index = style_by_kind = None
                for other in tree.findall(P + "sp") if tree is not None else []:
                    _, other_ph = _nv(other)
                    if other_ph is None:
                        continue
                    other_kind, other_idx = _placeholder_key(other_ph)
                    if idx is not None and idx == other_idx:
                        style_by_index = other.find(P + "txBody/" + A + "lstStyle")
                        # Even a placeholder with no local style overrides the kind match.
                        style_by_kind = None
                        break
                    if (idx is None or name == master) and (
                        kind == other_kind or (kind in TITLE_TYPES and other_kind in TITLE_TYPES)
                    ) and style_by_kind is None:
                        style_by_kind = other.find(P + "txBody/" + A + "lstStyle")
                style = style_by_index if style_by_index is not None else style_by_kind
                if style is not None:
                    styles.append(style)
            if kind in TITLE_TYPES:
                category = "titleStyle"
            elif kind in ("body", "obj"):
                category = "bodyStyle"
        root = self.template(master)
        if root is not None:
            styles.append(root.find(P + "txStyles/" + P + category))
        styles.append(self.default_style)
        return tuple(style for style in styles if style is not None)

    # -- placeholder positions, inherited from the layout and the master ---------------
    def _boxes(self, part: str | None) -> dict:
        """{(type, idx): box, (type, None): box} for a layout's or master's placeholders."""
        if not part:
            return {}
        if part not in self._layout_boxes:
            boxes: dict = {}
            root = self.template(part)
            tree = root.find(P + "cSld/" + P + "spTree") if root is not None else None
            for sp in tree.iter(P + "sp") if tree is not None else []:
                _, ph = _nv(sp)
                box = _xfrm(sp)
                if ph is None or box is None:
                    continue
                kind, idx = _placeholder_key(ph)
                boxes.setdefault((kind, idx), box)
                boxes.setdefault((kind, None), box)
                if idx is not None:
                    boxes.setdefault((None, idx), box)
            self._layout_boxes[part] = boxes
        return self._layout_boxes[part]

    def inherited_box(self, slide_part: str, ph) -> tuple | None:
        kind, idx = _placeholder_key(ph)
        layout = self.rel(slide_part, "slideLayout")
        master = self.rel(layout, "slideMaster") if layout else None
        for boxes in (self._boxes(layout), self._boxes(master)):
            for key in ((kind, idx), (None, idx), (kind, None)):
                if key in boxes and (key[0] is not None or key[1] is not None):
                    return boxes[key]
            if kind in TITLE_TYPES:
                for other in TITLE_TYPES:
                    if (other, None) in boxes:
                        return boxes[(other, None)]
        return None

    # -- one slide -------------------------------------------------------------------------
    def items(self, slide_part: str, tree, transform: Affine | None = None, depth: int = 0) -> list[_Item]:
        out: list[_Item] = []
        for child in _shape_children(tree):
            out.append(self._item(slide_part, child, transform, depth))
        return out

    def _item(self, slide_part: str, child, transform: Affine | None, depth: int) -> _Item:
        tag = child.tag
        _, ph = _nv(child)
        box = _xfrm(child)
        if box is None and ph is not None:
            box = self.inherited_box(slide_part, ph)
        box = _apply(transform, box)
        placeholder = _placeholder_key(ph)[0] if ph is not None else None
        if tag == P + "grpSp":
            item = _Item(child, box, "grp")
            if depth + 1 < MAX_GROUP_DEPTH:
                item.children = self.items(slide_part, child, _group_transform(child, transform), depth + 1)
            else:
                item.children = self._flat(slide_part, child, _group_transform(child, transform))
            return item
        if tag == P + "graphicFrame":
            data = child.find(A + "graphic/" + A + "graphicData")
            uri = data.get("uri", "") if data is not None else ""
            kind = "table" if uri.endswith(_URI_TABLE) else "chart" if uri.endswith(_URI_CHART) else "diagram" if uri.endswith(_URI_DIAGRAM) else "other"
            return _Item(child, box, kind)
        if tag == P + "pic":
            return _Item(child, box, "pic")
        return _Item(child, box, "sp", placeholder=placeholder)

    def _flat(self, slide_part: str, group, transform: Affine | None) -> list[_Item]:
        """Every shape under a group too deep to keep as structure, in document order, without
        recursion: positioned with the last transform kept, and flagged."""
        out: list[_Item] = []
        stack = [iter(_shape_children(group))]
        while stack:
            child = next(stack[-1], None)
            if child is None:
                stack.pop()
                continue
            if child.tag == P + "grpSp":
                stack.append(iter(_shape_children(child)))
                continue
            item = self._item(slide_part, child, transform, MAX_GROUP_DEPTH)
            item.flattened = True
            out.append(item)
        return out


_SHAPES = (P + "sp", P + "grpSp", P + "graphicFrame", P + "pic", P + "cxnSp")
_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"


def _shape_children(tree) -> list:
    """A shape tree's shapes, with markup-compatibility choices resolved (Choice, else Fallback),
    without recursion however deep the choices nest."""
    out = []
    stack = [iter(tree)]
    while stack:
        child = next(stack[-1], None)
        if child is None:
            stack.pop()
            continue
        if child.tag in _SHAPES:
            out.append(child)
        elif child.tag == _MC + "AlternateContent":
            chosen = child.find(_MC + "Choice")
            chosen = chosen if chosen is not None else child.find(_MC + "Fallback")
            if chosen is not None:
                stack.append(iter(chosen))
    return out


def _group_transform(group, outer: Affine | None) -> Affine | None:
    xfrm = group.find(P + "grpSpPr/" + A + "xfrm")
    if xfrm is None:
        return outer
    off, ext, ch_off, ch_ext = (xfrm.find(A + n) for n in ("off", "ext", "chOff", "chExt"))
    if None in (off, ext, ch_off, ch_ext):
        return outer
    ox, oy, cx, cy = _num(off.get("x")), _num(off.get("y")), _num(ext.get("cx")), _num(ext.get("cy"))
    chx, chy = _num(ch_off.get("x")), _num(ch_off.get("y"))
    chcx, chcy = _num(ch_ext.get("cx")) or 1.0, _num(ch_ext.get("cy")) or 1.0
    sx, sy = cx / chcx, cy / chcy
    local = (sx, sy, ox - chx * sx, oy - chy * sy)
    if outer is None:
        return local
    osx, osy, otx, oty = outer
    return (osx * local[0], osy * local[1], osx * local[2] + otx, osy * local[3] + oty)


def reading_order(items: list[_Item], rtl: bool) -> list[_Item]:
    """Titles first; then rows top to bottom, each right to left in an RTL deck."""
    titles = [i for i in items if i.placeholder in TITLE_TYPES]
    placed = [i for i in items if i.box is not None and i not in titles]
    unplaced = [i for i in items if i.box is None and i not in titles]
    placed.sort(key=lambda i: (i.box[1], i.box[3]))
    rows: list[list[_Item]] = []
    for item in placed:
        if rows:
            row = rows[-1]
            top, bottom = min(i.box[1] for i in row), max(i.box[3] for i in row)
            overlap = min(bottom, item.box[3]) - max(top, item.box[1])
            smaller = min(bottom - top, item.box[3] - item.box[1]) or 1
            if overlap >= ROW_OVERLAP * smaller:
                row.append(item)
                continue
        rows.append([item])
    ordered = list(titles)
    for row in rows:
        across = sorted(row, key=lambda i: -i.box[2] if rtl else i.box[0])
        ordered.extend(_stacked_text(across))
    return ordered + unplaced


def _stacked_text(row: list[_Item]) -> list[_Item]:
    """A tall picture can put separate lines into the same row.

    Keep the horizontal order between columns. Within an uninterrupted
    stack of text boxes sharing a column, read from the top down.
    """
    if len(row) < 2 or len(row) > 256:
        return row
    result = []
    stack: list[_Item] = []
    for item in row:
        if not _stack_candidate(item):
            result.extend(sorted(stack, key=lambda i: i.box[1]))
            stack.clear()
            result.append(item)
            continue
        if any(_ranges_overlap(other.box, item.box, 1) > 0
               or _ranges_overlap(other.box, item.box, 0) < COLUMN_OVERLAP * max(
                   other.box[2] - other.box[0], item.box[2] - item.box[0]
               ) for other in stack):
            result.extend(sorted(stack, key=lambda i: i.box[1]))
            stack.clear()
        stack.append(item)
    result.extend(sorted(stack, key=lambda i: i.box[1]))
    return result


def _stack_candidate(item: _Item) -> bool:
    if item.element is None or item.kind != "sp" or item.placeholder in FOOTER_TYPES or not _positive_box(item):
        return False
    visual, _ = _nv(item.element)
    transform = item.element.find(P + "spPr/" + A + "xfrm")
    body = item.element.find(P + "txBody")
    return ((visual is None or visual.get("hidden") not in ("1", "true"))
            and (transform is None or transform.get("rot", "0") == "0")
            and body is not None and any((t.text or "").strip() for t in body.iter(A + "t")))


def _positive_box(item: _Item) -> bool:
    if item.box is None:
        return False
    x0, y0, x1, y1 = item.box
    return all(math.isfinite(v) for v in item.box) and x0 < x1 and y0 < y1


def _native_text_box(item: _Item) -> bool:
    if item.kind != "sp" or item.placeholder is not None:
        return False
    spec = item.element.find(P + "nvSpPr/" + P + "cNvSpPr")
    if spec is None or spec.get("txBox") not in ("1", "true"):
        return False
    visual, _ = _nv(item.element)
    transform = item.element.find(P + "spPr/" + A + "xfrm")
    text = item.element.find(P + "txBody")
    return ((visual is None or visual.get("hidden") not in ("1", "true"))
            and (transform is not None and transform.get("rot", "0") == "0")
            and (text is not None and any((node.text or "").strip() for node in text.iter(A + "t"))))


def _ranges_overlap(a, b, axis: int) -> float:
    return min(a[axis + 2], b[axis + 2]) - max(a[axis], b[axis])


def _single_column(ordered: list[_Item]) -> list[_Item]:
    """Undo a backdrop joining the text of an entire column into one row.

    Require a common horizontal strip, and distinct rows even for a narrow
    label above a wider paragraph. Keep groups intact and pictures in place.
    """
    if not 2 <= len(ordered) <= 256:
        return ordered
    slots = []
    for index, item in enumerate(ordered):
        if item.kind == "pic" or item.placeholder in TITLE_TYPES + FOOTER_TYPES:
            continue
        if item.kind not in ("sp", "grp") or item.flattened:
            return ordered
        if not any((t.text or "").strip() for t in item.element.iter(A + "t")):
            continue
        visual, _ = _nv(item.element)
        props = "grpSpPr" if item.kind == "grp" else "spPr"
        transform = item.element.find(P + props + "/" + A + "xfrm")
        if (not _positive_box(item) or (visual is not None and visual.get("hidden") in ("1", "true"))
                or (transform is not None and transform.get("rot", "0") != "0")):
            return ordered
        slots.append(index)
    if len(slots) < 2:
        return ordered
    column = sorted((ordered[i] for i in slots), key=lambda item: item.box[1])
    if max(item.box[0] for item in column) >= min(item.box[2] for item in column):
        return ordered
    for upper, lower in zip(column, column[1:]):
        a, b = upper.box, lower.box
        if (_ranges_overlap(a, b, 1) >= ROW_OVERLAP * min(a[3] - a[1], b[3] - b[1])
                or _ranges_overlap(a, b, 0) * 3 < min(a[2] - a[0], b[2] - b[0])):
            return ordered
    for i, item in zip(slots, column):
        ordered[i] = item
    return ordered


def _detached_text_boxes(items: list[_Item]) -> set[int]:
    """Find native text boxes that occupy distinct horizontal slots on one row."""
    if len(items) > 256:
        return set()
    placed = [item for item in items if _positive_box(item)]
    boxes = [
        item for item in placed if _native_text_box(item) and not any(
            other is not item and _ranges_overlap(item.box, other.box, 0) > 0
            and _ranges_overlap(item.box, other.box, 1) > 0 for other in placed
        )
    ]
    return {
        id(item) for item in boxes if any(
            other is not item and _ranges_overlap(item.box, other.box, 0) < 0
            and _ranges_overlap(item.box, other.box, 1) >= ROW_OVERLAP * min(
                item.box[3] - item.box[1], other.box[3] - other.box[1]
            )
            for other in boxes
        )
    }


@dataclass
class _Para:
    body: OfficeText
    level: int
    rtl: bool | None
    sizes: tuple[float, ...]
    bullet: tuple | None  # ("char", "•", a letter of a symbol font) / ("auto", scheme, start) / None


_SYMBOL_FONT = re.compile(r"(?:wingdings|webdings)", re.I)  # letters and marks stand for drawn signs in these
_NUMBER_UNSET = "‹#›"  # what a slide-number field holds until PowerPoint has filled it in


def _bullet(props) -> tuple | None:
    for prop in props:
        if prop.find(A + "buNone") is not None:
            break
        auto = prop.find(A + "buAutoNum")
        if auto is not None:
            start = auto.get("startAt", "1")
            return ("auto", auto.get("type", "arabicPeriod"), int(start) if start.isdigit() else 1)
        char = prop.find(A + "buChar")
        if char is not None:
            sign = char.get("char", "•")
            font = next((el for prop in props for el in prop if el.tag in (A + "buFont", A + "buFontTx")), None)
            symbol = len(sign) == 1 and "!" <= sign <= "\xff" and font is not None and _SYMBOL_FONT.match(font.get("typeface") or "") is not None
            return ("char", sign, symbol)
        if prop.find(A + "buBlip") is not None:
            return ("char", "•", False)
    return None


def _paragraphs(body, inherited_styles=(), slide_number: int | None = None):
    local_style = body.find(A + "lstStyle")
    styles = (local_style, *inherited_styles) if local_style is not None else inherited_styles
    for p in body.findall(A + "p"):
        ppr = p.find(A + "pPr")
        level = int(ppr.get("lvl", "0")) if ppr is not None and (ppr.get("lvl") or "0").isdigit() else 0
        props = [ppr] if ppr is not None else []
        for style in styles:
            props.extend(prop for tag in (f"lvl{level + 1}pPr", "defPPr")
                         if (prop := style.find(A + tag)) is not None)
        rtl = next((prop.get("rtl").lower() in ("1", "true") for prop in props if "rtl" in prop.attrib), None)
        default_rtl = next((el for prop in props if (el := prop.find(A + "defRPr/" + A + "rtl")) is not None), None)
        default_size = next((r.get("sz") for prop in props if (r := prop.find(A + "defRPr")) is not None and r.get("sz")), None)
        sizes = []
        text = OfficeText()
        for child in p:
            if child.tag in (A + "r", A + "fld"):
                value = child.findtext(A + "t") or ""
                if value == _NUMBER_UNSET and slide_number is not None and child.tag == A + "fld" and child.get("type") == "slidenum":
                    value = str(slide_number)  # as every slide shows it
                if value.strip():
                    run = child.find(A + "rPr")
                    sizes.append(_num(run.get("sz", default_size) if run is not None else default_size))
                run_rtl = child.find(A + "rPr/" + A + "rtl")
                run_rtl = default_rtl if run_rtl is None else run_rtl
                if run_rtl is not None and value:
                    direction = "ltr" if run_rtl.get("val", "1") in ("0", "false", "off") else "rtl"
                    text.bidi_runs.append({"start": text.length, "end": text.length + len(value), "direction": direction, "kind": "run"})
                text.append(value)
            elif child.tag == A + "br":
                text.append("\n")
        yield _Para(text, level, rtl, tuple(sizes), _bullet(props))


class _SlideReader:
    def __init__(self, deck: _Deck, number: int, part: str, rtl: bool) -> None:
        self.deck = deck
        self.doc = deck.doc
        self.number = number
        self.part = part
        self.rtl = rtl
        self.shapes: list[tuple[_Item, Block, tuple[float, ...]]] = []
        self.fonts: dict[int, tuple[float, ...]] = {}
        self.hidden = False
        self.missing = False
        self.part_rels = {rid: target for rid, _, target in deck.pkg.rels(part)}

    def direction(self, text: str, rtl: bool | None) -> str | None:
        if rtl is not None:
            return "rtl" if rtl else "ltr"
        strong = _STRONG.search(text)
        if strong is None:
            return None
        return "rtl" if _RTL_CHAR.match(strong.group()) else "ltr"

    def text_blocks(self, body, role: str, *, heading: bool = False, flags=(), styles=()) -> list[Block]:
        out = []
        counters: dict[int, int] = {}
        for para in _paragraphs(body, styles, self.deck.first_number + self.number - 1):
            text = para.body.text
            label = None
            extra = list(flags)
            block_repairs: list[dict] = []
            if para.bullet and para.bullet[0] == "auto":
                _, scheme, start = para.bullet
                counters[para.level] = counters.get(para.level, start - 1) + 1
                for deeper in [k for k in counters if k > para.level]:
                    del counters[deeper]
                render, before, after = _AUTONUM.get(scheme, (str, "", "."))
                if scheme not in _AUTONUM:
                    extra.append(f"numbering_format_unsupported:{scheme}")
                label = f"{before}{render(counters[para.level])}{after}"
            else:
                for level in [k for k in counters if k >= para.level]:
                    del counters[level]
                if para.bullet and para.bullet[0] == "char":
                    label = para.bullet[1]
                    if self.deck.repairs_on:
                        # A sign of a symbol font has a private-use code too, 0xF000 above its letter.
                        label, changes = repairs.symbol_font_bullet(chr(0xF000 + ord(label)) if para.bullet[2] else label)
                        if changes:
                            block_repairs += repairs.record(repairs.SYMBOL_FONT_BULLET, changes)
                            extra.append("bullet_symbol_mapped")
            if not text.strip():
                continue
            if self.deck.repairs_on:
                block_repairs += para.body.remove_direction_marks()
                text = para.body.text
            kind = "heading" if heading else ("list_item" if label else "text")
            out.append(
                Block(
                    kind=kind,
                    text=text,
                    role=role,
                    source="office_xml",
                    tool=TOOL,
                    level=1 if heading else (para.level if label and para.level else None),
                    label=None if heading else label,
                    direction=self.direction(text, para.rtl),
                    bidi_runs=para.body.bidi_runs or None,
                    slide=self.number,
                    repairs=block_repairs,
                    flags=extra,
                )
            )
            if role == "body":
                self.fonts[id(out[-1])] = para.sizes
        # A short, unbulleted introduction can sit between a numbered
        # parent and its bullets. Only link neighbours in the same shape.
        for parent, intro, child in zip(out, out[1:], out[2:]):
            if (parent.kind == child.kind == "list_item" and intro.kind == "text"
                    and (child.level or 0) > (parent.level or 0)
                    and intro.text.rstrip().endswith(":") and len(intro.text.split()) <= 5):
                intro._pptx_list_intro = True
        return out

    def title(self) -> Block | None:
        """A single, larger text box above all other text. Compare sizes in
        hundredths of a point, positions in slide coordinates (EMU)."""
        if self.hidden or len(self.shapes) < 2:
            return None
        item, title, sizes = self.shapes[0]
        if (not _positive_box(item) or item.placeholder is not None or title.kind != "text"
                or any("hidden_shape" in b.flags or b.role != "body" for _, b, _ in self.shapes)):
            return None
        x, y, right, bottom = item.box
        w, h = self.deck.size
        if not (0 <= x < right <= w * 12700 and 0 <= y < h * 12700 * .25 and bottom < h * 12700 * .42):
            return None
        transform = item.element.find(P + "spPr/" + A + "xfrm")
        props = item.element.find(P + "txBody/" + A + "bodyPr")
        if (transform is None or transform.get("rot", "0") != "0"
                or (props is not None and (props.get("vert", "horz") != "horz" or props.get("rot", "0") != "0"))):
            return None
        size = min(sizes, default=0)
        if not math.isfinite(size) or size <= 0:
            return None
        words = 0
        for other, body, fonts in self.shapes[1:]:
            if (not _positive_box(other) or other.box[1] < bottom + .25 * size * 127 or not fonts
                    or not all(0 < font <= size / 1.17 for font in fonts)):
                return None
            words += len(body.text.split())
        return title if words >= 4 else None

    def read(self) -> list[Block]:
        root = self.deck.xml(self.part)
        if root is None:
            self.missing = True
            self.doc.unread.append(Unread(scope="block", reason="slide_missing", detail=f"slide {self.number}: its part is missing"))
            return []
        hidden = (root.get("show") or "1").lower() in ("0", "false")
        self.hidden = hidden
        if hidden and not self.doc._pptx_hidden_slides:
            self.doc.unread.append(Unread(scope="block", reason="hidden_slide_not_read",
                                          detail=f"slide {self.number}: hidden in the presentation (read it with pptx_hidden_slides)"))
            return []
        tree = root.find(P + "cSld/" + P + "spTree")
        items = self.deck.items(self.part, tree) if tree is not None else []
        visible = []
        for item in items:
            if office_switches.SLIDE_VISIBILITY and self._parked_title(item):
                self.doc.unread.append(Unread(scope="block", reason="off_slide_title",
                                              detail=f"slide {self.number}: title above the slide in its layout"))
            else:
                visible.append(item)
        blocks = self.items(visible, detect_text_boxes=self.doc._pptx_text_boxes)
        blocks += self.notes()
        for block in blocks:
            if hidden:
                block.flags.append("hidden_slide")
        return blocks

    def items(self, items: list[_Item], *, detect_text_boxes: bool = False) -> list[Block]:
        out: list[Block] = []
        boxes = _detached_text_boxes(items) if detect_text_boxes else set()
        ordered = reading_order(items, self.rtl)
        if office_switches.SLIDE_VISIBILITY:
            ordered = _single_column(ordered)
        for item in ordered:
            c_nv, _ = _nv(item.element)
            hidden = c_nv is not None and (c_nv.get("hidden") or "").lower() in ("1", "true")
            before = len(out)
            if item.flattened:
                self.doc.flags.append("group_depth_flattened")
            if item.kind == "grp":
                out += self.items(item.children)
            elif item.kind == "sp":
                body = item.element.find(P + "txBody")
                if body is not None:
                    role = "footer" if item.placeholder in FOOTER_TYPES else "body"
                    if id(item) in boxes:
                        role = "textbox"
                    out += self.text_blocks(
                        body, role, heading=item.placeholder in TITLE_TYPES,
                        styles=self.deck.text_styles(self.part, item.element),
                    )
            elif item.kind == "table":
                table = self.table(item.element)
                if table is not None:
                    out.append(table)
            elif item.kind == "pic":
                out += self.picture(item.element)
            elif item.kind == "diagram":
                out += self.diagram(item.element)
            elif item.kind == "chart":
                out += self.chart(item.element)
            else:
                self.doc.unread.append(Unread(scope="block", reason="embedded_content_not_read", detail=f"slide {self.number}: an embedded object (OLE or media)"))
            for block in out[before:]:
                if item.kind == "sp" and block.role != "footer":
                    self.shapes.append((item, block, self.fonts.pop(id(block), ())))
                if hidden:
                    block.flags.append("hidden_shape")
                if item.flattened:
                    block.flags.append("group_depth_flattened")
        return out

    def _parked_title(self, item: _Item) -> bool:
        """An inherited navigation title at least a box height above the canvas."""
        if item.placeholder not in TITLE_TYPES or not _positive_box(item):
            return False
        _, top, _, bottom = item.box
        if bottom > -(bottom - top) or item.element.find(P + "spPr/" + A + "xfrm") is not None:
            return False
        visual, ph = _nv(item.element)
        if visual is not None and visual.get("hidden") in ("1", "true"):
            return False
        body = item.element.find(P + "txBody")
        if body is None or not any((t.text or "").strip() for t in body.iter(A + "t")):
            return False
        if len(body.findall(A + "p")) != 1 or body.find(".//" + A + "br") is not None:
            return False
        layout = self.deck.template(self.deck.rel(self.part, "slideLayout"))
        tree = layout.find(P + "cSld/" + P + "spTree") if layout is not None else None
        for sp in tree.findall(P + "sp") if tree is not None else []:
            _, other = _nv(sp)
            if other is not None and _placeholder_key(other) == _placeholder_key(ph) and _xfrm(sp) == item.box:
                transform = sp.find(P + "spPr/" + A + "xfrm")
                return transform is not None and transform.get("rot", "0") == "0"
        return False

    def table(self, frame) -> Block | None:
        tbl = frame.find(A + "graphic/" + A + "graphicData/" + A + "tbl")
        if tbl is None:
            return None
        tblpr = tbl.find(A + "tblPr")
        rtl = tblpr is not None and (tblpr.get("rtl") or "").lower() in ("1", "true")
        rows: list[list[Cell]] = []
        table_repairs: Counter = Counter()
        trs = tbl.findall(A + "tr")
        for r, tr in enumerate(trs):
            row: list[Cell] = []
            for tc in tr.findall(A + "tc"):
                if (tc.get("hMerge") or "").lower() in ("1", "true"):
                    continue  # covered by the gridSpan to its left
                body = tc.find(A + "txBody")
                cell_text = OfficeText()
                for block in self.text_blocks(body, "body") if body is not None else ():
                    for entry in block.repairs:
                        table_repairs[(entry["rule"], entry["from"], entry["to"])] += entry["count"]
                    cell_text.append_paragraph(block)
                text = cell_text.text
                cell_flags: list[str] = []
                colspan = cap_span(int(tc.get("gridSpan", "1")) if (tc.get("gridSpan") or "1").isdigit() else 1, cell_flags)
                if (tc.get("vMerge") or "").lower() in ("1", "true"):
                    row.append(Cell("", colspan=colspan, flags=["merged_above"] + (["merged_cell_has_text"] if text.strip() else []) + cell_flags))
                    continue
                rowspan = cap_span(int(tc.get("rowSpan", "1")) if (tc.get("rowSpan") or "1").isdigit() else 1, cell_flags)
                rowspan = min(rowspan, len(trs) - r)  # never beyond the table's last row
                row.append(Cell(text, colspan=colspan, rowspan=rowspan, flags=cell_flags,
                                bidi_runs=cell_text.bidi_runs or None, list_label_spans=cell_text.list_label_spans or None))
            rows.append(row)
        if not any(c.text.strip() for row in rows for c in row):
            return None
        return Block(
            kind="table",
            cells=rows,
            source="office_xml",
            tool=TOOL,
            direction="rtl" if rtl else "ltr",
            slide=self.number,
            repairs=[{"rule": r, "from": a, "to": b, "count": n} for (r, a, b), n in sorted(table_repairs.items())],
            flags=["table_ltr_layout"] if not rtl and any(_HEBREW.search(c.text) for row in rows for c in row) else [],
        )

    def chart(self, frame) -> list[Block]:
        ref = frame.find(A + "graphic/" + A + "graphicData/" + CH + "chart")
        target = self.part_rels.get(ref.get(R + "id", "")) if ref is not None else None
        root = self.deck.xml(target) if target else None
        data = read_chart(root) if root is not None else None
        if data is None or not (data.titles or data.series):
            self.doc.unread.append(Unread(scope="block", reason="chart_not_read", detail=f"slide {self.number}"))
            return []
        out = [Block(kind="text", text=title, role="body", source="office_xml", tool=TOOL, slide=self.number, flags=["from_chart"]) for title in data.titles]
        width = len(data.series)
        if width and any(v for _, values in data.series for v in values):
            rows = [[Cell("")] + [Cell(name) for name, _ in data.series]] if any(name for name, _ in data.series) else []
            count = max(len(data.categories), *(len(values) for _, values in data.series))
            for i in range(count):
                label = data.categories[i] if i < len(data.categories) else ""
                rows.append([Cell(label)] + [Cell(values[i] if i < len(values) else "") for _, values in data.series])
            out.append(Block(kind="table", cells=rows, source="office_xml", tool=TOOL, direction="ltr", slide=self.number, flags=["from_chart"]))
        return out

    def picture(self, pic) -> list[Block]:
        blip = pic.find(P + "blipFill/" + A + "blip")
        rid = blip.get(R + "embed") if blip is not None else None
        target = self.part_rels.get(rid or "")
        data = self.deck.pkg.read(target) if target else None
        if data is None:
            self.doc.unread.append(Unread(scope="block", reason="image_not_read", detail=f"slide {self.number}: a picture without a readable part (linked or missing)"))
            return [Block(kind="figure", source="office_xml", tool=TOOL, slide=self.number, flags=["image_not_read"])]
        crop = _picture_crop(pic.find(P + "blipFill/" + A + "srcRect")) if office_switches.SLIDE_VISIBILITY else None
        blocks = image_blocks(self.doc, data, "body", None, source="office_xml", tool=TOOL, crop=crop)
        for block in blocks:
            block.slide = self.number
        return blocks

    def diagram(self, frame) -> list[Block]:
        ids = frame.find(A + "graphic/" + A + "graphicData/" + DGM + "relIds")
        target = self.part_rels.get(ids.get(R + "dm", "")) if ids is not None else None
        root = self.deck.xml(target) if target else None
        if root is None:
            self.doc.unread.append(Unread(scope="block", reason="smartart_not_read", detail=f"slide {self.number}: its data part is missing"))
            return []
        out = []
        for point in root.iter(DGM + "pt"):
            if point.get("type", "node") in ("pres", "doc"):
                continue  # layout and document points carry no text; node, connector (sibTrans, parTrans) and assistant points can
            body = point.find(DGM + "t")
            if body is not None:
                out += self.text_blocks(body, "body", flags=["from_smartart"])
        return out

    def notes(self) -> list[Block]:
        part = self.deck.rel(self.part, "notesSlide")
        root = self.deck.xml(part)
        if root is None:
            return []
        out = []
        tree = root.find(P + "cSld/" + P + "spTree")
        for sp in tree.iter(P + "sp") if tree is not None else []:
            _, ph = _nv(sp)
            if ph is None or ph.get("type", "body") != "body":
                continue  # the slide image, the slide number and the header and footer of the notes page
            body = sp.find(P + "txBody")
            if body is not None:
                out += self.text_blocks(body, "notes")
        return out


def _deck_is_rtl(deck: _Deck) -> bool:
    """The presentation's rtl attribute, else most paragraphs: rtl="1", or Hebrew without a setting."""
    if deck.rtl_attr:
        return True
    votes = Counter()
    for part in deck.slides[:50]:
        root = deck.xml(part)
        if root is None:
            continue
        for p in root.iter(A + "p"):
            ppr = p.find(A + "pPr")
            text = "".join(t.text or "" for t in p.iter(A + "t"))
            if ppr is not None and ppr.get("rtl") is not None:
                votes[ppr.get("rtl").lower() in ("1", "true")] += 1
            elif text.strip():
                strong = _STRONG.search(text)
                if strong:
                    votes[bool(_RTL_CHAR.match(strong.group()))] += 1
    return votes[True] > votes[False]


def _slide_page(deck: _Deck, index: int, reader: _SlideReader, blocks: list[Block]) -> Page:
    """The slide's entry in the page inventory, blank and unread slides included."""
    width, height = deck.size
    flags = ["hidden_slide"] if reader.hidden else []
    if reader.missing:
        return Page(index, width, height, "empty", "none", {}, {"chars_total": 0, "chars_read": 0, "status": "unread"}, flags + ["slide_missing"])
    if reader.hidden and not deck.doc._pptx_hidden_slides:
        return Page(index, width, height, "empty", "none", {}, {"chars_total": 0, "chars_read": 0, "status": "unread"}, flags)
    chars = 0
    for block in blocks:
        if block.role == "notes":
            continue
        texts = [cell.text for row in block.cells for cell in row] if block.kind == "table" else [block.text]
        chars += sum(len("".join(text.split())) for text in texts)
    if not blocks:
        return Page(index, width, height, "empty", "office_xml", {}, {"chars_total": 0, "chars_read": 0, "status": "nothing_to_read"}, flags)
    return Page(index, width, height, "T1", "office_xml", {}, {"chars_total": chars, "chars_read": chars, "status": "read"}, flags)


def read_pptx(body: bytes, doc: Document) -> None:
    """Fill ``doc`` with the slides of a PPTX presentation."""
    doc.components["defusedxml"] = defusedxml.__version__
    try:
        deck = _Deck(body, doc)
        rtl = _deck_is_rtl(deck)
        doc._rtl = rtl
        count = page_limit(doc, len(deck.slides))
        doc.page_count = len(deck.slides)
        blocks: list[Block] = []
        pages: list[Page] = []
        titles = []
        for number, part in enumerate(deck.slides[:count], 1):
            reader = _SlideReader(deck, number, part, rtl)
            slide_blocks = reader.read()
            if (title := reader.title()) is not None:
                titles.append(title)
            blocks += slide_blocks
            pages.append(_slide_page(deck, number - 1, reader, slide_blocks))
    except (zipfile.BadZipFile, DocxError, PptxError, ElementTree.ParseError, defusedxml.DefusedXmlException) as exc:
        doc.unread.append(Unread(scope="document", reason="pptx_unreadable", detail=f"{type(exc).__name__}: {exc}"[:300]))
        doc.flags.append("not_read")
        return
    mark_titles(blocks, titles)
    doc.pages.extend(pages)
    doc.blocks.extend(blocks)
    doc.flags.append("deck_rtl" if rtl else "deck_ltr")
    if any("hidden_slide" in b.flags for b in blocks):
        doc.flags.append("hidden_slides_read")
    if any(u.reason == "hidden_slide_not_read" for u in doc.unread):
        doc.flags.append("hidden_slides_not_read")
    if not any(b.role == "body" for b in blocks):
        doc.flags.append("no_text")
