"""The DOCX route: our own reading of WordprocessingML, with numbering rendered.

A volunteer's Word-based pipeline served as the specification for what to keep: marking
headings, deleting hidden text, marking line breaks in cells, and removing invisible text.
This module does the same without Word: headings from outline levels, TOC lines not
taken as headings, hidden text dropped, white text without a background dropped, and
line breaks in table cells kept.
"""

from __future__ import annotations

from heocr import office_switches

import io
from collections import Counter
from hashlib import sha256
import posixpath
import re
import zipfile
from dataclasses import dataclass, field

import defusedxml
from defusedxml import ElementTree

from heocr import repairs
from heocr.contract import BidiRun, Block, Cell, Document, NoteReference, Page, Unread, cap_span, time_limit_reached, time_up
from heocr.docx.numbering import W, Numbering
from heocr.ocr import OcrUnavailable, block_ocr, engine_for, unavailable_reason
from heocr.ocr.regions import MAX_RENDER_PIXELS, MIN_REGION_PX, REGION_MIN_CONFIDENCE, RENDER_DPI, has_ink, short_for_ink, text_marks
from heocr.docx.styles import Styles, toggle
from heocr.docx.titles import mark_titles
from heocr.docx.fields import cached_fields
from heocr.office_text import OfficeText

TOOL = "heocr.docx"
MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
PKG_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"
STRICT_W = b"http://purl.oclc.org/ooxml/wordprocessingml/main"
TRANSITIONAL_W = b"http://schemas.openxmlformats.org/wordprocessingml/2006/main"
REL_TYPE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/"
STRICT_REL = "http://purl.oclc.org/ooxml/officeDocument/relationships/"

MAX_MEMBERS = 10_000
MAX_PART_BYTES = 256 * 1024**2
MAX_EXPANDED_BYTES = 1024**3

_LETTER = re.compile(r"[^\W\d_]")
_BLIP = "{http://schemas.openxmlformats.org/drawingml/2006/main}blip"
_IMAGEDATA = "{urn:schemas-microsoft-com:vml}imagedata"
_TEXTBOX = W + "txbxContent"
_DML = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_WPS = "{http://schemas.microsoft.com/office/word/2010/wordprocessingShape}"


class DocxError(ValueError):
    pass


_Crop = tuple[float, float, float, float]


def _crop_fraction(value: str, vml: bool) -> float:
    value = value.strip()
    if value.endswith("%"):
        return float(value[:-1]) / 100
    if vml:
        return int(value[:-1]) / 65536 if value.endswith("f") else float(value)
    return int(value) / 100000


def _picture_crop(element, *, vml=False) -> _Crop | None:
    """Insets on this drawing, independent of other uses of the same image."""
    if element is None:
        return None
    keys = ("cropleft", "croptop", "cropright", "cropbottom") if vml else ("l", "t", "r", "b")
    try:
        left, top, right, bottom = (_crop_fraction(element.get(key, "0"), vml) for key in keys)
    except (ValueError, OverflowError):
        return None
    # Negative insets extend the canvas. Only remove pixels inside the image.
    if not all(-1 <= x <= 1 for x in (left, top, right, bottom)):
        return None
    return max(0, left), max(0, top), max(0, right), max(0, bottom)


def _open_image(data: bytes, crop: _Crop | None = None):
    """(grey image on white, dpi, problem): the image Pillow can open, flattened and capped in size."""
    from PIL import Image, UnidentifiedImageError

    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError, ValueError):
        return None, 0, (
            "HeOCR could not open this embedded image. "
            "If you can see it in the document, save the image as a PNG and try that file."
        )
    dpi = image.info.get("dpi", (RENDER_DPI, RENDER_DPI))[0] or RENDER_DPI
    dpi = round(min(max(float(dpi), 70.0), 600.0))  # PNG stores pixels per metre: 200 dpi reads as 199.9
    if image.mode in ("RGBA", "LA", "P"):
        rgba = image.convert("RGBA")
        flat = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        flat.alpha_composite(rgba)
        image = flat
    image = image.convert("L")
    if crop and any(crop):
        left, top, right, bottom = crop
        w, h = image.size
        box = round(w * left), round(h * top), round(w * (1 - right)), round(h * (1 - bottom))
        if box[0] < box[2] and box[1] < box[3]:
            # Erase cropped pixels before resampling. Tight bounds alone can
            # split a word at the edge or change the segmentation of a line.
            visible = image.crop(box)
            image = Image.new("L", (w, h), 255)
            image.paste(visible, box[:2])
            # When a small inset occupies less than half of each axis,
            # give its lettering more pixels without exceeding the usual cap.
            if (2 * visible.width < w and 2 * visible.height < h
                    and max(visible.size) < 2 * RENDER_DPI and 4 * w * h <= MAX_RENDER_PIXELS):
                image = image.resize((2 * w, 2 * h), Image.Resampling.LANCZOS)
                dpi *= 2
    pixels = image.size[0] * image.size[1]
    if pixels > MAX_RENDER_PIXELS:
        factor = (MAX_RENDER_PIXELS / pixels) ** 0.5
        image = image.resize((max(1, int(image.size[0] * factor)), max(1, int(image.size[1] * factor))))
        dpi = max(1, round(dpi * factor))
    return image, dpi, None


def image_blocks(doc: Document, data: bytes, role: str, note_id: str | None, *, source: str, tool: str,
                 crop: _Crop | None = None) -> list[Block]:
    """An embedded image (DOCX, an HTML data URI) read by OCR, as text blocks; or a figure block recorded as unread."""

    def unread(reason: str, detail: str | None = None) -> list[Block]:
        doc.unread.append(Unread(scope="block", reason=reason, detail=detail))
        return [Block(kind="figure", role=role, source=source, tool=tool, note_id=note_id, flags=[reason])]

    # On slides a cropped screenshot can be mostly margins around a
    # quotation. Masking them can also lose the quotation. Use the original
    # line boxes, retaining the entire line whenever it touches the crop.
    clip = None
    if doc.format == "pptx":
        clip, crop = crop, None
    engine = engine_for(doc)
    if engine is None:
        return unread("image_not_read", unavailable_reason(doc))
    if time_up(doc):
        time_limit_reached(doc, "an embedded image not read", scope="block")
        return [Block(kind="figure", role=role, source=source, tool=tool, note_id=note_id, flags=["time_limit"])]
    image, dpi, problem = _open_image(data, crop)
    if image is None:
        return unread("image_format_not_supported", problem)
    if image.size[0] < MIN_REGION_PX or image.size[1] < MIN_REGION_PX:
        return unread("image_too_small")
    if not has_ink(image) and not text_marks(image):
        return unread("image_blank")
    try:
        result = engine.recognize(image, dpi=dpi)
    except OcrUnavailable as exc:
        return unread("ocr_failed", str(exc))
    if not result.lines:
        return unread("image_no_text_found")
    if result.mean_confidence is not None and result.mean_confidence < REGION_MIN_CONFIDENCE:
        return unread("image_ocr_low_confidence", f"mean confidence {result.mean_confidence}")
    short, share = short_for_ink(image, result)
    groups: list[list] = []
    for line in result.lines:
        if groups and groups[-1][-1].paragraph == line.paragraph:
            groups[-1].append(line)
        else:
            groups.append([line])
    visible = None
    if clip and any(clip):
        left, top, right, bottom = clip
        w, h = image.size
        x0, y0, x1, y1 = round(w * left), round(h * top), round(w * (1 - right)), round(h * (1 - bottom))
        if x0 < x1 and y0 < y1:
            visible = (x0, y0, x1, y1)
    blocks = []
    dropped = 0
    for group in groups:
        confidence = block_ocr(engine, group)["mean_confidence"]
        if confidence is not None and confidence < REGION_MIN_CONFIDENCE:
            dropped += 1
            continue
        if visible:
            group = [line for line in group if _touches_crop(line.bbox, visible)]
            if not group:
                continue
        text = "\n".join(line.text for line in group)
        blocks.append(
            Block(
                kind="text",
                text=text,
                role=role,
                source="ocr",
                tool=engine.version,
                note_id=note_id,
                direction="rtl",
                ocr={**block_ocr(engine, group), "dpi": dpi, "ink_outside_share": share},
                flags=["ocr_unverified", "from_embedded_image"] + (["ocr_short_for_ink"] if short else []),
            )
        )
    if dropped:
        doc.unread.append(
            Unread(scope="block", reason="image_ocr_low_confidence", detail=f"{dropped} of {len(groups)} paragraphs below confidence {REGION_MIN_CONFIDENCE:g}")
        )
    if not blocks:
        if not dropped:
            return unread("image_no_text_found")
        return [Block(kind="figure", role=role, source=source, tool=tool, note_id=note_id, flags=["image_ocr_low_confidence"])]
    return blocks


def _touches_crop(box, visible) -> bool:
    x, y, right, bottom = box
    x0, y0, x1, y1 = visible
    # A missing or degenerate OCR box is not evidence of invisible text.
    return not (x < right and y < bottom) or (x < x1 and right > x0 and y < y1 and bottom > y0)


class _Package:
    def __init__(self, body: bytes) -> None:
        self.zip = zipfile.ZipFile(io.BytesIO(body))
        infos = self.zip.infolist()
        if len(infos) > MAX_MEMBERS:
            raise DocxError(f"{len(infos)} ZIP members; the limit is {MAX_MEMBERS}")
        if sum(i.file_size for i in infos) > MAX_EXPANDED_BYTES:
            raise DocxError("expanded size above the limit")
        self.names = {i.filename: i for i in infos}

    def read(self, name: str) -> bytes | None:
        info = self.names.get(name)
        if info is None:
            return None
        if info.file_size > MAX_PART_BYTES:
            raise DocxError(f"part {name} is above the size limit")
        data = self.zip.read(info)
        return data.replace(STRICT_W, TRANSITIONAL_W)

    def rels(self, part: str) -> list[tuple[str, str, str]]:
        """(id, type, target part) for a part's relationships."""
        folder, base = posixpath.split(part)
        xml = self.read(posixpath.join(folder, "_rels", base + ".rels"))
        if not xml:
            return []
        out = []
        for rel in ElementTree.fromstring(xml).findall(PKG_REL + "Relationship"):
            if rel.get("TargetMode") == "External":
                continue
            target = rel.get("Target", "")
            resolved = target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join(folder, target))
            kind = rel.get("Type", "")
            if kind.startswith(STRICT_REL):
                kind = REL_TYPE + kind.removeprefix(STRICT_REL)
            out.append((rel.get("Id", ""), kind, resolved))
        return out


@dataclass
class _Paragraph(OfficeText):
    flags: list[str] = field(default_factory=list)
    visible_chars: int = 0
    hidden_chars: int = 0
    white_chars: int = 0
    figures: list[tuple[str | None, _Crop | None]] = field(default_factory=list)
    textboxes: list = field(default_factory=list)
    field_events: list[tuple[str, str]] | None = None


class _Reader:
    def __init__(self, pkg: _Package, doc: Document) -> None:
        self.pkg = pkg
        self.doc = doc
        main = next((t for _, typ, t in pkg.rels("") if typ.endswith("/officeDocument")), "word/document.xml")
        self.main = main
        self.rels = pkg.rels(main)
        # Relationship ids of the part being read: images resolve through them.
        self.part_rels = {rid: target for rid, _, target in self.rels}
        self.running: dict[tuple[str, str], str] = {}
        self.used_parts: set[str] = set()
        self.first_parts: set[str] = set()
        self.even_headers: bool | None = None
        self.styles = Styles.parse(self._part("styles"))
        self.numbering = Numbering.parse(self._part("numbering"))
        # The body page explicit breaks have reached (0-based). Natural flow is not
        # calculated, so this counts only the breaks the markup itself states.
        self.page = 0
        self.page_breaks = False
        self.title_paragraphs = {}

    def _part(self, rel_type: str) -> bytes | None:
        for _, typ, target in self.rels:
            if typ == REL_TYPE + rel_type:
                return self.pkg.read(target)
        return None

    # -- tree walking ---------------------------------------------------------
    def _children(self, element):
        """Children with markup-compatibility choices resolved (first Choice, never Fallback)."""
        for child in element:
            if child.tag == MC + "AlternateContent":
                choice = child.find(MC + "Choice")
                chosen = choice if choice is not None else child.find(MC + "Fallback")
                if chosen is not None:
                    yield from self._children(chosen)
            else:
                yield child

    def _wrapped(self, element, tag: str):
        """Children named ``tag`` in document order, also those wrapped in content
        controls (``sdt``/``sdtContent``) or ``customXml``: rows of a table, cells of a row."""
        for child in self._children(element):
            if child.tag == tag:
                yield child
            elif child.tag == W + "sdt":
                content = child.find(W + "sdtContent")
                if content is not None:
                    yield from self._wrapped(content, tag)
            elif child.tag == W + "customXml":
                yield from self._wrapped(child, tag)

    def blocks(self, container, role: str, note_id: str | None = None, shaded: bool = False, paged: bool = False) -> list[Block]:
        out: list[Block] = []
        for child in self._children(container):
            tag = child.tag
            if paged and tag == W + "sectPr":
                self._section(child)
            elif tag == W + "p":
                if paged:
                    section = child.find(W + "pPr/" + W + "sectPr")
                    if section is not None:
                        self._section(section)
                out.extend(self.paragraph(child, role, note_id, shaded, paged))
            elif tag == W + "tbl":
                out.append(self.table(child, role, note_id, paged))
            elif tag in (W + "sdt",):
                content = child.find(W + "sdtContent")
                if content is not None:
                    out.extend(self.blocks(content, role, note_id, shaded, paged))
            elif tag in (W + "customXml", W + "ins", W + "moveTo"):
                out.extend(self.blocks(child, role, note_id, shaded, paged))
            elif tag == W + "altChunk":
                self.doc.unread.append(Unread(scope="block", reason="docx_altchunk_not_read", detail="embedded foreign content (altChunk)"))
        return out

    # -- paragraphs -----------------------------------------------------------
    def _shaded(self, props) -> bool:
        if props is None:
            return False
        shd = props.find(W + "shd")
        if shd is not None and (shd.get(W + "fill") or "auto").upper() not in ("AUTO", "FFFFFF"):
            return True
        highlight = props.find(W + "highlight")
        return highlight is not None and highlight.get(W + "val", "none") != "none"

    def _runs(self, element, pstyle: str | None, para: _Paragraph, shaded: bool, fields: list[str]) -> None:
        for child in self._children(element):
            tag = child.tag
            if tag == W + "r":
                self._run(child, pstyle, para, shaded, fields)
            elif tag in (W + "dir", W + "bdo"):
                direction = child.get(W + "val", "ltr")
                if direction not in ("ltr", "rtl"):
                    self._runs(child, pstyle, para, shaded, fields)
                    continue
                kind = "embedding" if tag == W + "dir" else "override"
                start = para.length
                run: BidiRun = {"start": start, "end": start, "direction": direction, "kind": kind}
                index = len(para.bidi_runs)
                para.bidi_runs.append(run)
                self._runs(child, pstyle, para, shaded, fields)
                if para.length == start:
                    para.bidi_runs.pop(index)
                else:
                    run["end"] = para.length
            elif tag == W + "fldSimple" and para.field_events is not None:
                para.field_events.extend((("begin", ""), ("instruction", child.get(W + "instr", "")), ("separate", "")))
                self._runs(child, pstyle, para, shaded, fields)
                para.field_events.append(("end", ""))
            elif tag in (W + "hyperlink", W + "smartTag", W + "customXml", W + "ins", W + "moveTo", W + "fldSimple"):
                self._runs(child, pstyle, para, shaded, fields)
            elif tag == W + "sdt":
                content = child.find(W + "sdtContent")
                if content is not None:
                    self._runs(content, pstyle, para, shaded, fields)
            elif tag in (W + "del", W + "moveFrom"):
                continue
            elif tag == "{http://schemas.openxmlformats.org/officeDocument/2006/math}oMath" or tag.endswith("}oMathPara"):
                para.flags.append("math_not_read")

    def _run(self, run, pstyle: str | None, para: _Paragraph, shaded: bool, fields: list[str]) -> None:
        rpr = run.find(W + "rPr")
        rstyle_el = rpr.find(W + "rStyle") if rpr is not None else None
        rstyle = rstyle_el.get(W + "val") if rstyle_el is not None else None
        hidden = self.styles.hidden(rpr, rstyle, pstyle)
        white = not shaded and not self._shaded(rpr) and self.styles.white(rpr, rstyle, pstyle)
        pieces: list[str] = []
        refs: list[NoteReference] = []
        events = [] if para.field_events is not None else None
        for child in self._children(run):
            tag = child.tag
            if tag == W + "fldChar":
                kind = child.get(W + "fldCharType")
                if events is not None and kind in ("begin", "separate", "end"):
                    events.append((kind, ""))
                if kind == "begin":
                    fields.append("instr")
                elif kind == "separate" and fields:
                    fields[-1] = "result"
                elif kind == "end" and fields:
                    fields.pop()
                continue
            if tag == W + "instrText" and events is not None:
                events.append(("instruction", child.text or ""))
            if fields and fields[-1] == "instr":
                continue  # field code, not displayed
            start = len(pieces)
            if tag == W + "t":
                pieces.append(child.text or "")
            elif tag == W + "tab" or tag == W + "ptab":
                pieces.append("\t")
            elif tag == W + "br" and child.get(W + "type") == "page":
                pieces.append("\f")  # an explicit page break; paragraph() splits the block there
            elif tag in (W + "br", W + "cr"):
                pieces.append("\n")
            elif tag == W + "noBreakHyphen":
                pieces.append("-")
            elif tag == W + "sym":
                code = child.get(W + "char", "")
                try:
                    pieces.append(chr(int(code, 16)))
                    para.flags.append("symbol_font_char")
                except ValueError:
                    para.flags.append("symbol_unreadable")
            elif tag in (W + "drawing", W + "pict", W + "object"):
                if hidden:
                    para.flags.append("hidden_text_dropped")  # a drawing in a hidden run is hidden with it
                else:
                    self._drawing(child, para)
            elif tag in (W + "footnoteReference", W + "endnoteReference"):
                para.flags.append("has_note_reference")
                if not hidden:
                    kind = "footnote" if tag == W + "footnoteReference" else "endnote"
                    refs.append({"kind": kind, "id": child.get(W + "id", ""), "offset": sum(map(len, pieces))})
            if events is not None and len(pieces) > start:
                events.append(("text", pieces[-1]))
        text = "".join(pieces)
        if events is not None:
            if hidden or (white and text.strip()):
                events = [event for event in events if event[0] != "text"]
            para.field_events.extend(events)
        if hidden:
            if text:
                para.hidden_chars += len(text)
                para.flags.append("hidden_text_dropped")
            return
        if white and text.strip():
            para.hidden_chars += len(text)
            para.white_chars += len(text)
            para.flags.append("white_text_dropped")
            return
        rtl = self.styles.run_property(rpr, rstyle, pstyle, "rtl")
        if text and rtl is not None:
            direction = "ltr" if rtl.get(W + "val", "1") in ("0", "false", "off") else "rtl"
            para.bidi_runs.append({"start": para.length, "end": para.length + len(text), "direction": direction, "kind": "run"})
        if text or refs:
            para.append(text, refs=refs)
        para.visible_chars += len(text.strip())

    def _drawing(self, element, para: _Paragraph) -> None:
        boxes = list(self._textboxes(element, False))
        if boxes:
            para.textboxes.extend(boxes)
        else:
            crops = {blip: _picture_crop(parent.find(_DML + "srcRect"))
                     for parent in element.iter() for blip in parent.findall(_BLIP)}
            for e in element.iter():
                if e.tag == _BLIP:
                    para.figures.append((e.get(R + "embed") or e.get(R + "link"), crops[e]))
                elif e.tag == _IMAGEDATA:
                    para.figures.append((e.get(R + "id"), _picture_crop(e, vml=True)))

    def _textboxes(self, element, filled: bool):
        """The outermost text boxes in a drawing, each with whether its shape has a fill of its
        own (white text on it shows). A box nested in another is read with the outer box's text."""
        for child in element:
            if child.tag == _TEXTBOX:
                yield child, filled
            else:
                yield from self._textboxes(child, self._filled(child) if child.tag == _WPS + "wsp" else filled)

    @staticmethod
    def _filled(shape) -> bool:
        sppr = shape.find(_WPS + "spPr")
        fill = sppr.find(_DML + "solidFill") if sppr is not None else None
        if fill is None:
            return False
        rgb, scheme = fill.find(_DML + "srgbClr"), fill.find(_DML + "schemeClr")
        if rgb is not None:
            return (rgb.get("val") or "").upper() != "FFFFFF"
        return scheme is None or scheme.get("val") not in ("bg1", "lt1")

    def _label(self, ppr, pstyle: str | None):
        """The paragraph's list label. ``numId`` and ``ilvl`` resolve field by field:
        the paragraph's own ``numPr``, then the nearest style that sets each one; with no
        ``ilvl`` anywhere, the level whose ``pStyle`` names a style in the chain, else 0."""
        num_el = ppr.find(W + "numPr") if ppr is not None else None
        num_id, ilvl = None, None
        if num_el is not None:
            n, i = num_el.find(W + "numId"), num_el.find(W + "ilvl")
            num_id = n.get(W + "val") if n is not None else None
            ilvl = int(i.get(W + "val", "0")) if i is not None and (i.get(W + "val") or "").isdigit() else None
        style_num, style_ilvl, chain = self.styles.num_pr(pstyle)
        if num_id is None:
            num_id = style_num
        if ilvl is None:
            ilvl = style_ilvl
        if num_id is None or num_id == "0":
            return None
        if not self.numbering.knows(num_id):
            self.doc.flags.append("numbering_reference_unknown")
            return None
        if ilvl is None:
            for style_id in chain or ([pstyle] if pstyle else []):
                ilvl = self.numbering.level_for_style(num_id, style_id)
                if ilvl is not None:
                    break
        return self.numbering.next_label(num_id, ilvl or 0)

    def paragraph(self, p, role: str, note_id: str | None, shaded: bool, paged: bool = False) -> list[Block]:
        ppr = p.find(W + "pPr")
        style_el = ppr.find(W + "pStyle") if ppr is not None else None
        pstyle = style_el.get(W + "val") if style_el is not None else None
        if paged:
            break_before = toggle(ppr, "pageBreakBefore")
            if break_before is None:
                break_before = self.styles.page_break_before(pstyle)
            if break_before:
                self.page += 1
                self.page_breaks = True
        para = _Paragraph(field_events=[] if self.doc._docx_fields else None)
        self._runs(p, pstyle, para, shaded or self._shaded(ppr), [])
        text = para.text
        mark_rpr = ppr.find(W + "rPr") if ppr is not None else None
        fully_hidden = not text.strip() and para.hidden_chars > 0
        if fully_hidden or (not text and toggle(mark_rpr, "vanish")):
            # A paragraph with only hidden text does not show, but it still counts in its list:
            # a hidden level-0 item is what makes the next visible level-1 item read 2.1, not 1.5.
            self._label(ppr, pstyle)
            white = para.hidden_chars and para.white_chars == para.hidden_chars
            self.doc.flags.append("white_paragraph_dropped" if white else "hidden_paragraph_dropped")
            # Its text boxes and images are in visible runs and still show.
            return self._anchored(para, role, note_id, paged)
        label = self._label(ppr, pstyle)
        out: list[Block] = []
        bidi = toggle(ppr, "bidi") if ppr is not None else None
        if bidi is None:
            bidi = self.styles.bidi(pstyle)
        direction = "rtl" if bidi else "ltr"

        outline = None
        if ppr is not None and ppr.find(W + "outlineLvl") is not None:
            try:
                outline = int(ppr.find(W + "outlineLvl").get(W + "val", "9"))
            except ValueError:
                outline = None
        if outline is None:
            outline = self.styles.outline_level(pstyle)
        heading = (
            outline is not None
            and 0 <= outline <= 8
            and not self.styles.is_toc(pstyle)
            and _LETTER.search(text) is not None
        )
        if text or label is not None or para.note_refs:
            flags = list(para.flags)
            block_repairs: list[dict] = []
            if self.doc.options.get("repairs", True):
                block_repairs += para.remove_direction_marks()
                text = para.text
            label_text = label.text if label is not None else ""
            if label is not None and label.fmt == "bullet" and self.doc.options.get("repairs", True):
                label_text, changes = repairs.symbol_font_bullet(label_text)
                if changes:
                    block_repairs += repairs.record(repairs.SYMBOL_FONT_BULLET, changes)
                    flags.append("bullet_symbol_mapped")
            if label is not None:
                flags.extend(label.flags)
                if not text.strip() and ppr is not None and ppr.find(W + "sectPr") is not None:
                    # An empty numbered paragraph that only carries a section break. Word is believed
                    # to number it; LibreOffice drops it on import. Counted, and flagged until checked.
                    flags.append("numbering_on_section_break_paragraph")
                if label.suffix == "nothing":
                    flags.append("label_suffix_nothing")
            kind = "heading" if heading else ("list_item" if label_text else "text")
            if not paged:
                text = text.replace("\f", "\n")  # a break in a note or a cell is only a line break there
            # A leading page break can leave segment zero empty. Keep the heading
            # and its label on the first part with title text, once per paragraph.
            segments = text.split("\f")
            first = 0
            if len(segments) > 1:
                if heading:
                    first = next(i for i, part in enumerate(segments) if _LETTER.search(part))
                else:
                    first = next((i for i, part in enumerate(segments) if part.strip()), 0)
            start = 0
            for index, segment in enumerate(segments):
                primary = index == first
                end = start + len(segment)
                # A reference immediately before the break is at end. The next
                # segment starts at end + 1, so this offset belongs here alone.
                refs = [
                    {**ref, "offset": ref["offset"] - start}
                    for ref in para.note_refs
                    if start <= ref["offset"] <= end
                ]
                runs = [
                    {**run, "start": max(run["start"], start) - start, "end": min(run["end"], end) - start}
                    for run in para.bidi_runs
                    if max(run["start"], start) < min(run["end"], end)
                ]
                if segment or refs or (primary and label is not None):
                    out.append(
                        Block(
                            kind=kind if primary else "text",
                            text=segment,
                            role=role,
                            source="office_xml",
                            tool=TOOL,
                            page=self.page + index if paged else None,
                            level=(outline + 1) if heading and primary else (label.ilvl if kind == "list_item" and primary and label is not None else None),
                            label=(label_text or None) if primary else None,
                            note_id=note_id,
                            direction=direction,
                            note_refs=refs or None,
                            fields=cached_fields(para.field_events) if para.field_events and primary else None,
                            bidi_runs=runs or None,
                            repairs=block_repairs if primary else [],
                            flags=flags if primary else [],
                        )
                    )
                start = end + 1
            if (paged and len(segments) == 1 and len(out) == 1 and not self.styles.is_toc(pstyle)
                    and p.find(W + "hyperlink") is None):
                self.title_paragraphs[id(out[0])] = (p, pstyle)
            if paged and len(segments) > 1:
                self.page += len(segments) - 1
                self.page_breaks = True
        out.extend(self._anchored(para, role, note_id, paged))
        return out

    def _anchored(self, para: _Paragraph, role: str, note_id: str | None, paged: bool) -> list[Block]:
        """Blocks of the text boxes and images in a paragraph's runs, read after its text."""
        out: list[Block] = []
        for box, filled in para.textboxes:
            for block in self.blocks(box, "textbox" if role == "body" else role, note_id, shaded=filled):
                block.flags.append("from_text_box")
                if paged:
                    block.page = self.page
                out.append(block)
        # A converter can turn full-page stationery into one cropped drawing
        # and discard the other placements. Only trust native drawing bounds.
        native_crop = office_switches.WORD_VISIBILITY and self.doc.format == "docx"
        for rel_id, crop in para.figures:
            figures = self.image(rel_id, role, note_id, crop if native_crop else None)
            if paged:
                for block in figures:
                    block.page = self.page
            out.extend(figures)
        return out

    # -- embedded images --------------------------------------------------------
    def image(self, rel_id: str | None, role: str, note_id: str | None, crop: _Crop | None) -> list[Block]:
        """An embedded image read by OCR, as text blocks; or a figure block recorded as unread."""
        target = self.part_rels.get(rel_id or "")
        data = self.pkg.read(target) if target else None
        if data is None:
            self.doc.unread.append(Unread(scope="block", reason="image_not_read", detail="embedded image without a readable part (linked or missing)"))
            return [Block(kind="figure", role=role, source="office_xml", tool=TOOL, note_id=note_id, flags=["image_not_read"])]
        return image_blocks(self.doc, data, role, note_id, source="office_xml", tool=TOOL, crop=crop)

    # -- tables ---------------------------------------------------------------
    def _cell(self, tc, table_repairs: Counter) -> Cell:
        tcpr = tc.find(W + "tcPr")
        shaded = self._shaded(tcpr)
        body = OfficeText()
        flags: list[str] = []
        for block in self.blocks(tc, "body", shaded=shaded):
            for entry in block.repairs:
                table_repairs[(entry["rule"], entry["from"], entry["to"])] += entry["count"]
            if block.kind == "table":
                flags.append("nested_table")
                for row in block.cells or []:
                    if body.parts:
                        body.append("\n")
                    for i, cell in enumerate(row):
                        if i:
                            body.append(" | ")
                        body.append(cell.text.replace("\n", " "), cell.bidi_runs or (), cell.note_refs or (),
                                    list_label_spans=cell.list_label_spans or ())
            elif block.kind == "figure":
                flags.append("image_not_read")
            else:
                body.append_paragraph(block)
            flags.extend(f for f in block.flags if f in ("hidden_text_dropped", "white_text_dropped"))
        return Cell(body.text, flags=flags, bidi_runs=body.bidi_runs or None, note_refs=body.note_refs or None,
                    list_label_spans=body.list_label_spans or None)

    def table(self, tbl, role: str, note_id: str | None, paged: bool = False) -> Block:
        tblpr = tbl.find(W + "tblPr")
        rtl = bool(toggle(tblpr, "bidiVisual"))
        rows: list[list[Cell]] = []
        header_rows = 0
        open_merges: dict[int, Cell] = {}
        flags: list[str] = []
        table_repairs: Counter = Counter()
        for tr in self._wrapped(tbl, W + "tr"):
            row: list[Cell] = []
            column = 0
            trpr = tr.find(W + "trPr")
            # Word repeats only the consecutive marked rows at the top of the table.
            if header_rows == len(rows) and toggle(trpr, "tblHeader"):
                header_rows += 1
            before = trpr.find(W + "gridBefore") if trpr is not None else None
            if before is not None and (before.get(W + "val") or "").isdigit():
                column += int(before.get(W + "val"))
            for cell_el in self._wrapped(tr, W + "tc"):
                tcpr = cell_el.find(W + "tcPr")
                span_el = tcpr.find(W + "gridSpan") if tcpr is not None else None
                span = int(span_el.get(W + "val")) if span_el is not None and (span_el.get(W + "val") or "").isdigit() else 1
                vmerge = tcpr.find(W + "vMerge") if tcpr is not None else None
                cell = self._cell(cell_el, table_repairs)
                span = cell.colspan = cap_span(span, cell.flags)
                if vmerge is not None and vmerge.get(W + "val", "continue") == "continue" and column in open_merges:
                    open_merges[column].rowspan += 1
                    cell.flags.append("merged_above")
                    if cell.text.strip():
                        cell.flags.append("merged_cell_has_text")
                elif vmerge is not None and vmerge.get(W + "val") == "restart":
                    open_merges[column] = cell
                else:
                    open_merges.pop(column, None)
                row.append(cell)
                column += max(span, 1)
            rows.append(row)
        if not rtl and any(re.search(r"[֐-׿]", c.text) for row in rows for c in row):
            flags.append("table_ltr_layout")
        return Block(
            kind="table",
            cells=rows,
            header_rows=header_rows or None,
            role=role,
            source="office_xml",
            tool=TOOL,
            page=self.page if paged else None,
            note_id=note_id,
            direction="rtl" if rtl else "ltr",
            repairs=[
                {"rule": rule, "from": source, "to": target, "count": count}
                for (rule, source, target), count in sorted(table_repairs.items())
            ],
            flags=flags,
        )

    # -- stories --------------------------------------------------------------
    def body(self) -> list[Block]:
        self._use_part(self.main)
        xml = self.pkg.read(self.main)
        if xml is None:
            raise DocxError("no main document part")
        root = ElementTree.fromstring(xml)
        body = root.find(W + "body")
        blocks = self.blocks(body, "body", paged=True) if body is not None else []
        mark_titles(blocks, self.title_paragraphs, self.styles)
        if not self.page_breaks:
            # No explicit break anywhere: where Word's own flow puts the pages is not
            # known, so the blocks carry no page, as before.
            for block in blocks:
                block.page = None
        return blocks

    def _use_part(self, part: str | None) -> None:
        self.part_rels = {rid: target for rid, _, target in self.pkg.rels(part)} if part else {}

    def notes(self, rel_type: str, tag: str, role: str) -> list[Block]:
        xml = self._part(rel_type)
        if not xml:
            return []
        self._use_part(next((t for _, typ, t in self.rels if typ == REL_TYPE + rel_type), None))
        out: list[Block] = []
        for note in ElementTree.fromstring(xml).findall(W + tag):
            if note.get(W + "type") in ("separator", "continuationSeparator", "continuationNotice"):
                continue
            key = note.get(W + "id")
            parts = self.blocks(note, role, note_id=key)
            if office_switches.WORD_VISIBILITY and not parts and key and role in ("footnote", "endnote"):
                # An empty note can still print a number. Reserve its position
                # for the plain view without inventing a paragraph in the record.
                parts = [Block(kind="text", role=role, note_id=key, flags=["empty_note"])]
            out.extend(parts)
        return out

    def _section(self, section) -> None:
        if not office_switches.WORD_VISIBILITY:
            return
        # An omitted reference inherits its own slot, even when that slot was
        # switched off in the preceding section. Only then apply visibility.
        for kind in ("header", "footer"):
            for ref in section.findall(W + kind + "Reference"):
                variant = ref.get(W + "type", "default")
                if variant not in ("first", "even", "default"):
                    continue
                rid = ref.get(R + "id") or ref.get("{" + STRICT_REL.rstrip("/") + "}id")
                target = self.part_rels.get(rid)
                if target:
                    self.running[kind, variant] = target
        for (_, variant), target in self.running.items():
            if variant == "first" and not toggle(section, "titlePg"):
                continue
            if variant == "even":
                if self.even_headers is None:
                    settings = self._part("settings")
                    self.even_headers = bool(settings and toggle(ElementTree.fromstring(settings), "evenAndOddHeaders"))
                if not self.even_headers:
                    continue
            self.used_parts.add(target)
            if variant == "first":
                # First-page stories belong to individual sections. Two
                # separately assigned page labels may both say the same thing.
                self.first_parts.add(target)

    def headers_footers(self) -> list[Block]:
        out: list[Block] = []
        seen: set[str] = set()
        copies = set()
        for kind in ("header", "footer"):
            for _, typ, target in self.rels:
                if typ != REL_TYPE + kind or target in seen or (office_switches.WORD_VISIBILITY and target not in self.used_parts):
                    continue
                seen.add(target)
                xml = self.pkg.read(target)
                self._use_part(target)
                if xml:
                    # Some producers copy an inherited part to a new name.
                    # Identical XML can still point to different pictures.
                    key = kind, sha256(xml).digest(), tuple(sorted(self.part_rels.items()))
                    if not office_switches.WORD_VISIBILITY or target in self.first_parts or key not in copies:
                        copies.add(key)
                        out.extend(self.blocks(ElementTree.fromstring(xml), kind))
        return out


def read_docx(body: bytes, doc: Document) -> None:
    """Fill ``doc`` with the blocks of a DOCX file."""
    doc.components["defusedxml"] = defusedxml.__version__
    try:
        pkg = _Package(body)
        reader = _Reader(pkg, doc)
        blocks = reader.body()
        blocks += reader.notes("footnotes", "footnote", "footnote")
        blocks += reader.notes("endnotes", "endnote", "endnote")
        blocks += reader.notes("comments", "comment", "comment")
        blocks += reader.headers_footers()
    except (zipfile.BadZipFile, DocxError, ElementTree.ParseError, defusedxml.DefusedXmlException, RecursionError) as exc:
        doc.unread.append(Unread(scope="document", reason="docx_unreadable", detail=f"{type(exc).__name__}: {exc}"[:300]))
        doc.flags.append("not_read")
        return
    if reader.page_breaks:
        # Block.page indexes the page inventory. Count breaks, not just occupied
        # pages: consecutive and trailing breaks can leave a page without a block.
        # There is no layout pass, so the physical dimensions remain unknown.
        doc.page_count = reader.page + 1
        occupied = {block.page for block in blocks if block.page is not None}
        doc.pages.extend(
            Page(index, 0, 0, "T1" if index in occupied else "empty", "office_xml", flags=["explicit_page_breaks"])
            for index in range(doc.page_count)
        )
    if any("empty_note" in b.flags for b in blocks):
        called = {(r["kind"], r["id"]) for b in blocks for r in b.note_refs or []}
        called.update((r["kind"], r["id"]) for b in blocks for row in b.cells or []
                      for cell in row for r in cell.note_refs or [])
        plain = tuple(b for b in blocks if "empty_note" not in b.flags or (b.role, b.note_id) in called)
        blocks = [b for b in blocks if "empty_note" not in b.flags]
        if len(plain) != len(blocks):
            doc._plain_blocks = plain
    doc.blocks.extend(blocks)
    if not blocks:
        doc.flags.append("no_text")
