"""A ``Document`` written as a Word file (DOCX), for readers who open documents in Word.

The file is a minimal OOXML package written with :mod:`zipfile` and our own XML: no new dependency.
The body follows the reading order of the record. Word stories hold page furniture and linked footnotes.

- **Paragraphs** right to left (``w:bidi``; left to right when OCR read a page whose letters are
  Latin, see ``_ocr_rtl``), with right-to-left runs (``w:rtl``) for Hebrew and Arabic
  script, and Arial. The default size is 12 pt. Measurable scans use paragraph styles based on the
  printed lines for both Latin and complex script (``w:sz``, ``w:szCs``).
- **Headings** in the built-in styles Heading 1 to Heading 6 (deeper levels in Heading 6), so Word's
  navigation pane and table of contents find them.
- **List items** with their labels, as read ("1.1.", "(א)"), written as text: a label Word numbered
  itself could come out different from the one that was read.
- **Tables** as Word tables, right to left (``w:bidiVisual``) when the table is; spans as
  ``w:gridSpan`` and ``w:vMerge``. An empty paragraph parts two tables that follow each other: Word
  would show them as one.
- **Pages:** a page break between a PDF's pages (or a deck's slides), on the first paragraph of the
  next page (``w:pageBreakBefore``).
- **Page headers and footers** in first-page stories on their source sections.
- **Footnotes** anchored to explicit references in paragraphs and cells. Unplaced material,
  unlinked notes and comments follow the body under separate titles. The titles are Hebrew when most of the body's letters are Hebrew
  (``HEBREW_TITLES``), else English, as in ``Document.text``.

Figures that were not read leave no trace in the body, as in ``Document.text``. The package is
byte-stable: the same record gives the same file.
"""

from __future__ import annotations

import re
import zipfile
from dataclasses import replace
from io import BytesIO
from typing import TYPE_CHECKING
from xml.sax.saxutils import escape, quoteattr

from heocr.contract import MAX_SPAN
from heocr.docx.print_size import A4_HEIGHT_TWIPS, Layout as ScanLayout, measure
from heocr.docx.stories import Margins, Note, Stories, linked_notes, margins
from heocr.docx.widths import Layout, layout, numeric
from heocr.paragraphs import view_blocks
# The roles in the body flow, and the sections after it with their titles, as ``Document.text`` has them.
from heocr.render import _INLINE_ROLES, _SECTIONS, with_redactions

if TYPE_CHECKING:  # pragma: no cover
    from heocr.contract import Block, Cell, Document

FONT = "Arial"
SIZE = 24  # half-points: 12 pt
HEADING_SIZES = (36, 32, 28, 26, 24, 24)  # Heading 1..6, half-points
LIST_INDENT = 360  # twips

_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PKG_REL = "http://schemas.openxmlformats.org/package/2006/relationships"
_CT = "http://schemas.openxmlformats.org/package/2006/content-types"
_MAIN = "application/vnd.openxmlformats-officedocument.wordprocessingml"

_RTL_LETTER = re.compile(r"[֐-ࣿיִ-﷿ﹰ-﻿]")
_LTR_LETTER = re.compile(r"[A-Za-zÀ-ɏͰ-ϿЀ-ӿ]")
_STRONG_LETTER = re.compile(r"[A-Za-zÀ-ɏͰ-ϿЀ-ӿ֐-ࣿיִ-﷿ﹰ-﻿]")
# Characters XML 1.0 cannot carry (C0 controls but tab, line feed and carriage return; lone surrogates; U+FFFE/F).
_NOT_XML = re.compile(r"[\x00-\x08\x0b-\x1f\ud800-\udfff￾￿]")

# Section titles for a document whose body is mostly Hebrew: the file is for people, who read it in
# the document's language. ``Document.text`` keeps the English titles.
HEBREW_TITLES = {
    "footnote": "הערות שוליים",
    "endnote": "הערות סיום",
    "comment": "הערות",
    "header": "כותרות עליונות",
    "footer": "כותרות תחתונות",
    "notes": "הערות דובר",
    "navigation": "ניווט",
}
_HEBREW_LETTER = re.compile(r"[\u05d0-\u05ea]")

_FIXED_TIME = (1980, 1, 1, 0, 0, 0)  # zip entries carry no write time: the same record gives the same bytes


def _clean(text: str) -> str:
    return _NOT_XML.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))


def _is_rtl(text: str, direction: str | None, default: bool) -> bool:
    if direction in ("rtl", "ltr"):
        return direction == "rtl"
    if _RTL_LETTER.search(text):
        return True
    if _LTR_LETTER.search(text):
        return False
    return default


def _short_latin(text: str) -> bool:
    """A short Latin-only line: at most three words, no sentence (an address, a name, a code)."""
    words = text.split()
    return 0 < len(words) <= 3 and not words[-1].endswith((".", "!", "?", ":", ";", "…"))


def _ocr_rtl(text: str, whole: bool = False) -> bool | None:
    """The direction of text that OCR read: from its letters, not from the direction OCR states.

    OCR states "rtl" for every block, so it says nothing. Left to right when the strong letters are
    Latin: no Hebrew or Arabic letter at all, or the first strong letter is Latin and Latin letters
    are at least three times as many as Hebrew and Arabic ones. Otherwise right to left when there
    is a Hebrew or Arabic letter. ``None`` when the text decides nothing for itself: no letters (a
    number, a date), or a short Latin-only line, which follows the paragraphs around it (``whole``:
    the text of a table, which always decides)."""
    latin = len(_LTR_LETTER.findall(text))
    other = len(_RTL_LETTER.findall(text))
    if not latin and not other:
        return None
    if not other:
        return False if whole or not _short_latin(text) else None
    first = _STRONG_LETTER.search(text)
    if latin >= 3 * other and first is not None and _LTR_LETTER.match(first.group()):
        return False
    return True


def _block_text(block: "Block", prefix: str = "") -> str:
    if block.kind == "table":
        return " ".join(c.text for row in block.cells or [] for c in row)
    return prefix + _labelled(block)


def _decided(block: "Block", prefix: str = "") -> bool | None:
    """The direction the block's own text and statement give; ``None`` when they give none."""
    text = _block_text(block, prefix)
    if block.source == "ocr":
        return _ocr_rtl(text)
    if block.direction in ("rtl", "ltr"):
        return block.direction == "rtl"
    if _RTL_LETTER.search(text):
        return True
    return False if _LTR_LETTER.search(text) else None


def _around(blocks: list["Block"], prefixes: list[str], default: bool) -> list[bool]:
    """For each block, the direction a line with no letters takes: that of the nearest paragraph
    before it, else after it, else the document's."""
    decided = [_decided(b, p) for b, p in zip(blocks, prefixes)]
    out: list[bool] = []
    last: bool | None = None
    for i, value in enumerate(decided):
        if value is not None:
            last = value
            out.append(value)
        elif last is not None:
            out.append(last)
        else:
            out.append(next((v for v in decided[i + 1 :] if v is not None), default))
    return out


# -- runs ----------------------------------------------------------------------


def _script_runs(text: str, rtl_paragraph: bool) -> list[tuple[str, bool]]:
    """``text`` cut where the script changes: (piece, right to left).

    Digits after Latin letters go with them ("QX-418"), as the bidi algorithm reads them. Spaces and
    punctuation between two pieces of one script stay inside; between two scripts, or at the end, they
    take the paragraph's direction, so a sentence's last full stop stays at its end. In a right-to-left
    piece, digits and punctuation stay in it."""
    out: list[list] = []  # [piece, rtl]
    pending = ""  # neutrals not yet given to a side
    for ch in text:
        if _RTL_LETTER.match(ch):
            strong = True
        elif _LTR_LETTER.match(ch) or (ch.isdigit() and out and out[-1][1] is False):
            strong = False
        else:
            pending += ch
            continue
        if out and out[-1][1] == strong:
            out[-1][0] += pending + ch
        elif out and pending and rtl_paragraph and out[-1][1] is False:
            # Between a Latin piece and a Hebrew one, in a right-to-left paragraph: the neutrals go right to left.
            out.append([pending + ch, True])
        elif out:
            out[-1][0] += pending
            out.append([ch, strong])
        else:
            out.append([pending + ch, strong])
        pending = ""
    if pending:
        if out and out[-1][1] is False and rtl_paragraph:
            out.append([pending, True])
        elif out:
            out[-1][0] += pending
        else:
            out.append([pending, rtl_paragraph])
    return [(piece, bool(rtl)) for piece, rtl in out]


def _run_content(text: str) -> str:
    parts = []
    for i, line in enumerate(text.split("\n")):
        if i:
            parts.append("<w:br/>")
        for j, chunk in enumerate(line.split("\t")):
            if j:
                parts.append("<w:tab/>")
            if chunk:
                parts.append(f'<w:t xml:space="preserve">{escape(chunk)}</w:t>')
    return "".join(parts)


def _runs(text: str, rtl_paragraph: bool, bold: bool = False, points: int = 12) -> str:
    out = []
    for piece, rtl in _script_runs(_clean(text), rtl_paragraph):
        props = []
        if bold:
            props.append("<w:b/><w:bCs/>")
        if points != 12:
            props.append(f'<w:sz w:val="{points * 2}"/><w:szCs w:val="{points * 2}"/>')
        if rtl:
            props.append("<w:rtl/>")
        rpr = f"<w:rPr>{''.join(props)}</w:rPr>" if props else ""
        out.append(f"<w:r>{rpr}{_run_content(piece)}</w:r>")
    return "".join(out)


def _calls(owner, notes: dict[str, Note] | None, shift: int = 0) -> list[tuple[int, Note]]:
    if not notes or not owner.note_refs:
        return []
    return [(ref["offset"] + shift, notes[ref["id"]]) for ref in owner.note_refs
            if ref["kind"] == "footnote" and ref.get("id") in notes]


def _inline(text: str, rtl: bool, bold: bool, points: int, calls: list[tuple[int, Note]]) -> str:
    runs = []
    start = 0
    for at, note in sorted(calls, key=lambda pair: pair[0]):
        # Custom symbols may already be present immediately after a native
        # reference. Keep the one printed mark, raised in the reference run.
        mark = note.mark
        custom = ' w:customMarkFollows="1"' if mark else ""
        after = mark.startswith("*") and text.startswith(mark, at)
        before = mark.startswith("*") and not after and text.startswith(mark, max(start, at - len(mark)), at)
        runs.append(_runs(text[start:at - len(mark) if before else at], rtl, bold, points))
        # LibreOffice repeats a multi-character custom mark when it is
        # a single text node. Keep the entire mark in the reference run.
        symbol = "".join(_run_content(c) for c in mark)
        runs.append('<w:r><w:rPr><w:vertAlign w:val="superscript"/></w:rPr>'
                    f'<w:footnoteReference w:id="{note.number}"{custom}/>{symbol}</w:r>')
        start = max(start, at + (len(mark) if after else 0))
    runs.append(_runs(text[start:], rtl, bold, points))
    return "".join(runs)


def _paragraph(text: str, rtl: bool, *, style: str | None = None, page_break: bool = False, indent: int = 0,
               compact: bool = False, keep_next: bool = False, bold: bool = False, points: int = 12,
               calls: list[tuple[int, Note]] | None = None, lead: str = "") -> str:
    ppr = []
    if style:
        ppr.append(f"<w:pStyle w:val={quoteattr(style)}/>")
    if keep_next:
        ppr.append("<w:keepNext/>")
    if page_break:
        ppr.append("<w:pageBreakBefore/>")
    # Always said, either way: a paragraph style or a reader's default must not turn it.
    ppr.append("<w:bidi/>" if rtl else '<w:bidi w:val="0"/>')
    if compact:
        ppr.append('<w:spacing w:after="0" w:line="240" w:lineRule="auto"/>')
    if indent:
        ppr.append(f'<w:ind w:start="{indent}"/>')
    runs = _inline(text, rtl, bold, points, calls) if calls else _runs(text, rtl, bold, points)
    return f"<w:p><w:pPr>{''.join(ppr)}</w:pPr>{lead}{runs}</w:p>"


# -- tables --------------------------------------------------------------------


def _grid(rows: list[list["Cell"]]) -> list[list[tuple[str, "Cell | None", int]]]:
    """Each row as Word cells: ("cell", cell, span), or ("continue", cell or None, span) for a cell
    merged with the one above. A record lists a merged cell either again (DOCX: flagged
    ``merged_above``) or not at all (HTML, PDF): both become a ``w:vMerge`` continuation."""
    covered: dict[int, list[int]] = {}  # column -> [rows still covered, span]
    out = []
    for row in rows:
        cells = []
        column = 0
        pending = list(row)

        def cover_here():
            nonlocal column
            rows_left, span = covered[column]
            here = column
            column += span
            if rows_left <= 1:
                del covered[here]
            else:
                covered[here][0] -= 1
            return span

        while pending or any(c >= column for c in covered):
            if column in covered:
                if pending and "merged_above" in pending[0].flags:
                    cell = pending.pop(0)
                    cover_here()
                    cells.append(("continue", cell, min(max(cell.colspan, 1), MAX_SPAN)))
                else:
                    cells.append(("continue", None, cover_here()))
                continue
            if not pending:
                # A covered column further on, with no cell before it: an empty cell keeps the grid.
                nxt = min(c for c in covered if c >= column)
                cells.append(("cell", None, nxt - column))
                column = nxt
                continue
            cell = pending.pop(0)
            span = min(max(cell.colspan, 1), MAX_SPAN)
            if "merged_above" in cell.flags:
                cells.append(("continue", cell, span))
            else:
                cells.append(("cell", cell, span))
                rowspan = min(max(cell.rowspan, 1), MAX_SPAN)
                if rowspan > 1:
                    covered[column] = [rowspan - 1, span]
            column += span
        out.append(cells)
    return out


# Leave list labels ending in a period, ranges and dates in their original runs.
_AMOUNT = re.compile(
    r"([₪$€£][ \u00a0]*)?"
    r"([+−-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)(?:[−-]|[ \u00a0]*%)?)"
    r"([ \u00a0]*[₪$€£])?"
)


def _amount_paragraph(text: str, points: int) -> str:
    match = _AMOUNT.fullmatch(text)
    if not match:
        return ""
    left, number, right = match.groups("")
    signed = number.startswith(("+", "−", "-"))
    trailing = number.endswith(("−", "-"))
    if (left and right) or (signed and trailing):
        return ""
    if not (signed or trailing or number.startswith(".") or number.endswith((" %", "\u00a0%"))):
        return ""
    # Direction marks would be copied along with the value. Keep the
    # currency in its RTL context, but never force the number run RTL.
    runs = _runs(number, False, points=points)
    if left or right:
        runs = _runs(left, True, points=points) + runs + _runs(right, True, points=points)
        return _paragraph("", True, lead=runs)
    # An RTL paragraph alone can flip the sign in LibreOffice. Keep the
    # original alignment even when the number occupies the whole paragraph.
    return f'<w:p><w:pPr><w:bidi w:val="0"/><w:jc w:val="right"/></w:pPr>{runs}</w:p>'


def _cell_xml(kind: str, cell: "Cell | None", span: int, width: int, rtl: bool, restart: bool, ocr: bool, fit: Layout,
              notes: dict[str, Note] | None) -> str:
    tcpr = [f'<w:tcW w:w="{width}" w:type="dxa"/>']
    if span > 1:
        tcpr.append(f'<w:gridSpan w:val="{span}"/>')
    if kind == "continue":
        tcpr.append("<w:vMerge/>")
    elif restart:
        tcpr.append('<w:vMerge w:val="restart"/>')
    text = cell.text if cell is not None and kind == "cell" else ""
    if fit.fixed and numeric(text):
        tcpr.append("<w:noWrap/>")
        if fit.points == 7:
            tcpr.append("<w:tcFitText/>")
    calls = _calls(cell, notes) if cell is not None and kind == "cell" else []
    amount = _amount_paragraph(text, fit.points) if rtl and not calls else ""
    if amount:
        paragraphs = [amount]
    else:
        paragraphs = []
        start = 0
        for line in text.split("\n"):
            direction = _ocr_rtl(line) if ocr else _is_rtl(line, None, rtl)
            here = [(at - start, n) for at, n in calls if start <= at <= start + len(line)]
            paragraphs.append(_paragraph(line, rtl if direction is None else direction, points=fit.points, calls=here))
            start += len(line) + 1
    return f"<w:tc><w:tcPr>{''.join(tcpr)}</w:tcPr>{''.join(paragraphs)}</w:tc>"


def _table(block: "Block", default_rtl: bool, around: bool | None = None, *, landscape: bool = False,
           notes: dict[str, Note] | None = None) -> tuple[str, bool]:
    rows = _grid(with_redactions(block).cells or [])
    if not rows or not any(rows):
        return "", False
    texts = " ".join(c.text for row in block.cells or [] for c in row)
    if block.source == "ocr":
        rtl = _ocr_rtl(texts, whole=True)
        rtl = default_rtl if rtl is None and around is None else around if rtl is None else rtl
    else:
        rtl = _is_rtl(texts, block.direction, default_rtl)
    fit = layout(rows, allow_landscape=landscape)
    columns = len(fit.widths)
    tblpr = ('<w:tblStyle w:val="TableGrid"/>' + ("<w:bidiVisual/>" if rtl else "")
             + fit.properties() + '<w:tblLook w:val="04A0"/>')
    grid = "".join(f'<w:gridCol w:w="{width}"/>' for width in fit.widths)
    body = []
    for row in rows:
        cells = []
        used = 0
        for kind, cell, span in row:
            restart = kind == "cell" and cell is not None and min(max(cell.rowspan, 1), MAX_SPAN) > 1
            width = sum(fit.widths[used:used + span])
            cells.append(_cell_xml(kind, cell, span, width, rtl, restart, block.source == "ocr", fit, notes))
            used += span
        if used < columns:  # a short row: empty cells fill it, so every row has the grid's columns
            cells.append(_cell_xml("cell", None, columns - used, sum(fit.widths[used:]), rtl, False, False, fit, notes))
        body.append(f"<w:tr>{''.join(cells)}</w:tr>")
    return f"<w:tbl><w:tblPr>{tblpr}</w:tblPr><w:tblGrid>{grid}</w:tblGrid>{''.join(body)}</w:tbl>", fit.landscape


# -- blocks --------------------------------------------------------------------


def _labelled(block: "Block") -> str:
    if not block.label:
        return block.text
    joiner = "" if "label_suffix_nothing" in block.flags else " "
    return f"{block.label}{joiner}{block.text}"


def _block(block: "Block", default_rtl: bool, page_break: bool, prefix: str = "", around: bool | None = None,
           notes: dict[str, Note] | None = None, lead: str = "", scan: ScanLayout | None = None) -> list[str]:
    """The block's XML; a page break before it, if asked, on its first paragraph."""
    if block.kind == "figure":
        return []
    if block.kind == "table":
        table, _ = _table(block, default_rtl, around)
        if not table:
            return []
        # A table cannot carry the break: an empty paragraph does (heocr's reader drops empty paragraphs).
        return ([_paragraph("", default_rtl, page_break=page_break, lead=lead)] if page_break or lead else []) + [table]
    text = prefix + _labelled(block)
    calls = _calls(block, notes, len(text) - len(block.text))
    if not text and not calls and not lead:
        return []
    if block.source == "ocr":
        rtl = _ocr_rtl(text)
        if rtl is None:
            rtl = default_rtl if around is None else around
    else:
        rtl = _is_rtl(text, block.direction, default_rtl)
    if block.kind == "list_item" and block.level and block.tool in ("heocr.pptx", "heocr.html"):
        # The level counts extra steps below the outer list. Cap the inset
        # so a deep list still has room for text alongside its literal label.
        inset = LIST_INDENT * (1 + min(8, max(0, block.level)))
        return [_paragraph(text, rtl, page_break=page_break, indent=inset)]
    if block.kind == "heading":
        level = min(max(block.level or 1, 1), 6)
        return [_paragraph(text, rtl, style=f"Heading{level}", page_break=page_break, calls=calls, lead=lead)]
    indent = LIST_INDENT if block.kind == "list_item" else 0
    # Type measurements choose a style only. Paragraphs and manual line
    # breaks already come from the same reading view as the other exports.
    style = None
    compact = keep_next = False
    if block.source == "ocr" and block.role == "body":
        if scan and block.kind in ("text", "list_item"):
            style = scan.pages.get(block.page)
        if indent:
            indent *= 1 + min(8, max(0, block.level or 0))
            compact = not style
            if block.label and not block.text and not calls:
                text = block.label
                keep_next = True
    return [_paragraph(text, rtl, style=style, page_break=page_break, indent=indent,
                       compact=compact, keep_next=keep_next, calls=calls, lead=lead)]


def _document_rtl(doc: "Document") -> bool:
    """The document's direction: right to left unless it has Latin letters and no Hebrew or Arabic ones."""
    texts = [b.text for b in doc.blocks] + [c.text for b in doc.blocks for row in (b.cells or []) for c in row]
    joined = " ".join(texts)
    return bool(_RTL_LETTER.search(joined)) or not _LTR_LETTER.search(joined)


def _margin_paragraph(block: "Block", rtl: bool, field: int | None) -> str:
    text = _labelled(block)
    pieces = []
    for line in text.split("\n"):
        run = _runs(line, rtl, points=9)
        if field is not None and not block.label and line == str(field):
            run = f'<w:fldSimple w:instr=" PAGE ">{run}</w:fldSimple>'
        pieces.append(run)
    bidi = "<w:bidi/>" if rtl else '<w:bidi w:val="0"/>'
    return (f'<w:p><w:pPr>{bidi}<w:spacing w:after="0" w:line="240" w:lineRule="auto"/></w:pPr>'
            + "<w:r><w:br/></w:r>".join(pieces) + "</w:p>")


def _references(stories: Stories, page: Margins, rtl: bool) -> str:
    # Only the first physical page of this section owns these blocks. Explicit
    # empty counterparts prevent inheriting a previous section's first story.
    refs = []
    for kind, tag in (("header", "hdr"), ("footer", "ftr")):
        blocks = getattr(page, kind)
        number = page.number if page.number_role == kind else None
        body = "".join(_table(b, rtl, near)[0] if b.kind == "table" else _margin_paragraph(b, near, number)
                       for b, near in zip(blocks, _around(blocks, [""] * len(blocks), rtl)))
        stories.placed.update(map(id, blocks))
        rid = stories.add(kind, f'<w:{tag} xmlns:w="{_W}">{body or "<w:p/>"}</w:{tag}>')
        refs.append(f'<w:{kind}Reference w:type="first" r:id="{rid}"/>')
    return "".join(refs)


def _section(rtl: bool, wide: bool, stories: Stories, page: Margins | None, scan: ScanLayout | None = None) -> str:
    top, right, bottom, left = scan.margins if scan and not wide else (1440,) * 4
    size = 'w:w="16838" w:h="11906" w:orient="landscape"' if wide else f'w:w="11906" w:h="{A4_HEIGHT_TWIPS}"'
    refs = _references(stories, page, rtl) if page else ""
    return (
        f'<w:sectPr>{refs}<w:pgSz {size}/>'
        f'<w:pgMar w:top="{top}" w:right="{right}" w:bottom="{bottom}" w:left="{left}" w:header="708" w:footer="708" w:gutter="0"/>'
        + (f'<w:pgNumType w:start="{page.number}"/>' if page and page.number is not None else "")
        + ("<w:titlePg/>" if page else "")
        + ("<w:bidi/>" if rtl else "")
        + "</w:sectPr>"
    )


def _finish_section(parts: list[str], section: str) -> None:
    # sectPr describes the section ending here. A table cannot carry it.
    if parts[-1].startswith("<w:p>"):
        parts[-1] = parts[-1].replace("</w:pPr>", section + "</w:pPr>", 1)
    else:
        parts.append('<w:p><w:pPr><w:spacing w:line="20" w:lineRule="exact" w:after="0"/>'
                     + section + "</w:pPr></w:p>")


def _footnotes(stories: Stories, notes: dict[str, Note], rtl: bool) -> None:
    if not notes:
        return
    items = [f'<w:footnotes xmlns:w="{_W}">']
    for index, kind in ((-1, "separator"), (0, "continuationSeparator")):
        items.append(f'<w:footnote w:type="{kind}" w:id="{index}"><w:p><w:r><w:{kind}/></w:r></w:p></w:footnote>')
    for note in notes.values():
        items.append(f'<w:footnote w:id="{note.number}">')
        lead = '<w:r><w:rPr><w:vertAlign w:val="superscript"/></w:rPr><w:footnoteRef/></w:r>'
        for b in note.blocks:
            stories.placed.add(id(b))
            if lead and note.mark:
                if b.label == note.mark:
                    b = replace(b, label=None, text=_labelled(b)[len(note.mark):])
                elif note.mark.startswith("*") and b.text.lstrip().startswith(note.mark):
                    b = replace(b, text=b.text.replace(note.mark, "", 1))
            items.extend(_block(b, rtl, False, lead=lead))
            lead = ""
        items.append("</w:footnote>")
    stories.add("footnotes", "".join(items) + "</w:footnotes>")


def _word_blocks(doc: "Document"):
    from heocr.docx.scan_lists import scan_items

    def paragraphs_for(blocks):
        joined = (block for block, _ in view_blocks(doc, blocks))
        yield from scan_items(blocks, joined)

    # Paragraph joining can remove or move an offset. Keep an anchored
    # paragraph intact and join the surrounding prose independently.
    start = 0
    for i, block in enumerate(doc.blocks):
        if block.note_refs:
            yield from paragraphs_for(doc.blocks[start:i])
            yield block
            start = i + 1
    yield from paragraphs_for(doc.blocks[start:])


def _body(doc: "Document", stories: Stories, scan: ScanLayout | None) -> str:
    from heocr.table_export import joined_tables  # it imports this module

    rtl = _document_rtl(doc)
    parts: list[str] = []
    wide = False
    previous: int | None = None
    page_break = False
    joined = joined_tables(doc)  # a table that goes on over the page is written once, where it starts
    body = [whole for block in _word_blocks(doc) if block.role in _INLINE_ROLES and (whole := joined.get(id(block), block)) is not None]
    notes = linked_notes(doc, body)
    _footnotes(stories, notes, rtl)
    page_margins = margins(doc, body)
    current = None
    around = _around(body, [""] * len(body), rtl)
    for block, near in zip(body, around):
        where = block.page if block.page is not None else block.slide
        if previous is not None and where is not None and where != previous:
            page_break = True
        previous = where if where is not None else previous
        if block.kind == "figure":
            continue
        table, landscape = _table(block, rtl, near, landscape=True, notes=notes) if block.kind == "table" else ("", False)
        if not table and (block.kind == "table" or not (_labelled(block) or _calls(block, notes))):
            continue
        incoming = page_margins.pop(block.page, None)
        if parts and (wide or landscape or incoming or (current and page_break)):
            _finish_section(parts, _section(rtl, wide, stories, current, scan))
            current = None
            page_break = False
        if incoming:
            current = incoming
        wide = landscape
        if table:
            if page_break and parts:
                parts.append(_paragraph("", rtl, page_break=True))
            parts.append(table)
        else:
            parts.extend(_block(block, rtl, page_break and bool(parts), around=near, notes=notes, scan=scan))
        page_break = False
    # Register the final page before collecting any still unplaced blocks.
    section = _section(rtl, wide, stories, current, scan)
    return _with_sections(doc, rtl, parts, stories, section, wide or bool(current))


def _mostly_hebrew(doc: "Document") -> bool:
    """Whether most letters of the body are Hebrew letters."""
    texts = []
    for block in doc.blocks:
        if block.role in _INLINE_ROLES:
            texts.append(block.text)
            texts.extend(c.text for row in (block.cells or []) for c in row)
    joined = " ".join(texts)
    hebrew = len(_HEBREW_LETTER.findall(joined))
    return hebrew > 0 and hebrew * 2 > hebrew + len(_LTR_LETTER.findall(joined))


def _with_sections(doc: "Document", rtl: bool, parts: list[str], stories: Stories,
                   sect: str, separate: bool) -> str:
    first = True
    hebrew = _mostly_hebrew(doc)
    remaining = [b for b in doc.blocks if b.role not in _INLINE_ROLES and id(b) not in stories.placed]
    numbers_only = all(b.role in ("header", "footer") and b.text.strip().isdigit() and not b.label for b in remaining)
    for role, title in _SECTIONS:
        if hebrew:
            title = HEBREW_TITLES[role]
        items = [b for b in remaining if b.role == role]
        written: list[str] = []
        prefixes = [f"[{b.note_id}] " if b.note_id and b.kind != "table" else "" for b in items]
        for block, prefix, near in zip(items, prefixes, _around(items, prefixes, rtl)):
            written.extend(_block(block, rtl, False, prefix, near))
        if written:
            # The sections start on a page of their own, after the body, and follow one another on it.
            if separate and not numbers_only:
                _finish_section(parts, sect)
                sect = _section(rtl, False, stories, None)
            new_page = first and bool(parts) and not separate and not numbers_only
            parts.append(_paragraph(title, rtl, style="heocrSection", page_break=new_page))
            separate = False
            parts.extend(written)
            first = False
    if not parts:
        parts.append(_paragraph("", rtl))
    # Word shows two tables with nothing between them as one: an empty paragraph keeps them apart.
    for i in range(len(parts) - 1, 0, -1):
        if parts[i].startswith("<w:tbl>") and parts[i - 1].startswith("<w:tbl>"):
            parts.insert(i, _paragraph("", rtl))
    return (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        f'<w:document xmlns:w="{_W}" xmlns:r="{_R}"><w:body>{"".join(parts)}{sect}</w:body></w:document>'
    )


# -- package parts -------------------------------------------------------------


def _scan_styles(layout: ScanLayout | None) -> str:
    if layout is None:
        return ""
    return "".join(
        f'<w:style w:type="paragraph" w:customStyle="1" w:styleId="{name}"><w:name w:val="{name}"/>'
        f'<w:basedOn w:val="Normal"/><w:next w:val="{name}"/><w:qFormat/>'
        f'<w:pPr><w:spacing w:after="0" w:line="{style.leading}" w:lineRule="atLeast"/></w:pPr>'
        f'<w:rPr><w:sz w:val="{style.size}"/><w:szCs w:val="{style.size}"/></w:rPr></w:style>'
        for name, style in layout.styles.items()
    )


def _styles(layout: ScanLayout | None = None) -> str:
    rfonts = f'<w:rFonts w:ascii="{FONT}" w:hAnsi="{FONT}" w:eastAsia="{FONT}" w:cs="{FONT}"/>'
    lang = '<w:lang w:val="en-US" w:eastAsia="en-US" w:bidi="he-IL"/>'
    headings = []
    for level, size in enumerate(HEADING_SIZES, start=1):
        headings.append(
            f'<w:style w:type="paragraph" w:styleId="Heading{level}"><w:name w:val="heading {level}"/>'
            '<w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:uiPriority w:val="9"/><w:qFormat/>'
            f'<w:pPr><w:keepNext/><w:keepLines/><w:spacing w:before="240" w:after="120"/><w:outlineLvl w:val="{level - 1}"/></w:pPr>'
            f'<w:rPr><w:b/><w:bCs/><w:sz w:val="{size}"/><w:szCs w:val="{size}"/></w:rPr></w:style>'
        )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        f'<w:styles xmlns:w="{_W}">'
        f"<w:docDefaults><w:rPrDefault><w:rPr>{rfonts}"
        f'<w:sz w:val="{SIZE}"/><w:szCs w:val="{SIZE}"/>{lang}</w:rPr></w:rPrDefault>'
        f'<w:pPrDefault><w:pPr><w:spacing w:after="120" w:line="276" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>'
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>'
        + _scan_styles(layout)
        + "".join(headings)
        + '<w:style w:type="paragraph" w:customStyle="1" w:styleId="heocrSection"><w:name w:val="heocr section"/>'
        '<w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:before="240" w:after="120"/></w:pPr>'
        '<w:rPr><w:b/><w:bCs/><w:sz w:val="28"/><w:szCs w:val="28"/></w:rPr></w:style>'
        '<w:style w:type="table" w:default="1" w:styleId="TableNormal"><w:name w:val="Normal Table"/><w:uiPriority w:val="99"/>'
        '<w:semiHidden/><w:tblPr><w:tblInd w:w="0" w:type="dxa"/><w:tblCellMar><w:top w:w="0" w:type="dxa"/>'
        '<w:left w:w="108" w:type="dxa"/><w:bottom w:w="0" w:type="dxa"/><w:right w:w="108" w:type="dxa"/></w:tblCellMar></w:tblPr></w:style>'
        '<w:style w:type="table" w:styleId="TableGrid"><w:name w:val="Table Grid"/><w:basedOn w:val="TableNormal"/>'
        '<w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/></w:pPr><w:tblPr><w:tblBorders>'
        + "".join(f'<w:{side} w:val="single" w:sz="4" w:space="0" w:color="auto"/>' for side in ("top", "left", "bottom", "right", "insideH", "insideV"))
        + "</w:tblBorders></w:tblPr></w:style>"
        "</w:styles>"
    )


def _settings() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        f'<w:settings xmlns:w="{_W}"><w:defaultTabStop w:val="720"/><w:characterSpacingControl w:val="doNotCompress"/>'
        '<w:compat><w:compatSetting w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" w:val="15"/></w:compat>'
        "</w:settings>"
    )


_CONTENT_TYPES = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
    f'<Types xmlns="{_CT}">'
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="xml" ContentType="application/xml"/>'
    f'<Override PartName="/word/document.xml" ContentType="{_MAIN}.document.main+xml"/>'
    f'<Override PartName="/word/styles.xml" ContentType="{_MAIN}.styles+xml"/>'
    f'<Override PartName="/word/settings.xml" ContentType="{_MAIN}.settings+xml"/>'
    "</Types>"
)
_ROOT_RELS = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
    f'<Relationships xmlns="{_PKG_REL}">'
    f'<Relationship Id="rId1" Type="{_REL}/officeDocument" Target="word/document.xml"/>'
    "</Relationships>"
)
_DOCUMENT_RELS = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
    f'<Relationships xmlns="{_PKG_REL}">'
    f'<Relationship Id="rId1" Type="{_REL}/styles" Target="styles.xml"/>'
    f'<Relationship Id="rId2" Type="{_REL}/settings" Target="settings.xml"/>'
    "</Relationships>"
)


def parts(doc: "Document") -> dict[str, str]:
    """The package's parts, by name, in the order they are written."""
    stories = Stories()
    scan = measure(doc)
    main = _body(doc, stories, scan)
    return {
        "[Content_Types].xml": _CONTENT_TYPES.replace("</Types>", "".join(stories.overrides) + "</Types>"),
        "_rels/.rels": _ROOT_RELS,
        "word/document.xml": main,
        "word/_rels/document.xml.rels": _DOCUMENT_RELS.replace("</Relationships>", "".join(stories.relationships) + "</Relationships>"),
        "word/styles.xml": _styles(scan),
        "word/settings.xml": _settings(),
        **stories.xml,
    }


def to_docx(doc: "Document") -> bytes:
    """The document as the bytes of a DOCX file."""
    out = BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as package:
        for name, xml in parts(doc).items():
            info = zipfile.ZipInfo(name, date_time=_FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            package.writestr(info, xml.encode("utf-8"))
    return out.getvalue()
