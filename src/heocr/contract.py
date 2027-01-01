"""The ``heocr_document.v1`` record: what was read, by which route, and what was not.

The JSON record is the source of truth. ``Document.text`` and ``Document.markdown``
are views of its blocks. Records carry no local path and no file name.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, NotRequired, TypedDict

SCHEMA_ID = "heocr_document.v1"

BLOCK_KINDS = ("text", "heading", "list_item", "table", "figure")
# "navigation": site menus, breadcrumbs and "skip to content" links (D4f); kept, out of the body flow.
# "notes": a slide's speaker notes (D4e).
ROLES = ("body", "header", "footer", "footnote", "endnote", "comment", "textbox", "navigation", "notes")
SOURCES = (
    "text_layer",
    "textutil",
    "office_xml",
    "converted_docx",
    "converted_xlsx",
    "converted_pptx",
    "html",
    "email",
    "ocr",
    "none"
)
PAGE_CLASSES = ("T1", "T2", "T3", "T4", "T5", "T6", "empty")
DIRECTIONS = ("rtl", "ltr")
BIDI_RUN_KINDS = ("run", "embedding", "override")
UNREAD_SCOPES = ("document", "page", "block", "line", "part_line")

# Strings that look like local filesystem locations. Provenance must stay path-free;
# document content (block text, cells) is content and is not path-checked.
LOCAL_PATH = re.compile(r"(\A(/|~/|[A-Za-z]:[\\/]|\\\\|file:))|(/(Users|home|tmp|private|var)/)")
# The OCR readings kept in a block's ``checks.number_readings``: content, like block text, so the
# path guard skips them. A reading of a digit run can start with a slash ("/2."), and the guard
# refused the whole record. Every other key of an entry, the model's name among them, is still checked.
READING_KEYS = ("first", "second", "replaced")
# The same for the repair log (what stood in the text and what stands there now: a "/" for a wrong "8"), a cached
# Word field's value, and a font map's letters and font name, which come from the file.
CONTENT_KEYS = {"links": ("href",), "repairs": ("from", "to"), "fields": ("value",), "font_maps": ("font", "map")}


def json_schema() -> dict[str, Any]:
    """``heocr_document.v1`` as a JSON Schema (draft 2020-12), shipped with the package.

    It describes every field a record may carry; objects are open, as a later v1 may add fields
    (docs/contract-v1.md). Rules that need the whole record, such as a page's index being its
    position, are checked by :func:`validate`, which a record passes before it is returned.
    """
    from importlib.resources import files

    return json.loads(files("heocr").joinpath("schemas", "heocr_document.v1.schema.json").read_text(encoding="utf-8"))


class ContractError(ValueError):
    """A record does not satisfy ``heocr_document.v1``."""


class BidiRun(TypedDict):
    start: int
    end: int
    direction: str
    kind: str


class CachedField(TypedDict):
    kind: str
    value: str


class PdfFormField(TypedDict):
    kind: str
    source: str
    label: str
    value: str | bool
    page: int
    bbox: list[float]
    name: NotRequired[str]
    display_value: NotRequired[str]


class Link(TypedDict):
    start: int
    end: int
    href: str


class NoteReference(TypedDict):
    kind: str
    id: str
    offset: int


class ListLabelSpan(TypedDict):
    start: int
    end: int


@dataclass
class Cell:
    text: str
    colspan: int = 1
    rowspan: int = 1
    flags: list[str] = field(default_factory=list)
    # OCR'd cells whose number was read by two models: each reading, {"model", "text", "confidence"}.
    readings: list[dict[str, Any]] | None = None
    _lines: Any = field(default=None, repr=False, compare=False)  # PDF layer cells: [text, bbox] per line, for number checks
    # The cell's own grid box in its table block's page coordinates.
    bbox: list[float] | None = None
    number_boxes: list[dict[str, Any]] | None = None
    normalized_number: dict[str, str] | None = field(default=None, kw_only=True)
    direction: str | None = field(default=None, kw_only=True)
    bidi_runs: list[BidiRun] | None = field(default=None, kw_only=True)
    note_refs: list[NoteReference] | None = field(default=None, kw_only=True)
    list_label_spans: list[ListLabelSpan] | None = field(default=None, kw_only=True)
    links: list[Link] = field(default_factory=list, kw_only=True)
    _scan_box: list[float] | None = field(default=None, repr=False, compare=False, kw_only=True)
    _scan_digits: tuple = field(default=(), repr=False, compare=False, kw_only=True)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"text": self.text}
        if self.colspan != 1:
            out["colspan"] = self.colspan
        if self.rowspan != 1:
            out["rowspan"] = self.rowspan
        if self.flags:
            out["flags"] = list(self.flags)
        if self.readings:
            out["readings"] = [dict(r) for r in self.readings]
        if self.normalized_number is not None:
            out["normalized_number"] = dict(self.normalized_number)
        if self.direction is not None:
            out["direction"] = self.direction
        if self.bidi_runs:
            out["bidi_runs"] = [dict(run) for run in self.bidi_runs]
        if self.links:
            out["links"] = [dict(link) for link in self.links]
        if self.note_refs:
            out["note_refs"] = [dict(ref) for ref in self.note_refs]
        if self.list_label_spans:
            out["list_label_spans"] = [dict(span) for span in self.list_label_spans]
        if self.bbox is not None:
            out["bbox"] = _round_box(self.bbox)
        boxes = _number_boxes_for_text(self.text, self.number_boxes)
        if boxes:
            out["number_boxes"] = boxes
        return out


@dataclass
class Line:
    """One physical line of a block, as read from a paged source."""

    text: str
    bbox: list[float]
    direction: str = "rtl"
    _pdf_punctuation: dict[int, str] = field(default_factory=dict, repr=False, compare=False)
    _pdf_brackets: dict[int, str] = field(default_factory=dict, repr=False, compare=False)  # beside numbers or Latin letters
    _brackets_settled: bool = field(default=False, repr=False, compare=False, kw_only=True)  # put right from their place in the line, as their glyphs confirm
    _form_mark_reading: tuple[str, str] | None = field(default=None, repr=False, compare=False)
    _form_grid_words: tuple[tuple[str, list[float]], ...] = field(default=(), repr=False, compare=False)
    _words: tuple[tuple[str, float], ...] = field(default=(), repr=False, compare=False)  # Tesseract's, with confidences, for a line model
    _scan_digits: tuple = field(default=(), repr=False, compare=False, kw_only=True)
    _inserted: bool = field(default=False, repr=False, compare=False)  # one of them was put in by another step (``OcrWord.inserted``)
    _scan_folio: bool = field(default=False, repr=False, compare=False, kw_only=True)  # line with a possible Hebrew folio
    _scan_verified: bool = field(default=False, repr=False, compare=False, kw_only=True)
    _raised: tuple = field(default=(), repr=False, compare=False)  # candidate raised numbers held until page order is final
    _before_note: str | None = field(default=None, repr=False, compare=False, kw_only=True)  # retain the reading for paragraph layout
    number_boxes: list[dict[str, Any]] | None = None
    flags: list[str] = field(default_factory=list)
    words: list[dict[str, Any]] | None = field(default=None, kw_only=True)
    _word_source: str | None = field(default=None, repr=False, compare=False, kw_only=True)

    def _align_words(self) -> None:
        """Carry scores for untouched whole words through later text repairs."""
        if not self.words or self._word_source is None or self._word_source == self.text:
            return
        from difflib import SequenceMatcher

        words = iter(self.words)
        word = next(words, None)
        kept = []
        spans = {m.span() for m in re.finditer(r"\S+", self.text)}
        for old, new, size in SequenceMatcher(None, self._word_source, self.text, autojunk=False).get_matching_blocks():
            while word is not None and word["start"] < old + size:
                start, end = word["start"], word["end"]
                moved = start + new - old, end + new - old
                if old <= start < end <= old + size and moved in spans:
                    kept.append({**word, "start": moved[0], "end": moved[1]})
                word = next(words, None)
        self.words = kept or None
        self._word_source = self.text

    def to_dict(self) -> dict[str, Any]:
        out = {"text": self.text, "bbox": _round_box(self.bbox), "direction": self.direction}
        if self.flags:
            out["flags"] = list(self.flags)
        boxes = _number_boxes_for_text(self.text, self.number_boxes)
        if boxes:
            out["number_boxes"] = boxes
        if self.words and _word_spans_match(self.words, self.text):
            out["words"] = self.words
        return out


@dataclass
class Block:
    kind: str
    text: str = ""
    role: str = "body"
    source: str = "none"
    tool: str = ""
    page: int | None = None
    bbox: list[float] | None = None
    level: int | None = None
    label: str | None = None
    note_id: str | None = None
    direction: str | None = None
    cells: list[list[Cell]] | None = None
    header_rows: int | None = field(default=None, kw_only=True)
    lines: list[Line] | None = None
    ocr: dict[str, Any] | None = None  # for source "ocr": engine, settings, status "unverified", confidence
    note_refs: list[NoteReference] | None = None
    fields: list[CachedField] | None = field(default=None, kw_only=True)
    bidi_runs: list[BidiRun] | None = field(default=None, kw_only=True)
    checks: dict[str, Any] | None = None  # second readings: {"numbers": checked, "agreed": agreed}
    repairs: list[dict[str, Any]] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    half: str | None = None  # a PDF spread split in two (D4c): "right" or "left", the page it belongs to
    slide: int | None = None  # PPTX (D4e): the slide's number as shown, from 1
    # Positions in the compact Excel grid, including axes covered entirely by a merge.
    _xlsx_hidden_axes: tuple[set[int], set[int]] | None = field(default=None, repr=False, compare=False, kw_only=True)
    _xlsx_hidden_comment: bool = field(default=False, repr=False, compare=False, kw_only=True)
    # XLSX positions in the copy views, with None for a gap inside a merge.
    _xlsx_copy_axes: tuple[tuple[int | None, ...], ...] | None = field(default=None, repr=False, compare=False, kw_only=True)
    _cell_repairs: Any = field(default=None, repr=False, compare=False)  # PDF tables: repairs made in cells, logged by the reader
    _scan_signature: Any = field(default=None, repr=False, compare=False)  # a scan table's ink, for heocr.pdf.scanlinks
    _pptx_list_intro: bool = field(default=False, repr=False, compare=False, kw_only=True)

    links: list[Link] = field(default_factory=list, kw_only=True)
    anchors: list[str] = field(default_factory=list, kw_only=True)

    def to_dict(self, index: int) -> dict[str, Any]:
        out: dict[str, Any] = {"id": f"b{index}", "kind": self.kind, "role": self.role}
        if self.kind == "table":
            out["cells"] = [[cell.to_dict() for cell in row] for row in (self.cells or [])]
        else:
            out["text"] = self.text
        for key in ("level", "label", "note_id", "direction", "page", "half", "slide", "header_rows"):
            value = getattr(self, key)
            if value is not None:
                out[key] = value
        if self.bbox is not None:
            out["bbox"] = _round_box(self.bbox)
        if self.lines is not None:
            out["lines"] = [line.to_dict() for line in self.lines]
        if self.ocr is not None:
            out["ocr"] = dict(self.ocr)
        if self.links:
            out["links"] = [dict(link) for link in self.links]
        if self.note_refs:
            out["note_refs"] = [dict(r) for r in self.note_refs]
        if self.anchors:
            out["anchors"] = list(self.anchors)
        if self.fields:
            out["fields"] = [dict(f) for f in self.fields]
        if self.bidi_runs:
            out["bidi_runs"] = [dict(run) for run in self.bidi_runs]
        if self.checks:
            out["checks"] = dict(self.checks)
        out["source"] = self.source
        out["tool"] = self.tool
        out["repairs"] = list(self.repairs)
        out["flags"] = sorted(set(self.flags))
        return out


@dataclass
class Page:
    index: int
    width: float
    height: float
    page_class: str
    route: str
    signals: dict[str, Any] = field(default_factory=dict)
    coverage: dict[str, Any] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    ink_unread: bool = field(default=False, repr=False, compare=False)  # for the reader's own decisions; not in the record
    letters_added: int = field(default=0, repr=False, compare=False)  # the same: letters and digits of ``ocr_short_text_recovered``

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "width": round(self.width, 2),
            "height": round(self.height, 2),
            "class": self.page_class,
            "route": self.route,
            "signals": dict(self.signals),
            "coverage": dict(self.coverage),
            "flags": sorted(set(self.flags)),
        }


# A cell spans at most this many columns or rows. Larger declared spans (hostile or broken input)
# are capped, and the cell is flagged span_capped; renderers clamp to it too.
MAX_SPAN = 1000


def cap_span(value: int, flags: list[str]) -> int:
    """``value`` within 1..MAX_SPAN; a capped span flags the cell ``span_capped``."""
    if value > MAX_SPAN:
        flags.append("span_capped")
        return MAX_SPAN
    return max(value, 1)


# Pages (PDF pages, image frames) read at most per document. Every page may cost an OCR run of
# seconds, so a document of tens of thousands of pages, hostile or merely huge, would run for
# hours. The rest are recorded as unread, in one entry, never dropped silently.
MAX_PAGES = 2000


def page_limit(doc: "Document", total: int) -> int:
    """The number of pages to read; records the rest as one unread entry and flags the document."""
    limit = doc._max_pages
    if total <= limit:
        return total
    doc.unread.append(Unread(scope="document", reason="page_limit", detail=f"pages {limit + 1}-{total} of {total} not read (max_pages={limit})"))
    doc.flags.append("page_limit_reached")
    return limit


_now = time.monotonic  # the clock of the per-document time limit (tests replace it)


def time_up(doc: "Document") -> bool:
    """Whether the document's time limit (``extract(time_limit=...)``) has passed; never without one."""
    return doc._deadline is not None and _now() >= doc._deadline


def time_left(doc: "Document") -> float | None:
    """Seconds left for an optional call, or None if there is no document limit."""
    return None if doc._deadline is None else max(0.0, doc._deadline - _now())


def time_limit_reached(doc: "Document", detail: str, *, scope: str = "document", page: int | None = None) -> None:
    """Record what the time limit left unread, and flag the document once."""
    doc.unread.append(Unread(scope=scope, reason="time_limit", page=page, detail=f"{detail}: the time limit of {doc._time_limit:g} s was reached"))
    if "time_limit_reached" not in doc.flags:
        doc.flags.append("time_limit_reached")


def pages_left_unread(doc: "Document", index: int, total: int) -> None:
    """Pages ``index``..``total - 1`` not read: the time limit was reached before page ``index``."""
    span = f"page {total}" if index == total - 1 else f"pages {index + 1}-{total}"
    time_limit_reached(doc, f"{span} of {total} not read")


@dataclass
class Unread:
    """Something the pipeline saw but did not read, and why. Never dropped silently."""

    scope: str
    reason: str
    _xlsx_hidden_sheet: bool = field(default=False, repr=False, compare=False, kw_only=True)
    page: int | None = None
    detail: str | None = None
    bbox: list[float] | None = None  # the unread region, in the page's coordinates
    readings: list[dict[str, Any]] | None = None  # number_possibly_missed: each model's reading of the region

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"scope": self.scope, "reason": self.reason}
        if self.page is not None:
            out["page"] = self.page
        if self.bbox is not None:
            out["bbox"] = _round_box(self.bbox)
        if self.detail is not None:
            out["detail"] = self.detail
        if self.readings:
            out["readings"] = [dict(r) for r in self.readings]
        return out


@dataclass
class Document:
    sha256: str
    size: int
    format: str
    format_evidence: str
    page_count: int | None = None
    pages: list[Page] = field(default_factory=list)
    blocks: list[Block] = field(default_factory=list)
    unread: list[Unread] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    components: dict[str, str] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=lambda: {"repairs": True})
    # Layout roles can reorder the structured record. Keep the original
    # blocks for the plain text view, without adding an extra payload.
    _plain_blocks: tuple[Block, ...] | None = field(default=None, repr=False, compare=False, kw_only=True)
    _literal_labels: bool = field(default=False, repr=False, compare=False, kw_only=True)
    _pptx_text_boxes: bool = field(default=False, repr=False, compare=False, kw_only=True)
    _pptx_hidden_slides: bool = field(default=False, repr=False, compare=False, kw_only=True)
    _xlsx_merge_spans: bool = field(default=False, repr=False, compare=False, kw_only=True)
    _xlsx_visible_only: bool = field(default=False, repr=False, compare=False, kw_only=True)
    _xlsx_split_tables: bool = field(default=False, repr=False, compare=False, kw_only=True)
    # Run-time only, never serialized: OCR settings and the engine found for this document.
    _ocr_settings: dict[str, Any] | None = field(default=None, repr=False, compare=False)
    _form_catalog: Any = field(default=None, repr=False, compare=False)
    _form_grid_recovery: bool = field(default=False, repr=False, compare=False)
    _docx_fields: bool = field(default=False, repr=False, compare=False)
    _join_form_pages: bool = field(default=False, repr=False, compare=False)
    _join_paragraphs: bool = field(default=False, repr=False, compare=False)  # the views regroup OCR lines into paragraphs (extract sets it)
    _ocr_engine: Any = field(default=None, repr=False, compare=False)
    _ocr_error: str | None = field(default=None, repr=False, compare=False)
    _ocr_engines: dict = field(default_factory=dict, repr=False, compare=False)  # ocr_model="auto": model -> engine
    _ocr_numbers: bool | str = field(default=True, repr=False, compare=False)  # whether the numbers of OCR pages are read a second time ("scans": not a photo's)
    _photo: bool = field(default=False, repr=False, compare=False)  # the page being read is a photo
    _keep_points: bool = field(default=False, repr=False, compare=False)  # preserve points, figures and speech punctuation on scans with hidden text
    _sheet_turn: int = field(default=0, repr=False, compare=False)  # the sure quarter turn of a page no number sheet was made of
    _order: str = field(default="", repr=False, compare=False)  # the order network's model file; empty: the rules order the page alone
    _route: Any = field(default=None, repr=False, compare=False)  # ocr_model="auto": the probe's state, then its decision
    _pointed_evidence: Any = field(default=None, repr=False, compare=False)  # default model: why pointed print was read with the pointed model
    _default_model: bool = field(default=False, repr=False, compare=False)  # the caller named no OCR model
    _pointed_pass: bool = field(default=False, repr=False, compare=False)  # default model: each OCR page is probed for pointed print (crnn.pointed_page)
    _pointed_probe: Any = field(default=None, repr=False, compare=False)  # the last ``read_page_lines`` page's pointed probe signal, for its page record
    _hybrid: Any = field(default=None, repr=False, compare=False)  # optional hosted page reader
    _crnn: Any = field(default=None, repr=False, compare=False)  # optional CPU line recognizer
    _handwriting: Any = field(default=None, repr=False, compare=False)  # optional handwriting route: Kraken, or whole-page lines (handwriting_page)
    _hw_diagnostics: dict | None = field(default=None, repr=False, compare=False)  # numeric stderr diagnostics only
    _first_reading: tuple | None = field(default=None, repr=False, compare=False)  # one page's whole-page print reading, by its image and engine, so it is not made again before the page's other turns
    _hw_turned_by_words: bool = field(default=False, repr=False, compare=False)  # the page's turn is one ``_words_turn`` found
    _layer_lines: Any = field(default=None, repr=False, compare=False)  # photo lines for a second reading of this scan only
    _hw_kept: dict | None = field(default=None, repr=False, compare=False)  # one page's whole-page handwriting readings, so none is made twice
    _hw_notebook: Any = field(default=None, repr=False, compare=False)  # full ruled notebook pages only
    _hw_manuscript: Any = field(default=None, repr=False, compare=False)  # default manuscript page route (guarded)
    _hw_page_auto: Any = field(default=None, repr=False, compare=False)  # page-level routing to handwriting_page (mode auto)
    _handwriting_lines: bool = field(default=False, repr=False, compare=False)  # one-line images may go to the handwriting reader (0.4.8.4)
    _handwriting_auto_line: bool = field(default=False, repr=False, compare=False)
    _handwriting_nc: Any = field(default=None, repr=False, compare=False)  # opt-in non-commercial line reader: True (released) or a local bundle folder
    _handwriting_nc_line: bool = field(default=False, repr=False, compare=False)  # caller declares a single handwritten line
    _handwriting_nc_half_char_lm: bool = field(default=False, repr=False, compare=False)
    _table_proposer: Any = field(default=None, repr=False, compare=False)  # optional TableFormer proposer (D3g)
    _pdf_inline_brackets: bool = field(default=False, repr=False, compare=False, kw_only=True)
    _pdf_body: Any = field(default=None, repr=False, compare=False)  # the PDF's bytes, kept only for the proposer
    _convert_settings: dict[str, Any] | None = field(default=None, repr=False, compare=False)  # LibreOffice: cmd, timeout
    _max_pages: int = field(default=MAX_PAGES, repr=False, compare=False)  # pages read at most
    _time_limit: float | None = field(default=None, repr=False, compare=False)  # seconds for the whole document
    _deadline: float | None = field(default=None, repr=False, compare=False)  # _now() value when it runs out
    _progress: Any = field(default=None, repr=False, compare=False)  # heocr.progress.Reporter, when the caller wants to know
    _number_engine: Any = field(default=None, repr=False, compare=False)  # the second reading of numbers (eng)
    _number_error: str | None = field(default=None, repr=False, compare=False)
    _font_codes: dict = field(default_factory=dict, repr=False, compare=False)  # (font, letter) -> code
    _shifted_fonts: dict = field(default_factory=dict, repr=False, compare=False)  # font -> "latin1" | "pua" (cp1255_shifted_font)
    _regions_read: dict = field(default_factory=dict, repr=False, compare=False)  # image digest -> its first region OCR (repeated images)
    _rtl: bool = field(default=True, repr=False, compare=False)  # the document's direction (PDF tables)
    # font_private_use_by_ocr: the maps learned for this document, with their evidence (no text).
    font_maps: list[dict[str, Any]] = field(default_factory=list)
    form_fields: list[PdfFormField] = field(default_factory=list, kw_only=True)

    # -- views -------------------------------------------------------------
    @property
    def text(self) -> str:
        from heocr.render import to_text

        return to_text(self)

    @property
    def markdown(self) -> str:
        from heocr.render import to_markdown

        return to_markdown(self)

    def to_hocr(self, source: str | os.PathLike[str] | bytes | None = None) -> str:
        """hOCR XHTML. Pass the original path or bytes for ink-fitted word boxes."""
        from heocr.layout_export import to_hocr

        return to_hocr(self, source)

    def to_alto(self, source: str | os.PathLike[str] | bytes | None = None) -> str:
        """ALTO 4.4 XML. Pass the original path or bytes for ink-fitted word boxes."""
        from heocr.layout_export import to_alto

        return to_alto(self, source)

    def to_docx(self) -> bytes:
        """The document as a Word file (DOCX): its bytes. See :func:`heocr.write_docx`."""
        from heocr.docx.writer import to_docx

        return to_docx(self)

    def to_xlsx(self) -> bytes:
        """The document's tables as an Excel workbook (XLSX), one sheet per table: its bytes. See
        :mod:`heocr.table_export`."""
        from heocr.table_export import to_xlsx

        return to_xlsx(self)

    def tables_csv(self) -> list[str]:
        """Each table as CSV text, in reading order. See :mod:`heocr.table_export`."""
        from heocr.table_export import tables, to_csv

        return [to_csv(block) for block in tables(self)]

    def to_forms(self, *, join_pages: bool = False) -> list[dict[str, Any]]:
        """Infer form structure and optionally join explicitly continued sections."""
        from heocr.form_export import export

        return export(self, join_pages=join_pages or self._join_form_pages)

    # -- record ------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        from heocr import __version__
        from heocr.models import component_aliases, missing_readers

        components = self.components.copy()
        if any("reading_order_network" in page.flags for page in self.pages):
            pin = self.options.get("reading_order", {}).get("model_sha256")
            if pin:
                components["reading_order:order.onnx"] = f"sha256:{pin}"
        document: dict[str, Any] = {
            "sha256": self.sha256,
            "bytes": self.size,
            "format": self.format,
            "format_evidence": self.format_evidence,
        }
        if self.page_count is not None:
            document["page_count"] = self.page_count
        payload = {
            "schema": SCHEMA_ID,
            "producer": {
                "name": "heocr",
                "version": __version__,
                "components": dict(sorted(component_aliases(components).items())),
            },
            "document": document,
            "options": dict(self.options),
            "pages": [page.to_dict() for page in self.pages],
            "blocks": [block.to_dict(i) for i, block in enumerate(self.blocks)],
            "unread": [item.to_dict() for item in self.unread],
            "flags": sorted(set(self.flags)),
        }
        if missing := missing_readers(self.flags):
            payload["producer"]["missing_readers"] = missing
        if self.font_maps:
            payload["font_maps"] = [dict(m) for m in self.font_maps]
        if self.form_fields:
            payload["form_fields"] = [{**item, "bbox": _round_box(item["bbox"])} for item in self.form_fields]
        errors = validate(payload)
        if errors:
            raise ContractError("; ".join(errors))
        return payload

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def _round_box(box: list[float]) -> list[float]:
    return [round(float(v), 2) for v in box]


# -- validation ----------------------------------------------------------------


def _path_like(value: Any, where: str):
    if isinstance(value, str):
        if LOCAL_PATH.search(value):
            yield where
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _path_like(item, f"{where}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _path_like(item, f"{where}[{index}]")


def _without_content(entries: Any, keys: tuple[str, ...]) -> Any:
    """The entries of a list without the keys that hold document text, for the path guard."""
    if not isinstance(entries, list):
        return entries
    return [{key: value for key, value in entry.items() if key not in keys} if isinstance(entry, dict) else entry for entry in entries]


def _without_readings(checks: Any) -> Any:
    """Keep machine metadata for the path guard, excluding copied document text."""
    if not isinstance(checks, dict):
        return checks
    filtered = dict(checks)
    for name, text_keys in (("number_readings", READING_KEYS), ("figures_unconfirmed", {"text"}), ("form_fields", {"label", "value"})):
        if name in checks:
            filtered[name] = _without_content(checks[name], text_keys)
    return filtered


def _is_box(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 4
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value)
        and value[2] >= value[0]
        and value[3] >= value[1]
    )


def _is_pdf_form_field(item: Any, page_count: int) -> bool:
    if not isinstance(item, dict):
        return False
    kind, source = item.get("kind"), item.get("source")
    page, box, value = item.get("page"), item.get("bbox"), item.get("value")
    return (
        (source == "acroform" and kind in ("text", "checkbox", "radio", "dropdown")
         or source == "flattened" and kind == "text")
        and isinstance(item.get("label"), str) and bool(item["label"].strip())
        and (isinstance(value, bool) if kind == "checkbox" else isinstance(value, str))
        and type(page) is int and 0 <= page < page_count
        and _is_box(box) and box[0] < box[2] and box[1] < box[3]
        and all(key not in item or isinstance(item[key], str) for key in ("name", "display_value"))
    )


def _number_boxes_for_text(text: str, boxes: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Drop stale evidence after a text repair and round using the record frame."""
    kept = []
    for item in boxes or []:
        box = _round_box(item["bbox"])
        if text[item["start"]:item["end"]] == item["text"] and box[0] < box[2] and box[1] < box[3]:
            kept.append({**item, "bbox": box})
    return kept


def _is_number_boxes(value: Any, text: str) -> bool:
    if not isinstance(value, list) or not isinstance(text, str):
        return False
    previous_end = 0
    for item in value:
        if not isinstance(item, dict):
            return False
        start, end, box = item.get("start"), item.get("end"), item.get("bbox")
        if not (type(start) is int and type(end) is int and previous_end <= start < end <= len(text)
                and item.get("text") == text[start:end] and _is_box(box)
                and box[0] < box[2] and box[1] < box[3]):
            return False
        previous_end = end
    return True


_LETTER_SCORE_KEYS = ("letter_confidences", "letter_margins", "letter_blank_confidences")


def _word_spans_match(words: list, text: str) -> bool:
    """Check sorted, disjoint confidence spans against the current line."""
    spans = {match.span() for match in re.finditer(r"\S+", text)}
    stop = 0
    for word in words:
        if not isinstance(word, dict):
            return False
        start, end = word.get("start"), word.get("end")
        if (type(start) is not int or type(end) is not int or start < stop
                or (start, end) not in spans or word.get("text") != text[start:end]):
            return False
        stop = end
    return True


def _is_word_confidence(words: Any, text: str) -> bool:
    if not isinstance(words, list) or not _word_spans_match(words, text):
        return False
    for word in words:
        for key in _LETTER_SCORE_KEYS:
            values = word.get(key)
            if (not isinstance(values, list) or len(values) != len(word["text"])
                    or not all(type(v) in (int, float) and 0 <= v <= 100 for v in values)):
                return False
        if (type(word.get("confidence")) not in (int, float)
                or word["confidence"] != min(word["letter_confidences"])):
            return False
        if "alternative" in word and (not isinstance(word["alternative"], str)
                or not re.fullmatch(r"\S+", word["alternative"]) or word["alternative"] == word["text"]):
            return False
    return True


def _is_bidi_runs(value: Any, text: Any) -> bool:
    if not isinstance(value, list) or not isinstance(text, str):
        return False
    previous = 0
    for run in value:
        if not isinstance(run, dict) or run.get("direction") not in DIRECTIONS or run.get("kind") not in BIDI_RUN_KINDS:
            return False
        start, end = run.get("start"), run.get("end")
        if type(start) is not int or type(end) is not int or not previous <= start < end <= len(text):
            return False
        previous = start
    return True


def _is_cached_fields(value: Any) -> bool:
    return isinstance(value, list) and all(
        isinstance(item, dict) and item.get("kind") in ("PAGE", "NUMPAGES")
        and isinstance(item.get("value"), str) and bool(item["value"].strip())
        for item in value
    )


def _is_list_label_spans(value: Any, text: Any) -> bool:
    if not isinstance(value, list) or not isinstance(text, str):
        return False
    previous_end = 0
    for span in value:
        if not isinstance(span, dict):
            return False
        start, end = span.get("start"), span.get("end")
        if type(start) is not int or type(end) is not int or not previous_end <= start < end <= len(text):
            return False
        previous_end = end
    return True


def _is_links(value, text):
    return isinstance(value, list) and isinstance(text, str) and all(
        isinstance(link, dict) and isinstance(link.get("href"), str)
        and link["href"].lower().startswith(("https://", "http://", "mailto:", "#epub"))
        and type(link.get("start")) is int and type(link.get("end")) is int
        and 0 <= link["start"] < link["end"] <= len(text) for link in value
    )


def _is_note_refs(value: Any, text: Any) -> bool:
    return isinstance(text, str) and isinstance(value, list) and all(
        isinstance(ref, dict)
        and ref.get("kind") in ("footnote", "endnote")
        and type(ref.get("offset")) is int
        and 0 <= ref["offset"] <= len(text)
        and ("id" not in ref or isinstance(ref["id"], str))
        for ref in value
    )


def _strings(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def validate(payload: Any) -> list[str]:
    """Return the list of contract violations in a ``heocr_document.v1`` payload."""
    errors: list[str] = []
    if not isinstance(payload, dict):
        return ["record is not an object"]
    if payload.get("schema") != SCHEMA_ID:
        errors.append(f"schema must be {SCHEMA_ID!r}")
    producer = payload.get("producer")
    if not isinstance(producer, dict) or producer.get("name") != "heocr" or not isinstance(
        producer.get("version"), str
    ):
        errors.append("producer must name heocr and its version")
    document = payload.get("document")
    if not isinstance(document, dict):
        errors.append("document must be an object")
        document = {}
    sha = document.get("sha256")
    if not (isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha)):
        errors.append("document.sha256 must be 64 lowercase hex digits")
    if not isinstance(document.get("bytes"), int) or document.get("bytes", -1) < 0:
        errors.append("document.bytes must be a non-negative integer")
    for key in ("format", "format_evidence"):
        if not isinstance(document.get(key), str) or not document.get(key):
            errors.append(f"document.{key} must be a non-empty string")
    for key in ("name", "path", "filename", "file"):
        if key in document:
            errors.append(f"document.{key} is not allowed: records carry no file names or paths")

    options = payload.get("options", {})
    if not isinstance(options, dict) or not isinstance(options.get("repairs", True), bool):
        errors.append("options must be an object, with a boolean repairs")
    elif "ocr" in options and not (options["ocr"] is False or isinstance(options["ocr"], dict)):
        errors.append("options.ocr must be false or an object")
    elif "max_pages" in options and not (isinstance(options["max_pages"], int) and not isinstance(options["max_pages"], bool) and options["max_pages"] > 0):
        errors.append("options.max_pages must be a positive integer")
    elif "time_limit" in options and not (
        isinstance(options["time_limit"], (int, float)) and not isinstance(options["time_limit"], bool) and math.isfinite(options["time_limit"]) and options["time_limit"] > 0
    ):
        errors.append("options.time_limit must be a positive number of seconds")
    elif "convert" in options and not (options["convert"] is False or isinstance(options["convert"], dict)):
        errors.append("options.convert must be false or an object")
    elif options.get("check_numbers", False) not in (False, "suspect", "tables", "all"):
        errors.append("options.check_numbers must be 'suspect', 'tables', 'all' or false")
    elif options.get("text_form", "nfc") not in ("nfc", "unicode"):
        errors.append("options.text_form must be 'nfc' or 'unicode' when present")

    pages = payload.get("pages")
    if not isinstance(pages, list):
        errors.append("pages must be a list")
        pages = []
    for i, page in enumerate(pages):
        where = f"pages[{i}]"
        if not isinstance(page, dict):
            errors.append(f"{where} is not an object")
            continue
        if page.get("index") != i:
            errors.append(f"{where}.index must be {i}")
        if page.get("class") not in PAGE_CLASSES:
            errors.append(f"{where}.class must be one of {PAGE_CLASSES}")
        if not isinstance(page.get("route"), str):
            errors.append(f"{where}.route must be a string")
        for key in ("signals", "coverage"):
            if not isinstance(page.get(key), dict):
                errors.append(f"{where}.{key} must be an object")
        if not _strings(page.get("flags")):
            errors.append(f"{where}.flags must be a list of strings")

    blocks = payload.get("blocks")
    if not isinstance(blocks, list):
        errors.append("blocks must be a list")
        blocks = []
    for i, block in enumerate(blocks):
        where = f"blocks[{i}]"
        if not isinstance(block, dict):
            errors.append(f"{where} is not an object")
            continue
        if block.get("id") != f"b{i}":
            errors.append(f"{where}.id must be 'b{i}'")
        if block.get("kind") not in BLOCK_KINDS:
            errors.append(f"{where}.kind must be one of {BLOCK_KINDS}")
        if block.get("role") not in ROLES:
            errors.append(f"{where}.role must be one of {ROLES}")
        if block.get("source") not in SOURCES:
            errors.append(f"{where}.source must be one of {SOURCES}")
        if not isinstance(block.get("tool"), str):
            errors.append(f"{where}.tool must be a string")
        if block.get("kind") == "table":
            cells = block.get("cells")
            if not isinstance(cells, list) or not all(
                isinstance(row, list) and all(isinstance(c, dict) and isinstance(c.get("text"), str) for c in row)
                for row in cells
            ):
                errors.append(f"{where}.cells must be rows of cells with text")
            for row in cells if isinstance(cells, list) else []:
                for c in row if isinstance(row, list) else []:
                    if isinstance(c, dict) and "bbox" in c and not _is_box(c["bbox"]):
                        errors.append(f"{where}.cells bbox must be [x0, y0, x1, y1]")
                    readings = c.get("readings") if isinstance(c, dict) else None
                    if readings is not None and not (
                        isinstance(readings, list)
                        and all(isinstance(r, dict) and isinstance(r.get("model"), str) and isinstance(r.get("text"), str) for r in readings)
                    ):
                        errors.append(f"{where}.cells readings must be objects with a model and a text")
                    if isinstance(c, dict) and "number_boxes" in c and not _is_number_boxes(c["number_boxes"], c.get("text", "")):
                        errors.append(f"{where}.cells number_boxes must match sorted text spans and have nonempty boxes")
                    if isinstance(c, dict) and "direction" in c and c["direction"] not in DIRECTIONS:
                        errors.append(f"{where}.cells direction must be one of {DIRECTIONS}")
                    if isinstance(c, dict) and "bidi_runs" in c and not _is_bidi_runs(c["bidi_runs"], c.get("text")):
                        errors.append(f"{where}.cells bidi_runs must be sorted spans inside the text")
                    if isinstance(c, dict) and "links" in c and not _is_links(c["links"], c.get("text")):
                        errors.append(f"{where}.cells links must have a destination and a span inside the text")
                    if isinstance(c, dict) and "note_refs" in c and not _is_note_refs(c["note_refs"], c.get("text")):
                        errors.append(f"{where}.cells note_refs must have a kind and an offset inside the text")
                    if isinstance(c, dict) and "list_label_spans" in c and not _is_list_label_spans(c["list_label_spans"], c.get("text")):
                        errors.append(f"{where}.cells list_label_spans must be sorted nonoverlapping spans inside the text")
        elif not isinstance(block.get("text"), str):
            errors.append(f"{where}.text must be a string")
        if "header_rows" in block:
            headers = block["header_rows"]
            cells = block.get("cells")
            if not (block.get("kind") == "table" and isinstance(cells, list)
                    and type(headers) is int and 1 <= headers <= len(cells)):
                errors.append(f"{where}.header_rows must count one or more leading table rows")
        if "slide" in block and not (isinstance(block["slide"], int) and not isinstance(block["slide"], bool) and block["slide"] >= 1):
            errors.append(f"{where}.slide must be a positive integer")
        if "half" in block and block["half"] not in ("right", "left"):
            errors.append(f"{where}.half must be 'right' or 'left'")
        if "direction" in block and block["direction"] not in DIRECTIONS:
            errors.append(f"{where}.direction must be one of {DIRECTIONS}")
        if "page" in block and not (isinstance(block["page"], int) and 0 <= block["page"] < max(len(pages), 1)):
            errors.append(f"{where}.page must index pages")
        if "bbox" in block and not _is_box(block["bbox"]):
            errors.append(f"{where}.bbox must be [x0, y0, x1, y1]")
        for line in block.get("lines", []) or []:
            if not (isinstance(line, dict) and isinstance(line.get("text"), str) and _is_box(line.get("bbox"))):
                errors.append(f"{where}.lines must have text and bbox")
                break
            if "number_boxes" in line and not _is_number_boxes(line["number_boxes"], line["text"]):
                errors.append(f"{where}.lines number_boxes must match sorted text spans and have nonempty boxes")
            if "words" in line and not _is_word_confidence(line["words"], line["text"]):
                errors.append(f"{where}.lines words must match the line and carry 0–100 confidence scores")
        if block.get("source") == "ocr" and not (isinstance(block.get("ocr"), dict) and block["ocr"].get("status") == "unverified"):
            errors.append(f"{where}.ocr must be an object with status 'unverified' for OCR text")
        if "bidi_runs" in block and not _is_bidi_runs(block["bidi_runs"], block.get("text")):
            errors.append(f"{where}.bidi_runs must be sorted spans inside the text")
        if "links" in block and not _is_links(block["links"], block.get("text")):
            errors.append(f"{where}.links must have a destination and a span inside the text")
        if "note_refs" in block and not _is_note_refs(block["note_refs"], block.get("text", "")):
            errors.append(f"{where}.note_refs must have a kind and an offset inside the text")
        if "fields" in block and not _is_cached_fields(block["fields"]):
            errors.append(f"{where}.fields must have supported kinds and nonempty cached values")
        if not isinstance(block.get("repairs"), list):
            errors.append(f"{where}.repairs must be a list")
        if not _strings(block.get("flags")):
            errors.append(f"{where}.flags must be a list of strings")

    unread = payload.get("unread")
    if not isinstance(unread, list):
        errors.append("unread must be a list")
        unread = []
    for i, item in enumerate(unread):
        if not (isinstance(item, dict) and item.get("scope") in UNREAD_SCOPES and isinstance(item.get("reason"), str)):
            errors.append(f"unread[{i}] must have a scope in {UNREAD_SCOPES} and a reason")
        elif "bbox" in item and not _is_box(item["bbox"]):
            errors.append(f"unread[{i}].bbox must be [x0, y0, x1, y1]")
        if isinstance(item, dict) and "readings" in item and not (
            isinstance(item["readings"], list)
            and all(isinstance(r, dict) and isinstance(r.get("model"), str) and isinstance(r.get("text"), str) for r in item["readings"])
        ):
            errors.append(f"unread[{i}].readings must be objects with a model and a text")
    if not _strings(payload.get("flags")):
        errors.append("flags must be a list of strings")
    for i, entry in enumerate(payload.get("font_maps", [])):
        if not (isinstance(entry, dict) and isinstance(entry.get("font"), str) and isinstance(entry.get("map"), dict)):
            errors.append(f"font_maps[{i}] must have a font and a map")
    fields = payload.get("form_fields", [])
    if not isinstance(fields, list) or any(not _is_pdf_form_field(item, len(pages)) for item in fields):
        errors.append("form_fields must have supported kinds, labels, typed values and page boxes")

    # Provenance must be path-free. Block text and cells are content, not provenance; so are the values in CONTENT_KEYS.
    provenance = {key: value for key, value in payload.items() if key != "blocks"}
    if isinstance(fields, list) and "form_fields" in provenance:
        provenance["form_fields"] = [
            {key: value for key, value in item.items() if key not in {"label", "name", "value", "display_value"}}
            if isinstance(item, dict) else item for item in fields
        ]
    if isinstance(provenance.get("unread"), list):  # a reading is the page's content, like block text
        provenance["unread"] = [
            {**item, "readings": [{k: v for k, v in r.items() if k != "text"} if isinstance(r, dict) else r for r in item["readings"]]}
            if isinstance(item, dict) and isinstance(item.get("readings"), list) else item
            for item in provenance["unread"]
        ]
    if "font_maps" in provenance:
        provenance["font_maps"] = _without_content(provenance["font_maps"], CONTENT_KEYS["font_maps"])
    provenance["blocks"] = [
        {key: _without_readings(value) if key == "checks" else _without_content(value, CONTENT_KEYS.get(key, ())) for key, value in block.items() if key not in ("text", "cells", "lines", "label")}
        for block in blocks
        if isinstance(block, dict)
    ]
    for where in _path_like(provenance, "record"):
        errors.append(f"{where} looks like a local filesystem path")
    return errors
