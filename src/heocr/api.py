"""``heocr.extract``: one call, any document."""

from __future__ import annotations

import hashlib
import math
import os
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from functools import partial
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from heocr import contract, progress as _progress
from heocr.contract import MAX_PAGES, Document, Unread
from heocr.convert import CONVERSIONS, CONVERT_TIMEOUT
from heocr.handwriting import HandwritingConfig, HandwritingReader
from heocr.handwriting_page import AUTO_SEGMENTERS, HandwritingPageConfig, HandwritingPageReader, manuscript_config
from heocr.identify import identify
from heocr.ocr import routes
from heocr.ocr.routes import FAST_MIX_DOC_V1, FAST_MIX_PROFILES, FAST_MIX_TABLE_PROFILES, FAST_MIX_V2
from heocr.ocr.tesseract import DEFAULT_LANG, DEFAULT_PSM, _temporary_models, check_settings
from heocr.ocr.vlm import ARMS as VLM_ARMS, VlmConfig
from heocr.progress import Progress, Reporter
from heocr.tableformer import TableFormerSession

if TYPE_CHECKING:
    from heocr.form_registration import FormCatalog

class _DefaultModel(str):
    """The value of ``ocr_model`` when the caller names none. It equals the plain string, but ``extract`` can tell
    it from the same words typed by the caller: only the default may fall back to stock Tesseract when the model
    is missing, and only the default is replaced by ``FIXED_PROFILE_MODEL`` for the options below."""

    __slots__ = ()


# The default OCR model: HeOCR's modern-documents model (``heocr_modern_measured``), the same as the command line's.
# When its file is not installed, stock Tesseract reads instead, and the document says so.
DEFAULT_MODEL = _DefaultModel("modern-documents")
# The model the fixed profiles, the capture router and the phone specialist build on, and what they check ``ocr_model``
# against. With the default ``ocr_model`` and one of those options, this is the model that reads (as it was before
# the default changed, and as the command line passes it).
FIXED_PROFILE_MODEL = "heocr_modern_v1"
# Short names for models.
MODEL_ALIASES = {"modern": "heocr_modern_v1", "oldprint": "heocr_oldprint_v1"}
# ``ocr_model`` values that read with stock Tesseract ``ocr_lang`` (the escape hatch from the default).
STOCK_MODELS = ("heb", "stock")

PHOTO_PREPROCESS_MODES = ("gray-otsu", "gray-otsu-dpi-retry")

IMAGE_FORMATS = ("png", "jpeg", "tiff", "gif", "bmp", "jp2", "webp")
# Inputs above this size are refused before parsing. Real tender documents are far smaller.
MAX_FILE_BYTES = 512 * 1024**2

Reader = Callable[[bytes, Document], None]
Source = str | os.PathLike[str] | bytes


def _source_bytes(source: Source) -> bytes:
    if isinstance(source, (bytes, bytearray, memoryview)):
        body = bytes(source)
    else:
        path = Path(source)
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            raise ValueError(f"input is {size} bytes; the limit is {MAX_FILE_BYTES}")
        body = path.read_bytes()
    if len(body) > MAX_FILE_BYTES:
        raise ValueError(f"input is {len(body)} bytes; the limit is {MAX_FILE_BYTES}")
    return body


def _readers() -> dict[str, Reader]:
    """Formats with a route, mapped to the reader that fills a Document in place."""
    from heocr.convert import CONVERSIONS, read_converted
    from heocr.docx.reader import read_docx
    from heocr.htmlread import read_html
    from heocr.images import read_image
    from heocr.pdf.reader import read_pdf
    from heocr.pptx import read_pptx
    from heocr.xlsx import read_xlsx

    return {"docx": read_docx, "pdf": read_pdf, "html": read_html, "xlsx": read_xlsx, "pptx": read_pptx, **{fmt: read_converted for fmt in CONVERSIONS}, **{fmt: read_image for fmt in IMAGE_FORMATS}}


def extract(
    source: Source,
    *,
    repairs: bool = True,
    ocr: bool = True,
    ocr_lang: str = DEFAULT_LANG,
    ocr_psm: int = DEFAULT_PSM,
    tesseract: str | Sequence[str] | None = None,
    ocr_model: str | None = DEFAULT_MODEL,
    ocr_pointed: bool | Literal["fullypointed"] = True,
    handwriting_lines: bool = True,
    handwriting_auto_page: bool = True,
    handwriting_auto_line: bool = False,
    handwriting_nc: bool | str | Path | None = None,
    handwriting_nc_line: bool = False,
    handwriting_nc_half_char_lm: bool = False,
    reading_order: str = "network",
    pdf_inline_brackets: bool = True,
    ocr_router: str | None = None,
    ocr_category: str | None = None,
    ocr_specialist_config: str | os.PathLike[str] | None = None,
    ocr_layout: str | None = None,
    ocr_old_print_model: str | os.PathLike[str] | None = None,
    ocr_hybrid: str | None = None,
    ocr_hybrid_old_print: bool = False,
    ocr_hybrid_confidence: float | None = None,
    ocr_hybrid_max_usd: str | Decimal | None = None,
    ocr_capture_type: str | None = None,
    ocr_line_v6: str | os.PathLike[str] | None = None,
    ocr_line_batch: bool = False,
    ocr_number_batch: bool = False,
    photo_preprocess: str | None = None,
    ocr_phone_geometry: bool = False,
    ocr_phone_tables: bool = False,
    ocr_scan_tables: bool | None = None,
    ocr_phone_max_edge: int | None = None,
    profile: str | None = None,
    ocr_phone_latin_edges: bool = False,
    ocr_oblique_rivok: bool = False,
    ocr_issuer_staggered_lanes: bool = False,
    ocr_footer_order: bool = False,
    ocr_note_order: bool = True,
    ocr_boundary_punctuation: bool = False,
    ocr_numeric_alternatives: bool | None = None,
    ocr_rtl_number_commas: bool = False,
    ocr_official_order: bool | None = None,
    ocr_ink_gap_split: bool | None = None,
    ocr_verified_gutters: bool = False,
    ocr_gutter_reread: bool = False,
    ocr_wrapped_rule_tables: bool | None = None,
    ocr_retry_empty: bool = False,
    ocr_straighten_photos: bool = False,
    ocr_flag_numbers: bool = False,
    ocr_drop_leaders: bool = False,
    ocr_print_dot_leaders: bool | None = None,
    ocr_tick_boxes: bool | None = None,
    ocr_digit_boxes: bool | None = None,
    ocr_under_stamps: bool | str | None = None,
    ocr_recover_lines: bool = True,
    ocr_try_turns: bool | None = None,
    ocr_table_turns: bool = False,
    ocr_numeric_grid: bool | None = None,
    ocr_numeric_headers: bool | None = None,
    ocr_numeric_lattice: str | os.PathLike[str] | None = None,
    ocr_numeric_lattice_sha256: str | None = None,
    ocr_photo_pieces: bool | None = None,
    ocr_line_reader: bool | None = None,
    document_roles: bool = True,
    running_lines: bool = False,
    page_folios: bool = False,
    join_page_sentences: bool = False,
    footnote_zones: bool = True,
    pdf_wide_lists: bool = True,
    pdf_tagged_headings: bool = False,
    docx_fields: bool = True,
    literal_labels: bool = False,
    phone_model: str | os.PathLike[str] | None = None,
    phone_model_sha256: str | None = None,
    force_ocr: bool = False,
    crnn_model: str | os.PathLike[str] | None = None,
    crnn_sha256: str | None = None,
    crnn_convention: str | None = None,
    nakdan_model: str | os.PathLike[str] | None = None,
    nakdan_sha256: str | None = None,
    crnn_word_confidence: bool = False,
    handwriting: HandwritingConfig | HandwritingPageConfig | None = None,
    vlm: VlmConfig | str | None = "auto",
    check_numbers: str | bool | None = None,
    form_fields: bool = False,
    form_templates: str | os.PathLike[str] | FormCatalog | None = None,
    form_acceptance: bool = True,
    form_scan_marks: bool = False,
    form_grid_recovery: bool = False,
    convert: bool = True,
    soffice: str | Sequence[str] | None = None,
    convert_timeout: float | None = None,
    max_pages: int = MAX_PAGES,
    time_limit: float | None = None,
    tables: str | None = None,
    tables_models: str | os.PathLike[str] | TableFormerSession | None = None,
    join_tables: bool = False,
    join_paragraphs: bool = True,
    pptx_text_boxes: bool = True,
    pptx_hidden_slides: bool = False,
    xlsx_merge_spans: bool = False,
    xlsx_split_tables: bool = False,
    xlsx_visible_only: bool = False,
    text_form: str = "as_read",
    progress: Callable[[Progress], object] | None = None,
    _ocr_fallback_to_stock: bool = False,
) -> Document:
    """Read a document and return its ``heocr_document.v1`` record.

    ``source`` is a file path or the file's bytes. The format is decided from the
    content, never from the file name, and the file name is not recorded.
    With ``xlsx_visible_only=True``, the text and Markdown views omit hidden
    Excel sheets, rows and columns. The record still contains their values.

    ``literal_labels=True`` keeps the original DOCX and PPTX Markdown view,
    with literal list labels and only explicitly designated headings.

    ``repairs=False`` turns every repair rule off (``heocr.repairs``): the output is then
    the extracted text, byte for byte.

    ``ocr`` runs the OCR route on pages and regions that need it, through stock Tesseract
    when it is installed (``heocr.ocr.tesseract``): ``ocr_lang`` is ``heb`` by default,
    ``ocr_psm`` is 3, and ``tesseract`` names the program when it is not on the PATH.
    With the default model, a raster document with sustained vowel marks (a sample of up to three pages) is read
    with the pointed model when it is installed (``model_route.reason`` is ``sustained_vowel_marks``). In any other
    document, with the pointed line reader installed (``--download-model pointed``), every page read by OCR is probed:
    five of its lines are read by the pointed line reader, and where marks appear every line gets its marks from the
    pointed model's frames, aligned to the letters as first read, or the pointed reader's whole reading where that is
    clearly surer (document flag ``pointed_lines_reread``, page signal ``ocr_pointed_lines``). With neither installed,
    the route record suggests installing the pointed model.
    Set ``ocr_pointed="fullypointed"`` to use heocr-reader-fullypointed where the pointed reader would read.
    For scans of pages that are pointed throughout. On partly pointed pages it can leave marks out.
    For those, and for phone photos, keep the default reader.
    Set ``ocr_pointed=False`` to keep the default model and skip both.
    ``handwriting_auto_page`` checks for full-width notebook ruling before table recovery and
    compares ordinary Hebrew OCR with handwritten responses on worksheets. Notebook pages
    use the bundled line reader unless ``handwriting_nc`` is requested. Set it to False to skip
    these checks. Explicit page settings override them. The separate line option
    ``handwriting_lines`` (on by default) reads a one-line image again with the bundled handwriting reader
    (heocr-reader-handwriting v1.2) when the print readers read it badly or not at all, and keeps that reading when
    it holds more Hebrew (``heocr.ocr.handwriting_lines``). Set it to False to keep the print reading always.
    ``handwriting_auto_line=True`` tries the configured handwriting reader first on a wide, single-frame image
    with one detected text band. If it gives no reading, ordinary OCR handles the image.
    ``handwriting_nc`` (opt-in, off by default) puts the non-commercial handwriting line reader in its place:
    ``True`` for heocr-reader-handwriting-nc (download it first with ``heocr --download-model
    heocr-reader-handwriting-nc``), or the folder of a local NC bundle (``heocr.ocr.handwriting_nc.load``). Its model
    files are licensed CC BY-NC-SA 4.0: non-commercial use only. The record names the reader and its licence.
    ``handwriting_nc_line=True`` requires that reader and declares a single-frame image to be one handwritten
    line. It reads the whole image with the NC reader. An empty or unavailable result is reported as unread.
    ``handwriting_nc_half_char_lm=True`` halves the character language model's contribution during NC decoding.
    ``vlm`` (a ``VlmConfig``; opt-in) reads every page heocr read by OCR again with a whole-page vision model with a
    pinned HeOCR adapter, and keeps per page either that reading or heocr's, by the v02 router (``heocr.ocr.vlm``).
    Its heavy mode (the default) is Qwen3-VL-32B on vLLM, which needs ``heocr[heavy]`` and one 80 GB CUDA GPU, and is
    refused up front (``VlmUnavailable``) without them; its light mode is Qwen3-VL-8B on transformers (``heocr[vlm]``,
    a GPU in practice). PDFs and image files only. By default (``"auto"``, ``heocr.ocr.vlm.auto_config``) the pass runs
    by itself only on a CUDA GPU with the memory the arm needs and its packages and pinned models already on the
    machine, and then reads again only the pages on which heocr found a table; elsewhere nothing changes, and nothing
    is downloaded. ``None`` (or ``$HEOCR_VLM=off``) turns that off.
    ``reading_order`` is ``"network"`` by default: a small network bundled in the wheel orders the lines and
    pieces of pages read by OCR (``heocr.ocr.ordernet``), and where it is unsure heocr's rules do. Pages with a
    text layer keep the rules' order. ``"rules"`` leaves the order to the rules.
    ``ocr_model`` requests HeOCR's modern-documents model, ``heocr_modern_measured``, by default: the command
    line's default. ``"modern"`` requests ``heocr_modern_v1`` (the earlier default), ``"oldprint"`` requests
    ``heocr_oldprint_v1``; both are downloads (``heocr --download-model NAME``), as is
    any other model but the one in the release wheel. ``"auto"`` picks one of four measured models using a short probe, recorded in ``options.ocr.model_route``
    and in OCR blocks. A domain name such as ``"pointed"`` sets the model explicitly. The default and
    ``auto`` apply when
    ``ocr_lang`` is ``heb``; with another ``ocr_lang``, stock Tesseract reads with it. When the default model's
    file is missing (an install from the repository), stock Tesseract reads instead and the document is
    flagged ``routed_model_unavailable``; a model asked for by name that is not here is reported unread
    (``ocr_route_unavailable``), except a model of the release wheel, which falls back the same way and is
    flagged ``bundled_model_unavailable``. With a fast-mix ``profile``, ``ocr_router`` or ``ocr_capture_type``, and with
    ``profile="phone-specialist"`` on the photos it applies to, the default is the model those options are built on
    (``heocr_modern_v1``), as it was before the default changed; a document the phone profile passes over is read
    as it would be without it.
    ``ocr_model="heb"`` (or ``"stock"``, or ``None``) reads with stock
    Tesseract ``ocr_lang``. A local ``.traineddata`` path runs that model instead of ``ocr_lang``.
    For known printed forms, ``form_templates`` takes a local manifest path or a reusable
    ``heocr.form_registration.FormCatalog``. By default OCR checks each scanned page against
    this catalog (or ``HEOCR_FORM_TEMPLATES``) and reports verified field locations in
    ``page.signals["form_registration"]``. Without a catalog there is no template to match.
    Set ``form_acceptance=False`` to ignore even a configured catalog. OCR text stays unchanged.

    ``form_scan_marks=True`` lets ``Document.to_forms()`` verify printed X marks using scan
    pixels. ``form_grid_recovery=True`` enables geometry-based field pairing in the same
    export. Set ``form_fields=True`` to include the usual D3h label/value associations as well.
    Without Tesseract, or with ``ocr=False``, those pages are recorded as unread.
    ``ocr_capture_type`` opts into a single model for a declared capture. ``phone``, ``iphone`` and
    ``pixel`` use modern_v1; ``scanner`` and ``issuer-render`` use a pinned local Rivok Full model.
    This route needs Hebrew Tesseract OCR and reports unread OCR when its model is unavailable.
    ``ocr_router="v2"`` selects the capture route using a declaration when supplied, PDF rendering
    for document OCR, or exposure/focal-length metadata for JPEG photos. Inputs without a signal
    use the usual model. The option leaves text-layer handling unchanged.
    ``ocr_router="specialist"`` selects one local model from the print category
    (``ocr_category``), capture and optional JSON ``ocr_specialist_config``.
    Without a matching or usable specialist, it uses the usual default.
    ``ocr_layout="v1"`` enables whole-page OCR column ordering, additional table
    evidence, logical mixed-script runs and guarded padding of inked crop edges.
    ``ocr_old_print_model`` adds a historical-print probe to router v2. It takes the local
    pinned P-hist v2 ``.traineddata`` file and uses it only on OCR pages with historical evidence.
    ``ocr_hybrid="haiku"`` consents to sending whole-page OCR images to Anthropic.
    It requires the ``ANTHROPIC_API_KEY`` environment variable for hosted reading.
    ``ocr_hybrid_old_print=True`` also sends the pinned local R8b OCR draft for correction.
    ``ocr_hybrid_confidence`` switches to local-first router v2 with hosted correction
    of only the existing prose lines below the provided local score (0 to 100).
    It sends the selected crops and their local OCR.
    ``ocr_hybrid_max_usd`` caps API list-price spend per document (default USD 1.00).
    The configured local OCR route handles pages where hosted reading is unavailable.
    ``ocr_numeric_grid`` defaults to automatic detection on dense printed table scans. Set it to
    False to disable the numeric path or True to try it without the ink preflight. A weak grid
    leaves ordinary OCR in charge. The bundled lattice scores separators and logical column
    order. ``ocr_numeric_headers`` groups titles and ruled labels by default on a supported grid.
    If no local classifier verifies, the first accepted grid can fetch the pinned 6,252-byte
    file. Set ``HF_HUB_OFFLINE=1`` to forbid this. A time limit also disables the fetch.
    To override the bundled model, pass ``ocr_numeric_lattice`` and ``ocr_numeric_lattice_sha256``.
    ``ocr_table_turns`` forces a four-way orientation check even without a table-like ink pattern.
    ``ocr_scan_tables`` (default ``None``: on whenever OCR is) finds tables on scanned pages with a small bundled
    page detector, also where their frame is open or their rules are partial, and makes their cells from the page's
    OCR words; ``False`` turns it off.
    ``ocr_phone_tables=True`` uses the photographed paper plane to recover closed ruled grids
    in standalone phone images before cell OCR. It is independent of the line reread.
    ``ocr_boundary_punctuation=True`` enables an experimental repair for visibly supported
    punctuation between words on raster prose pages read by the bundled modern line reader.
    ``ocr_rtl_number_commas=True`` preserves visibly separated numbers in RTL lists on scans.
    ``ocr_print_dot_leaders`` transcribes one period per visible dot in a long, regular row.
    The default (``None``) works between a Hebrew label and a page number beneath a recognized gazette
    masthead and title on a scan. ``True`` also checks other Hebrew scan text. ``False`` disables it.
    It honors ``repairs=False``.
    ``ocr_numeric_alternatives`` corroborates local numeric alternatives on Hebrew scan lines.
    ``ocr_phone_geometry=True`` enables perspective-corrected line OCR on phone images with
    supported page edges. Use a capture declaration or camera JPEG metadata.
    ``ocr_phone_max_edge`` optionally bounds the working raster's long edge in pixels for
    standalone phone images. Page size and output coordinates are still in source points.
    ``profile="phone-specialist"`` activates capture routing, layout v1 and phone
    geometry for standalone phone images. A local ``phone_model`` and
    ``phone_model_sha256`` can replace modern v1 on rectified line crops.
    The page read still uses modern v1. The experimental
    ``profile="phone-specialist-fast"`` skips the two auxiliary page rereads and
    some high-confidence rectified line rereads. Other captures use their usual route.
    ``profile="fast-mix-v1"`` uses this fast phone path with a 1,700-pixel cap.
    For declared scans and issuer renders it uses Rivok Full and modern v1 respectively,
    with layout v1 and number rereads off. It requires the pinned local models.
    ``profile="fast-mix-v2"`` enables three refinements to that recipe. Use
    ``ocr_phone_latin_edges``, ``ocr_oblique_rivok`` or
    ``ocr_issuer_staggered_lanes`` with fast-mix-v1 to exercise each refinement alone.
    ``ocr_retry_empty=True`` (experimental, off by default) reads a page again with Tesseract's local
    (Sauvola) threshold when the page-wide reading returns no word.
    ``ocr_straighten_photos=True`` (experimental, off by default) looks on image inputs for a turn larger
    than the 3 degrees heocr already straightens, up to 44 degrees, and reads the image straightened.
    Either option's reading is kept only if its words' confidence averages at least 50; otherwise the page is
    read as without it.
    ``ocr_flag_numbers=True`` (experimental, off by default) asks the number model about scanned table cells and
    about ink outside every word read, and flags ``number_possibly_missed`` where it reads a number the text does
    not have. It only adds flags and readings: no text changes. It costs one more Tesseract call per cell or region.
    ``ocr_drop_leaders=True`` (experimental, off by default) paints over long rows of evenly spaced dots (the
    leaders of fill-in forms) in the image Tesseract reads on OCR pages.
    ``ocr_tick_boxes`` (on by default) finds the printed tick boxes of scans by their shape and writes them in their line
    as ☐ (empty), ☑ (ticked) or ☒ (crossed). A box whose state is not clear gets no sign and is reported in ``unread``.
    ``ocr_digit_boxes`` (on by default) reads a number written one digit to a box (an ID number, a date). It is written
    only when its readings agree on every digit; otherwise ``unread`` says where it is.
    ``ocr_under_stamps`` (``"colour"`` by default) takes coloured ink that crosses the print of a scan, as of a stamp or a
    pen, out of the image before it is read; ``True`` also takes out ink that is paler than the print and grey shading.
    What the stamp says is read apart, and words under it that were not read surely are flagged. ``False`` turns any of
    these three off.
    Missed-line recovery runs on standalone OCR images of any format by default.
    Short pieces of text that the page layout left out of a scan, such as a figure alone in its column, are read by
    themselves (``heocr.pdf.ocrspots``).
    ``ocr_recover_lines=False`` restores the earlier PDF and JPEG coverage.
    An OCR page that does not read well as it stands is also read at its three other quarter turns, and one is taken
    only when it reads far better. ``ocr_try_turns=False`` leaves every page as it stands; ``True`` tries the turns with
    the other opt-in readers and layouts too.
    A photographed page is read piece by piece: a text detector finds the text, the page's model reads each piece cut out
    straight, and their positions give the order and the tables. It needs the detector
    (``heocr --download-model ppocrv5_mobile_det``). ``ocr_photo_pieces=False`` reads photos as any other page.
    The lines of scans of modern documents are read by HeOCR's line reader (``heocr.ocr.crnn``): Tesseract finds them, and
    its text stays where the reader is unsure. That holds for pages without a usable text layer that are
    no photos, read with the default model (not with ``auto``, which may choose another). It needs the reader (``heocr --download-model heocr_lines_modern``).
    Old, literary and pointed print (``ocr_model="old-print"``, ``"modern-literature"``, ``"pointed"``) has a reader of its own, also for pages that
    look like photos. The release wheel includes it (heocr-reader-print v1.1) and each kind's model; ``heocr --download-model old-print`` (or ``modern-literature``, ``pointed``)
    fetches the kind's files into the cache, in Python ``for name in heocr.models.files_for("old-print"): heocr.models.download(name)``. Without the reader (an install from
    source without ``scripts/fetch_models.py``) the
    bundled modern reader stands in for old print (``modern_line_reader_for_print``), Tesseract reads literary and pointed print
    alone, and the document is flagged ``print_line_reader_unavailable``.
    Pointed print has a reader of its own (heocr-reader-pointed v2.0, included in ``files_for("pointed")``).
    Its first use can download the pinned reader unless offline or under a time limit.
    Without it the print reader reads pointed print and the document is flagged ``pointed_line_reader_unavailable``.
    ``ocr_line_reader=False`` leaves the reading to Tesseract.
    For a PDF with document roles enabled, ``running_lines=True`` checks for recurring lines at
    the edges of changing body text. ``page_folios=True`` checks isolated numbers against the
    sequence of physical pages. Both keep the source lines and their page IDs.
    With paragraph joining enabled, ``join_page_sentences=True`` lets Word continue a paragraph
    across a confirmed turn. A bookmark identifies the incoming source page. Text, Markdown
    and the page record keep their existing boundaries. All three options default to false.
    ``join_paragraphs`` (on by default) makes the text, Markdown and Word views join the printed lines of an OCR or PDF
    text-layer paragraph into one paragraph (``heocr.paragraphs``); ``False`` keeps every line as it was read. The record
    is the same either way.
    ``text_form`` chooses how the output text is spelled (``heocr.text_form``). ``"as_read"`` (the default) keeps the
    text exactly as read; nothing changes. ``"nfc"`` applies Unicode NFC and writes Hebrew presentation forms
    (U+FB1D–U+FB4F) and the Yiddish ligatures (U+05F0–U+05F2) as plain letters and marks. ``"unicode"`` also writes
    geresh, gershayim and maqaf for an ASCII apostrophe, double quote or hyphen between Hebrew letters. A colon stays a
    colon (it cannot be told from a verse end), and no reader produces teamim. Block, line and cell texts change, with
    the word spans, number boxes, bidi runs, note references and list label spans that point into them; the record's
    ``options.text_form`` names the form when it is not ``"as_read"``.
    By default, OCR orders a detached display sidebar before its
    article or a numbered footnote after the section citing it on Hebrew OCR pages.
    It moves whole blocks only. Set ``ocr_note_order=False`` to retain the earlier order.
    ``ocr_footer_order=True`` moves an isolated footer after the body on fast-mix
    scanner and issuer OCR pages.
    ``ocr_ink_gap_split`` separates scan boxes where recurring gaps are visible in the ink.
    ``ocr_verified_gutters=True`` splits already recognized notes and numerical table cells
    where adjacent rows establish a clear gap. It defaults to false.
    ``ocr_gutter_reread=True`` reads a verified margin note and its adjacent body line in separate crops.
    ``ocr_wrapped_rule_tables`` recovers a wrapped table row between matching horizontal rules on a scan.
    ``ocr_official_order`` puts a detached folio after the closing text on
    scanned Hebrew gazettes when its imprint is recognized on the same row.
    It also reads the row at a page's foot, its title with the page number at the other side, after all columns.
    These four scan reviews (``ocr_numeric_alternatives``, ``ocr_ink_gap_split``,
    ``ocr_wrapped_rule_tables``, ``ocr_official_order``) are on by default (``None``) and act only
    on dense scanned Hebrew print; pass ``False`` to turn one off.
    ``photo_preprocess="gray-otsu"`` explicitly selects internal Otsu thresholding for the
    main Tesseract reader on standalone photos. ``"gray-otsu-dpi-retry"`` also tests a 300 DPI
    hint for 72 DPI JPEGs with unread ink. Declare a phone capture when metadata is unavailable.
    ``force_ocr`` reads every PDF page by OCR, its text layer ignored (flag ``ocr_forced``): a workaround
    for a text layer heocr reads badly. It needs ``ocr``.
    ``ocr_line_v6`` opts Rivok Full page prose into a two-model reread of the existing lines.
    It takes a local pinned v6 ``.traineddata`` file. With router v2 it runs only on Rivok Full
    page OCR prose and can be supplied for a batch with mixed input captures.
    ``ocr_line_batch=True`` batches these prose crops per model within the page.
    ``ocr_number_batch=True`` batches single-word number crops for full-page OCR
    when the extraction has no time limit.
    It needs ``ocr_line_v6`` and uses individual reads when a batch fails or a
    document time limit is set.
    ``profile="fast-mix-v3"`` keeps that phone route. For scanners and issuer renders
    it enables detached footer order and additive local learned cells, with
    ``tables_models`` naming the pinned local model directory.

    ``crnn_model`` and ``crnn_sha256`` opt OCR page prose into a local CPU ONNX line reader.
    With a convention-aware line model, ``crnn_convention`` supplies the print convention
    (``"biblical"``, ``"liturgical"`` or ``"modern"``). Without that metadata the reader
    uses cantillation and meteg in first-pass OCR to resolve the tag.
    Tesseract supplies the ordered boxes and reads tables, form entries and image regions.
    This option needs Hebrew OCR and the ``crnn`` extra. Set ``crnn_word_confidence=True``
    to include word and letter confidence on the prose lines the CRNN reads.
    ``handwriting`` opts image-only pages into the experimental Kraken route. Provide a local,
    SHA-256-pinned recognition model. Auto mode requires a segmenter with handwriting line tags.
    Use force mode for input known to be handwritten. Tesseract remains the fallback.
    ``handwriting=HandwritingPageConfig(segmenter)`` instead reads image-only pages whole, line by line: a line
    segmenter (``"kraken-blla"``, Kraken's bundled blla through the ``handwriting`` extra, probe only; or ``"heocr"``,
    HeOCR's own from a local pinned model) finds the lines, and the bundled handwriting line reader reads each
    (``heocr.handwriting_page``). Off unless asked for. With ``mode="auto"`` every page is read as today, and a page
    is read again line by line only when the geometry gate finds it handwritten and its print reading is weak; the
    line-by-line reading replaces it when at least one line reads.
    With ``mode="confident"`` the handwriting reader can override even strong print if at least three lines
    and 70% of the bounded character weight read confidently. Use ``segmenter="ruled"`` for just the response bands on
    upright ruled worksheets. Other content is marked unread. Set ``rectify=True`` on the page config to flatten
    bent sheets before segmenting them and return line boxes in the source frame. These options are off by default.
    With ``mode="guarded"`` the handwriting-guard extra checks for codes and the router requires stronger
    page geometry, weak print and multiple confident lines. Missing checks preserve ordinary OCR.
    With ``mode="competing"`` the same extra protects codes while alternative readings compete on line
    quality and ink coverage. A winning ruled hypothesis only returns responses.
    On modern and liturgical lines the pointed v2.0 reader uses a locally installed,
    verified Dicta export unless a document time limit applies. It never downloads Dicta.
    A local ``nakdan_model`` with its ``nakdan_sha256`` supplies a pointing prior. The
    line reader scores proposed points against the same crop and keeps the base letters.

    ``check_numbers`` reads numbers a second time. By default (``None``) that is done for the numbers of
    scans and scanned PDF pages, with Tesseract's ``eng`` model, and for text-layer lines with a
    reversed-looking digit group, by OCR of their own image (``heocr.pdf.numbers``): the evidence the
    ``reversed_digit_groups`` repair needs. On photos only doubtful numbers in short lines and table cells are
    read again (``heocr.ocr.lone``). ``"suspect"`` does the
    same for photos too. ``"tables"`` also reads every text-layer table cell with amounts, percentages
    or dates. ``"all"`` reads every line and cell with them, and flags trustworthy disagreements.
    ``False`` turns every second reading off.

    ``convert`` reads DOC, RTF and ODT by converting them to DOCX with LibreOffice
    (``heocr.convert``), when it is installed; ``soffice`` names the program when it is not on
    the PATH, and ``convert_timeout`` bounds each conversion (180 s by default). The conversion
    runs with a throwaway profile, and its processes are stopped on timeout. Without LibreOffice,
    or with ``convert=False``, those files are recorded as unread.

    ``max_pages`` bounds the pages (PDF pages, image frames) read from one document: 2,000 by
    default, since every page may cost an OCR run. The rest are recorded as one unread entry
    (``page_limit``) and the document is flagged ``page_limit_reached``.

    ``tables="tableformer"`` (the optional ``tables`` extra) adds learned table proposals:
    Docling's TableFormer proposes the structure of tables without rulings, and heocr fills their
    cells itself, from the page's text layer or, on a page read by OCR, cell by cell (camera photos
    are skipped). OCR cell readings supplement the ordinary page text. Ruled tables keep first claim.
    ``tables_models`` is the local directory holding the pinned weights (see ``heocr.tableformer``);
    nothing is downloaded. Explicit table proposals can be combined with the fast-mix profiles.
    To opt into model reuse in a batch, pass a ``heocr.tableformer.TableFormerSession`` as
    ``tables_models``. Each document still has its own proposals and output.
    ``time_limit`` is a safety net, in seconds, for the whole document (conversion and OCR
    included); there is none by default, so a record does not depend on the machine's speed.
    It is checked before each page, image frame, embedded image and page of number checks: a
    step under way finishes (each Tesseract and LibreOffice call has its own timeout), and what
    is left is recorded as unread (``time_limit``), never dropped, with the document flagged
    ``time_limit_reached``. Numbers left unchecked flag ``numbers_not_checked``.
    ``progress`` is called with a ``heocr.Progress`` as the reading moves on: the page, the stage and, while lines are read,
    how many of how many. It is called on the thread that called ``extract``, and the reading waits for it. It carries no
    text, and the record is the same with and without it. When it returns False the reading stops with ``heocr.Cancelled``.
    """
    from heocr import _updates

    _updates.check()
    started = contract._now()
    if not isinstance(ocr_pointed, bool) and ocr_pointed != "fullypointed":
        raise ValueError('ocr_pointed must be True, False or "fullypointed"')
    if handwriting_nc_half_char_lm and not (ocr and handwriting_lines and handwriting_nc):
        raise ValueError("handwriting_nc_half_char_lm needs OCR, handwriting lines and an NC handwriting reader")
    if handwriting_nc_line:
        if not (ocr and handwriting_lines and handwriting_nc):
            raise ValueError("handwriting_nc_line needs OCR, handwriting lines and an NC handwriting reader")
        if handwriting is not None or ocr_hybrid or vlm not in (None, "auto"):
            raise ValueError("handwriting_nc_line cannot be combined with another handwriting, hybrid or VLM route")
        vlm = None
    hw_page_auto = None
    if isinstance(handwriting, HandwritingPageConfig) and handwriting.mode in ("auto", "confident", "guarded", "competing"):
        # Page-level routing keeps every other page on the ordinary pipeline: it is not a handwriting route for the
        # whole document, so none of the options that exclude one apply.
        if not ocr:
            raise ValueError("handwriting needs OCR and a HandwritingConfig or HandwritingPageConfig")
        hw_page_auto, handwriting = handwriting, None
    from heocr import text_form as _text_form

    _text_form.check(text_form)
    if isinstance(max_pages, bool) or not isinstance(max_pages, int) or max_pages < 1:
        raise ValueError("max_pages must be a positive integer")
    if tables is not None and (tables != "tableformer" or tables_models is None):
        raise ValueError("tables must be 'tableformer', with tables_models set to the pinned model directory")
    if (ocr_numeric_lattice is None) != (ocr_numeric_lattice_sha256 is None):
        raise ValueError("supply both ocr_numeric_lattice and ocr_numeric_lattice_sha256")
    if ocr_numeric_lattice is not None or ocr_numeric_headers:
        if ocr_numeric_grid is False:
            raise ValueError("numeric headers and a custom lattice require the numeric grid")
        ocr_numeric_grid = ocr_table_turns = True
    if time_limit is not None and (
        isinstance(time_limit, bool) or not isinstance(time_limit, (int, float)) or not math.isfinite(time_limit) or time_limit <= 0
    ):
        raise ValueError("time_limit must be a positive number of seconds, or None")
    if convert_timeout is not None and (
        isinstance(convert_timeout, bool) or not isinstance(convert_timeout, (int, float)) or not math.isfinite(convert_timeout)
        or convert_timeout <= 0
    ):
        raise ValueError("convert_timeout must be a positive number of seconds, or None")
    ocr_numbers = check_numbers is not None  # by default all numbers of scans are read a second time, and the doubtful ones of photos
    if check_numbers is None:
        check_numbers = "suspect"
    if check_numbers not in (False, "suspect", "tables", "all"):
        raise ValueError("check_numbers must be 'suspect', 'tables', 'all' or False")
    if ocr:
        check_settings(ocr_lang, ocr_psm)
    default_model = isinstance(ocr_model, _DefaultModel)
    if default_model:
        # What the command line does when no --ocr-model is given.
        if ocr_lang != DEFAULT_LANG:
            ocr_model = None  # a language list that a Hebrew model would replace: stock Tesseract
        elif ocr_router or ocr_capture_type or profile in FAST_MIX_PROFILES:
            ocr_model = FIXED_PROFILE_MODEL  # the fast-mix profiles and the routers keep their own model
        else:  # (the phone-specialist profile takes it below, on the photos it applies to; anything else reads as without it)
            _ocr_fallback_to_stock = True  # the default model: stock Tesseract reads when its file is missing
    if isinstance(ocr_model, str):
        from heocr.models import internal_model_name, warn_model_alias

        requested_model = ocr_model
        if not default_model:
            warn_model_alias(requested_model)
        ocr_model = internal_model_name(routes.ROUTES.get(ocr_model, MODEL_ALIASES.get(ocr_model, ocr_model)))
        if ocr and ocr_lang != DEFAULT_LANG and not default_model:
            from heocr.models import MODELS

            if ocr_model == "auto" or ocr_model in MODELS:
                raise ValueError(
                    f"ocr_model={requested_model!r} requires ocr_lang='heb'. "
                    f"To use ocr_lang={ocr_lang!r}, omit ocr_model or choose 'stock'."
                )
    fast_mix_profile = profile if profile in FAST_MIX_PROFILES else None
    fast_mix = fast_mix_profile is not None
    if (ocr_phone_latin_edges or ocr_oblique_rivok or ocr_issuer_staggered_lanes or ocr_footer_order) and not fast_mix:
        raise ValueError("the phone and issuer refinements need a fast-mix profile")
    if fast_mix_profile in (FAST_MIX_V2, *FAST_MIX_TABLE_PROFILES):
        ocr_phone_latin_edges = ocr_oblique_rivok = ocr_issuer_staggered_lanes = True
    if fast_mix and (
        not ocr or ocr_lang != DEFAULT_LANG or ocr_psm != DEFAULT_PSM or ocr_model != FIXED_PROFILE_MODEL
        or check_numbers != "suspect" or ocr_number_batch or ocr_line_batch or ocr_phone_geometry
        or ocr_retry_empty or ocr_straighten_photos or ocr_drop_leaders or ocr_tick_boxes
        or ocr_digit_boxes or ocr_under_stamps or ocr_try_turns or ocr_table_turns or ocr_numeric_grid or ocr_photo_pieces or ocr_line_reader
        or any(value is not None for value in (crnn_model, handwriting, ocr_hybrid, ocr_old_print_model,
              ocr_line_v6, photo_preprocess, phone_model, phone_model_sha256, ocr_phone_max_edge))
    ):
        raise ValueError(f"{fast_mix_profile} fixes the Hebrew PSM 3 reader, layout, and reread settings")
    if (ocr_retry_empty or ocr_straighten_photos) and not ocr:
        raise ValueError("ocr_retry_empty and ocr_straighten_photos need OCR")
    if ocr_flag_numbers and not ocr:
        raise ValueError("ocr_flag_numbers needs OCR")
    if ocr_drop_leaders and not ocr:
        raise ValueError("ocr_drop_leaders needs OCR")
    if ocr_print_dot_leaders and not ocr:
        raise ValueError("ocr_print_dot_leaders needs OCR")
    if ocr_print_dot_leaders and ocr_drop_leaders:
        raise ValueError("Choose either ocr_print_dot_leaders or ocr_drop_leaders")
    if ocr_tick_boxes and not ocr:
        raise ValueError("ocr_tick_boxes needs OCR")
    if ocr_digit_boxes and not ocr:
        raise ValueError("ocr_digit_boxes needs OCR")
    if ocr_under_stamps not in (None, False, True, "colour"):
        raise ValueError("ocr_under_stamps must be True, False or 'colour'")
    if ocr_under_stamps and not ocr:
        raise ValueError("ocr_under_stamps needs OCR")
    if ocr_numeric_grid and not ocr:
        raise ValueError("ocr_numeric_grid needs OCR")
    if ocr_table_turns and not ocr:
        raise ValueError("ocr_table_turns needs OCR")
    if ocr_try_turns and not ocr:
        raise ValueError("ocr_try_turns needs OCR")
    if ocr_photo_pieces and not ocr:
        raise ValueError("ocr_photo_pieces needs OCR")
    if ocr_line_reader and not ocr:
        raise ValueError("ocr_line_reader needs OCR")
    if ocr_ink_gap_split and not ocr:
        raise ValueError("ocr_ink_gap_split needs OCR")
    if ocr_verified_gutters and not ocr:
        raise ValueError("ocr_verified_gutters needs OCR")
    if ocr_gutter_reread and not ocr:
        raise ValueError("ocr_gutter_reread needs OCR")
    if ocr_wrapped_rule_tables and not ocr:
        raise ValueError("ocr_wrapped_rule_tables needs OCR")
    if ocr_boundary_punctuation and not ocr:
        raise ValueError("ocr_boundary_punctuation needs OCR")
    if ocr_numeric_alternatives and not ocr:
        raise ValueError("ocr_numeric_alternatives needs OCR")
    if ocr_rtl_number_commas and not ocr:
        raise ValueError("ocr_rtl_number_commas needs OCR")
    if ocr_router not in (None, "v2", "specialist"):
        raise ValueError("ocr_router must be 'v2' or 'specialist'")
    specialist_config = None
    if ocr_router == "specialist":
        from heocr.ocr import specialists

        if ocr_category is not None and ocr_category not in specialists.CATEGORIES:
            raise ValueError(f"ocr_category must be one of: {', '.join(specialists.CATEGORIES)}")
        if (profile is not None or ocr_old_print_model is not None or ocr_line_v6 is not None
                or ocr_hybrid is not None or phone_model is not None or phone_model_sha256 is not None):
            raise ValueError("specialist routing selects a single local OCR model and cannot combine with another model route")
        specialist_config = specialists.load_config(ocr_specialist_config)
    elif ocr_category is not None or ocr_specialist_config is not None:
        raise ValueError("ocr_category and ocr_specialist_config need specialist routing")
    if ocr_layout is not None and (ocr_layout != "v1" or not ocr):
        raise ValueError("ocr_layout must be 'v1' and needs OCR")
    if ocr_old_print_model is not None and (
        ocr_router != "v2" or Path(ocr_old_print_model).suffix != ".traineddata"
    ):
        raise ValueError("ocr_old_print_model needs router v2 and a local .traineddata file")
    hybrid = None
    if ocr_hybrid is not None:
        from heocr.ocr.hybrid import HybridReader, parse_cap, parse_confidence

        if ocr_hybrid != "haiku" or not ocr:
            raise ValueError("ocr_hybrid must be 'haiku' and needs OCR")
        confidence = parse_confidence(
            ocr_hybrid_confidence, router=ocr_router, old_print=ocr_hybrid_old_print or ocr_old_print_model is not None,
        )
        hybrid = HybridReader(cap=parse_cap(ocr_hybrid_max_usd), old_print=ocr_hybrid_old_print, confidence=confidence)
    elif ocr_hybrid_old_print or ocr_hybrid_max_usd is not None or ocr_hybrid_confidence is not None:
        raise ValueError("hybrid options require ocr_hybrid='haiku'")
    if ocr_scan_tables and not ocr:
        raise ValueError("ocr_scan_tables needs OCR")
    if ocr_scan_tables is None:
        ocr_scan_tables = bool(ocr)
    for name, enabled in (("ocr_phone_geometry", ocr_phone_geometry), ("ocr_phone_tables", ocr_phone_tables)):
        if enabled and (not ocr or ocr_psm != 3 or ocr_lang != DEFAULT_LANG or crnn_model is not None):
            raise ValueError(f"{name} needs Hebrew Tesseract OCR with page mode 3")
    if ocr_phone_max_edge is not None and (
        not ocr or type(ocr_phone_max_edge) is not int or ocr_phone_max_edge < 1
    ):
        raise ValueError("ocr_phone_max_edge needs OCR and a positive integer")
    if photo_preprocess is not None and (photo_preprocess not in PHOTO_PREPROCESS_MODES or not ocr):
        raise ValueError(f"photo_preprocess must be one of {', '.join(PHOTO_PREPROCESS_MODES)} and needs OCR")
    if ocr_router is not None or ocr_capture_type is not None:
        from heocr.ocr.routes import capture_model_for

        if not ocr or ocr_lang != DEFAULT_LANG or ocr_model != FIXED_PROFILE_MODEL or crnn_model is not None or handwriting is not None:
            option = "ocr_router" if ocr_router is not None else "ocr_capture_type"
            raise ValueError(f"{option} needs Hebrew Tesseract OCR with the default model option")
        if ocr_capture_type is not None:
            capture_model = capture_model_for(ocr_capture_type)
            if specialist_config is None:
                ocr_model = capture_model
    if ocr_line_batch and ocr_line_v6 is None:
        raise ValueError("ocr_line_batch needs ocr_line_v6")
    if ocr_number_batch and not ocr:
        raise ValueError("ocr_number_batch needs OCR")
    if ocr_line_v6 is not None:
        from heocr.ocr.routes import RIVOK_FULL

        if ocr_router is None and (
            not ocr or ocr_lang != DEFAULT_LANG or ocr_model != RIVOK_FULL
            or crnn_model is not None or handwriting is not None
        ):
            raise ValueError("ocr_line_v6 needs Rivok Full page OCR without CRNN or handwriting")
        if Path(ocr_line_v6).suffix != ".traineddata":
            raise ValueError("ocr_line_v6 needs a local .traineddata file")
    if ocr_model in STOCK_MODELS:
        ocr_model = None  # the caller explicitly asked for stock Tesseract
    body = _source_bytes(source)

    if force_ocr and not ocr:
        raise ValueError("force_ocr needs OCR: it cannot be combined with ocr=False (--no-ocr)")
    if handwriting is not None and (not ocr or not isinstance(handwriting, (HandwritingConfig, HandwritingPageConfig))):
        raise ValueError("handwriting needs OCR and a HandwritingConfig or HandwritingPageConfig")
    if vlm == "auto":
        vlm = None
        if ocr and identify(body).format in ("pdf", *IMAGE_FORMATS):
            from heocr.ocr.vlm import auto_config

            vlm = auto_config()
            if vlm is not None and VLM_ARMS[vlm.arm].engine == "vllm":
                from heocr.ocr.vlm_vllm import VlmUnavailable, check_runtime

                try:
                    check_runtime()
                except VlmUnavailable:
                    vlm = None
    elif vlm is not None:
        if not ocr or not isinstance(vlm, VlmConfig):
            raise ValueError("vlm needs OCR and a VlmConfig")
        if identify(body).format not in ("pdf", *IMAGE_FORMATS):
            raise ValueError("the VLM reader reads PDFs and image files only")
        if VLM_ARMS[vlm.arm].engine == "vllm":
            from heocr.ocr.vlm_vllm import check_runtime

            check_runtime()  # before heocr's own reading, so a machine that cannot run it is told at once
    if (crnn_model is None) != (crnn_sha256 is None):
        raise ValueError("supply both crnn_model and crnn_sha256")
    if (nakdan_model is None) != (nakdan_sha256 is None):
        raise ValueError("supply both nakdan_model and nakdan_sha256")
    if nakdan_model is not None and crnn_model is None:
        raise ValueError("nakdan_model requires a local convention-aware crnn_model")
    if crnn_convention is not None and crnn_model is None:
        raise ValueError("crnn_convention requires a local convention-aware crnn_model")
    if crnn_word_confidence and crnn_model is None:
        raise ValueError("crnn_word_confidence needs a CRNN model")
    if crnn_model is not None and (not ocr or ocr_lang != DEFAULT_LANG):
        raise ValueError("CRNN needs Hebrew OCR (ocr_lang='heb')")
    kind = identify(body)
    if handwriting_nc_line and kind.format not in IMAGE_FORMATS:
        raise ValueError("handwriting_nc_line needs a single-frame image")
    phone_profile = None
    classified = None
    if fast_mix:
        from heocr.ocr.phone_profile import PHONE_SPECIALIST_FAST
        from heocr.ocr.routes import PHOTO_CAPTURES, RIVOK_FULL, classify_capture

        if ocr_capture_type is None:
            classified = classify_capture(body, kind.format)
            if classified[0] not in PHOTO_CAPTURES:
                raise ValueError(f"{fast_mix_profile} needs --ocr-capture-type for a scan or issuer render")
            ocr_capture_type = classified[0]
        if fast_mix_profile in FAST_MIX_TABLE_PROFILES and ocr_capture_type not in PHOTO_CAPTURES:
            if tables_models is None:
                raise ValueError(f"{fast_mix_profile} office OCR needs the pinned --tables-models directory")
            ocr_footer_order = True
            tables = "tableformer"
        if ocr_capture_type in PHOTO_CAPTURES:
            if kind.format not in IMAGE_FORMATS:
                raise ValueError(f"{fast_mix_profile} phone OCR requires a standalone image")
            profile = PHONE_SPECIALIST_FAST
            ocr_phone_max_edge = 1700
        else:
            profile = None
            ocr_layout = "v1"
            check_numbers = False
            ocr_model = RIVOK_FULL if ocr_capture_type == "scanner" else FIXED_PROFILE_MODEL
            ocr_router = "v2"
    if profile is not None or phone_model is not None or phone_model_sha256 is not None:
        from heocr.models import MODELS
        from heocr.ocr import phone_profile as specialist
        from heocr.ocr.routes import PHOTO_CAPTURES, classify_capture

        pin = specialist.model_pin(profile, phone_model, phone_model_sha256)
        if kind.format in IMAGE_FORMATS:
            capture = ocr_capture_type
            if capture is None:
                classified = classify_capture(body, kind.format)
                capture = classified[0]
            if capture in PHOTO_CAPTURES:
                if (not ocr or ocr_lang != DEFAULT_LANG or ocr_psm != 3
                        or (ocr_model != FIXED_PROFILE_MODEL and not default_model) or crnn_model is not None or handwriting is not None or hybrid is not None
                        or ocr_old_print_model is not None):
                    raise ValueError("phone-specialist needs local Hebrew Tesseract OCR in page mode 3 "
                                     "with the default page model")
                if pin is not None:
                    specialist.check_model(pin)
                if default_model:  # the profile reads photos with the model it is built on, as before
                    ocr_model, _ocr_fallback_to_stock = FIXED_PROFILE_MODEL, False
                ocr_router, ocr_layout, ocr_phone_geometry = "v2", "v1", True
                phone_profile = {
                    "name": profile,
                    "line_model_sha256": pin[1] if pin is not None else MODELS[FIXED_PROFILE_MODEL].sha256,
                }
    whole_document = fast_mix_profile == FAST_MIX_DOC_V1
    if whole_document:
        document_roles = join_tables = form_fields = form_scan_marks = form_grid_recovery = True

    capture_reason = classified[1] if fast_mix and classified is not None else "declared_capture"
    if ocr_router == "v2":
        from heocr.ocr.routes import RIVOK_FULL, classify_capture

        if ocr_capture_type is None:
            ocr_capture_type, capture_reason, model_override = classified or classify_capture(body, kind.format)
            if model_override is not None:
                ocr_model = model_override
        if ocr_model != RIVOK_FULL:
            ocr_line_v6 = None
    if specialist_config is not None:
        from heocr.ocr.routes import classify_capture

        rules, config_sha256 = specialist_config
        capture = ocr_capture_type
        if capture is None and (ocr_category is None or any(c == ocr_category and s is not None for c, s in rules)):
            capture, capture_reason, _ = classify_capture(body, kind.format)
        elif capture is None:
            capture_reason = "no_capture_evidence"
        specialist_selection = specialists.select(rules, ocr_category, capture)
    doc = Document(
        sha256=hashlib.sha256(body).hexdigest(),
        size=len(body),
        format=kind.format,
        format_evidence=kind.evidence,
        options={
            "repairs": bool(repairs),
            "check_numbers": (check_numbers if check_numbers in ("suspect", "tables", "all") else False) if ocr else False,
            "ocr": {"engine": "tesseract", "lang": ocr_lang, "psm": ocr_psm, **({"model": ocr_model if ocr_model == "auto" else Path(ocr_model).name} if ocr_model else {})}
            if ocr
            else False,
        },
    )
    if ocr and default_model and ocr_lang != DEFAULT_LANG:
        doc.options["ocr"]["model_route"] = {
            "mode": "fixed", "model": ocr_lang,
            "requested": routes.model_for(routes.DEFAULT_DOMAIN), "effective": ocr_lang,
            "reason": "language_requires_stock",
        }
    if ocr and not (ocr_numbers or fast_mix or profile is not None and ocr_capture_type in PHOTO_CAPTURES):
        doc._ocr_numbers = doc.options["ocr"]["reread_numbers"] = "scans"
    if hybrid is not None:
        doc.options["ocr"]["hybrid"] = hybrid.record
    if force_ocr:
        doc.options["force_ocr"] = True
    if reading_order not in ("network", "rules"):
        raise ValueError('reading_order must be "network" or "rules"')
    if reading_order == "network":
        from heocr.ocr import ordernet

        doc._order = ordernet.PATH if ordernet.available() else ""
    doc.options["reading_order"] = {"by": "network", "model_sha256": ordernet.sha256()} if doc._order else {"by": "rules"}
    if crnn_model is not None:
        from heocr.ocr.crnn import CrnnReader

        pointing_prior = None
        if nakdan_model is not None:
            from heocr.ocr.nakdan import PointingPrior

            pointing_prior = PointingPrior(nakdan_model, nakdan_sha256)
        prior_option = {"pointing_prior": pointing_prior} if pointing_prior is not None else {}
        doc._crnn = CrnnReader(crnn_model, crnn_sha256, convention=crnn_convention, **prior_option)
        doc.options["crnn"] = {"engine": "crnn", "model_sha256": doc._crnn.sha256}
        if doc._crnn.convention_aware is True:
            doc.options["crnn"]["convention"] = crnn_convention or "auto"
        if crnn_word_confidence:
            doc.options["crnn"]["word_confidence"] = True
        if pointing_prior is not None:
            doc.options["crnn"]["nakdan_sha256"] = pointing_prior.sha256
    detector_pages: set[int] = set()
    table_detector = None
    if tables is not None:
        from heocr.tableformer import TableFormerProposer

        doc._table_proposer = TableFormerProposer(tables_models)
        doc.options["tables"] = doc._table_proposer.record
        table_detector = doc._table_proposer.record.get("detector")
        if table_detector is not None:
            # Both readers append their final Page after the proposal call.
            # OCR passes a one-page PDF whose local index is always zero.
            doc._table_proposer._on_detection = lambda: detector_pages.add(len(doc.pages))
    if handwriting is not None:
        doc._handwriting = (HandwritingPageReader(handwriting) if isinstance(handwriting, HandwritingPageConfig)
                            else HandwritingReader(handwriting))
        doc.options["handwriting"] = handwriting.provenance()
    if (handwriting_auto_page and handwriting_lines and ocr and ocr_lang == DEFAULT_LANG
            and (kind.format == "pdf" or kind.format in IMAGE_FORMATS)
            and default_model and not (handwriting_nc_line or handwriting_auto_line or fast_mix)
            and vlm in (None, "auto") and all(x is None for x in (
                handwriting, hw_page_auto, hybrid, crnn_model, ocr_router, phone_profile, ocr_capture_type,
                ocr_old_print_model, ocr_line_v6, tables))):
        if handwriting_nc:
            # NC opts into notebook lines, not general worksheet competition.
            doc._hw_notebook = HandwritingPageReader(HandwritingPageConfig(
                "ruled", reader_nc=handwriting_nc, reader_nc_half_char_lm=handwriting_nc_half_char_lm))
        else:
            hw_page_auto = HandwritingPageConfig("ruled", mode="competing", rectify=True)
            doc._hw_notebook = HandwritingPageReader(hw_page_auto)
        # Manuscript pages: the bundled segmenter, guarded (needs the handwriting extra). Pages it does not accept read as print.
        if (manuscript := manuscript_config(handwriting_nc)) is not None:
            doc._hw_manuscript = HandwritingPageReader(manuscript)
            doc.options["handwriting_manuscript"] = manuscript.provenance()
    if hw_page_auto is not None:
        doc.options["handwriting"] = hw_page_auto.provenance()
        if hw_page_auto.segmenter in AUTO_SEGMENTERS:
            doc._hw_page_auto = doc._hw_notebook or HandwritingPageReader(hw_page_auto)
        else:  # kraken-blla is a probe option: never selected automatically
            doc.options["handwriting"]["routing"] = "off"
            doc.flags.append("hw_page_auto_needs_own_segmenter")
    doc._max_pages = max_pages
    doc._default_model = default_model
    doc.options["max_pages"] = max_pages
    if time_limit is not None:
        doc.options["time_limit"] = time_limit
        doc._time_limit, doc._deadline = float(time_limit), started + time_limit
    doc._ocr_settings = {"cmd": tesseract, "lang": ocr_lang, "psm": ocr_psm, "model": ocr_model} if ocr else None
    if (ocr and ocr_pointed and not handwriting_nc_line and default_model and ocr_model == routes.model_for(routes.DEFAULT_DOMAIN)
            and profile is None and ocr_router is None and ocr_capture_type is None
            and all(option is None for option in (ocr_old_print_model, ocr_line_v6, crnn_model, handwriting, hybrid))):
        doc._ocr_settings["detect_pointed"] = True
        doc._pointed_pass = True  # every OCR page is probed for pointed print when the pointed line reader is here
    if handwriting_nc_line:
        doc._handwriting_nc = handwriting_nc
        doc._handwriting_nc_line = True
        doc.options["ocr"] = {"engine": "heocr-reader-handwriting", "lang": "heb", "handwriting_nc_line": True}
    elif (ocr and default_model and ocr_model == routes.model_for(routes.DEFAULT_DOMAIN)
            and profile is None and ocr_router is None and ocr_capture_type is None
            and all(option is None for option in (ocr_old_print_model, ocr_line_v6, crnn_model, handwriting, hybrid))):
        if handwriting_lines:
            doc._handwriting_lines = True
            if handwriting_auto_line:
                doc._handwriting_auto_line = True
                doc.options["ocr"]["handwriting_auto_line"] = True
            if handwriting_nc:
                doc._handwriting_nc = handwriting_nc
        else:
            doc.options["ocr"]["handwriting_lines"] = False
    if doc._handwriting_nc and handwriting_nc_half_char_lm:
        doc._handwriting_nc_half_char_lm = True
        doc.options["ocr"]["handwriting_nc_half_char_lm"] = True
    if ocr and ocr_pointed == "fullypointed":
        doc.options["ocr"]["pointed_reader"] = ocr_pointed
    if ocr and _ocr_fallback_to_stock:
        doc._ocr_settings["fallback_to_stock"] = True
    if ocr_layout is not None:
        doc._ocr_settings["layout"] = ocr_layout
        doc.options["ocr"]["layout"] = ocr_layout
    if ocr and ocr_verified_gutters:
        doc._ocr_settings["verified_gutters"] = True
        doc.options["ocr"]["verified_gutters"] = True
    if ocr and ocr_gutter_reread:
        doc._ocr_settings["gutter_reread"] = True
        doc.options["ocr"]["gutter_reread"] = True
    if ocr_router is not None:
        doc.options["ocr"]["router"] = {"version": ocr_router, "reason": capture_reason}
    if specialist_config is not None:
        doc._ocr_settings["specialist"] = specialist_selection
        doc.options["ocr"]["router"]["config_sha256"] = config_sha256
    if ocr_capture_type is not None:
        doc.options["ocr"]["capture_type"] = ocr_capture_type
        doc._ocr_settings["capture_type"] = ocr_capture_type
        doc._ocr_settings["capture_reason"] = capture_reason
    if phone_profile is not None:
        doc.options["ocr"]["profile"] = phone_profile
        if profile == specialist.PHONE_SPECIALIST_FAST:
            doc._ocr_settings["phone_fast"] = True
        if pin is not None:
            doc._ocr_settings["phone_model"] = pin
    if fast_mix:
        doc.options["ocr"].setdefault("profile", {})["name"] = fast_mix_profile
        if ocr_phone_latin_edges and phone_profile is not None:
            doc._ocr_settings["phone_latin_edges"] = True
            doc.options["ocr"]["phone_latin_edges"] = True
        if ocr_oblique_rivok and phone_profile is not None:
            doc._ocr_settings["oblique_rivok"] = True
            doc.options["ocr"]["oblique_line_model"] = "heb_rivok"
        if ocr_issuer_staggered_lanes and ocr_capture_type == "issuer-render":
            doc._ocr_settings["issuer_staggered_lanes"] = True
            doc.options["ocr"]["issuer_staggered_lanes"] = True
        if ocr_footer_order and ocr_capture_type in ("issuer-render", "scanner"):
            doc._ocr_settings["footer_order"] = True
            doc.options["ocr"]["footer_order"] = True
    if doc._ocr_settings is not None:
        doc._ocr_settings["recover_lines"] = ocr_recover_lines and not fast_mix
        if not ocr_recover_lines and not fast_mix:
            doc.options["ocr"]["recover_lines"] = False
    for name, enabled in (("retry_empty", ocr_retry_empty), ("straighten_photos", ocr_straighten_photos),
                          ("flag_numbers", ocr_flag_numbers),
                          ("boundary_punctuation", ocr_boundary_punctuation),
                          ("rtl_number_commas", ocr_rtl_number_commas),
                          ("drop_leaders", ocr_drop_leaders),
                          ("scan_tables", ocr_scan_tables),
                          ("numeric_grid", ocr_numeric_grid),
                          ("numeric_headers", ocr_numeric_headers),
                          ("table_turns", ocr_table_turns),
                          ("try_turns", ocr_try_turns)):
        if enabled and doc._ocr_settings is not None:
            doc._ocr_settings[name] = True
            doc.options["ocr"][name] = True
    if doc._ocr_settings is not None:
        if ocr_numeric_grid is None and ocr_scan_tables and not fast_mix:
            # Page-local preflight. Ordinary text keeps its existing layout and retry policy.
            doc._ocr_settings["auto_numeric"] = True
        if ocr_numeric_grid is False:
            doc.options["ocr"]["numeric_grid"] = False
        if ocr_numeric_headers is False:
            doc._ocr_settings["numeric_headers"] = False
            doc.options["ocr"]["numeric_headers"] = False
    if ocr_numeric_lattice is not None and doc._ocr_settings is not None:
        from heocr.pdf.numeric_lattice import load

        doc._ocr_settings["numeric_lattice"] = load(ocr_numeric_lattice, ocr_numeric_lattice_sha256)
        doc.options["ocr"]["numeric_lattice_sha256"] = ocr_numeric_lattice_sha256.lower()
    if ocr_print_dot_leaders is not None and doc._ocr_settings is not None:
        doc._ocr_settings["print_dot_leaders"] = ocr_print_dot_leaders
        doc.options["ocr"]["print_dot_leaders"] = ocr_print_dot_leaders
    # Hebrew scan reviews that only act on dense scanned print (page class T5) and need OCR:
    # on by default since 0.4.9; ``False`` turns one off and is recorded.
    for name, asked in (("ink_gap_split", ocr_ink_gap_split), ("wrapped_rule_tables", ocr_wrapped_rule_tables),
                        ("official_order", ocr_official_order), ("numeric_alternatives", ocr_numeric_alternatives)):
        if ocr and doc._ocr_settings is not None:
            if asked or (asked is None and not fast_mix):
                doc._ocr_settings[name] = True
            if asked is not None:
                doc.options["ocr"][name] = asked
    for name, asked, default in (("tick_boxes", ocr_tick_boxes, True), ("digit_boxes", ocr_digit_boxes, True),
                                 ("under_stamps", ocr_under_stamps, "colour")):
        if doc._ocr_settings is not None and not fast_mix:
            if asked is not False:
                doc._ocr_settings[name] = default if asked is None else asked
            if asked is not None:
                doc.options["ocr"][name] = asked
    if doc._ocr_settings is not None and ocr_try_turns is None and not fast_mix:
        doc._ocr_settings["try_turns"] = "default"
    elif ocr_try_turns is False and doc._ocr_settings is not None and not fast_mix:
        doc.options["ocr"]["try_turns"] = False
    if doc._ocr_settings is not None and not fast_mix:
        if ocr_photo_pieces is not False:
            doc._ocr_settings["photo_pieces"] = True
        if ocr_photo_pieces is not None:
            doc.options["ocr"]["photo_pieces"] = ocr_photo_pieces
        if ocr_line_reader is not False and crnn_model is None:
            doc._ocr_settings["line_reader"] = True
        if ocr_line_reader is not None:
            doc.options["ocr"]["line_reader"] = ocr_line_reader
    if ocr_old_print_model is not None:
        from heocr.ocr.old_print import PHIST_V2_SHA256

        doc._ocr_settings["old_print_model"] = Path(ocr_old_print_model)
        doc.options["ocr"]["old_print_model_sha256"] = PHIST_V2_SHA256
    if ocr_line_v6 is not None:
        from heocr.ocr.line_models import V6_SHA256

        doc._ocr_settings["line_v6"] = ocr_line_v6
        doc._ocr_settings["line_batch"] = ocr_line_batch
        doc.options["ocr"]["line_v6_sha256"] = V6_SHA256
    if ocr_number_batch:
        doc._ocr_settings["number_batch"] = True
    if ocr and form_scan_marks:
        doc._ocr_settings["form_scan_marks"] = True
    doc._form_grid_recovery = ocr and form_grid_recovery
    doc._join_form_pages = whole_document
    doc._pdf_inline_brackets = pdf_inline_brackets and repairs and kind.format == "pdf"
    doc._join_paragraphs = join_paragraphs
    if join_tables:
        doc.options["join_tables"] = True
    if kind.format == "pdf":
        if document_roles and running_lines:
            doc.options["running_lines"] = True
        if document_roles and page_folios:
            doc.options["page_folios"] = True
        if join_paragraphs and join_page_sentences:
            doc.options["join_page_sentences"] = True
    photo_options = photo_preprocess is not None or ocr_phone_geometry or ocr_phone_tables or ocr_phone_max_edge is not None
    if photo_options and kind.format in IMAGE_FORMATS:
        from heocr.ocr.routes import PHOTO_CAPTURES, classify_capture

        capture = ocr_capture_type
        if capture is None:
            capture, _, _ = classify_capture(body, kind.format)
        if capture in PHOTO_CAPTURES:
            if photo_preprocess is not None:
                doc.options["ocr"]["photo_preprocess"] = photo_preprocess
                doc._ocr_settings["photo_gray_otsu"] = True
                doc._ocr_settings["photo_dpi_retry"] = photo_preprocess == "gray-otsu-dpi-retry"
            if ocr_phone_geometry:
                doc._ocr_settings["phone_geometry"] = True
            if ocr_phone_tables:
                doc._ocr_settings["phone_tables"] = True
                doc.options["ocr"]["phone_tables"] = True
            if ocr_phone_max_edge is not None:
                doc._ocr_settings["phone_max_edge"] = ocr_phone_max_edge
                doc.options["ocr"]["phone_max_edge"] = ocr_phone_max_edge
    if kind.format in CONVERSIONS:
        doc.options["convert"] = {"engine": "libreoffice", "to": CONVERSIONS[kind.format][1]} if convert else False
        doc._convert_settings = {"cmd": soffice, "timeout": convert_timeout or CONVERT_TIMEOUT} if convert else None
    reader = _readers().get(kind.format)
    if reader is None:
        detail = f"no route for format {kind.format!r} yet"
        if kind.format == "empty":
            detail = "The input is empty. Check the file size or the data sent to standard input."
        elif kind.format == "unknown":
            detail = (
                "HeOCR could not identify the file format. Check that you can open the file "
                "in its original application, then try exporting it as a PDF."
            )
        elif kind.format == "text":
            detail = "The input looks like plain text. Read it directly or supply the original document."
        elif kind.format in ("eml", "msg"):
            detail = (
                "HeOCR cannot read email messages. Print the message to PDF and try that PDF. "
                "Save attachments separately and try those files directly."
            )
        doc.unread.append(Unread(scope="document", reason="format_not_supported", detail=detail))
        doc.flags.append("not_read")
        if text_form != _text_form.AS_READ:
            _text_form.apply_to_document(doc, text_form)
        return doc
    if os.environ.get("HEOCR_NOTEBOOK_DIAGNOSTICS") == "1":
        doc._hw_diagnostics = {}
    doc._literal_labels = literal_labels and kind.format in ("docx", "pptx")
    doc._docx_fields = docx_fields and kind.format == "docx"
    doc._hybrid = hybrid
    if ocr and form_acceptance and kind.format in ("pdf", *IMAGE_FORMATS):
        doc._form_catalog = _catalog(form_templates)
    if kind.format in ("docx", "xlsx", "pptx", "html", *CONVERSIONS):
        routes.born_digital(doc)
    read_as = CONVERSIONS[kind.format][1] if kind.format in CONVERSIONS else kind.format  # PPT and ODP are read as PPTX, ...
    doc._pptx_text_boxes = pptx_text_boxes and read_as == "pptx"
    doc._pptx_hidden_slides = pptx_hidden_slides and read_as == "pptx"
    doc._xlsx_merge_spans = xlsx_merge_spans and read_as == "xlsx"
    doc._xlsx_split_tables = xlsx_split_tables and read_as == "xlsx"
    doc._xlsx_visible_only = xlsx_visible_only and read_as == "xlsx"
    if progress is not None:
        doc._progress = Reporter(progress)
    callback_error = None
    try:
        _progress.stage(doc, "open")
        with _temporary_models():  # only a temporary model copy (the cache unusable) needs it
            reader(body, doc)
        _progress.stage(doc, "finish")
        routes.finish(doc)
    except _progress.CallbackError as error:
        callback_error = error.__cause__
    finally:
        doc._hybrid = None
        doc._form_catalog = None
        if table_detector is not None:
            doc._table_proposer._on_detection = None
    if callback_error is not None:
        raise callback_error  # as the caller raised it, with its own cause
    for index in detector_pages:
        if index < len(doc.pages):
            doc.pages[index].flags.append(f"table_detector_{table_detector}")
    if repairs:
        from heocr.repairs import repair_hebrew_commas, repair_ocr_date_brackets, repair_ocr_ellipses, repair_ocr_range_order, repair_ocr_sign_order

        repair_hebrew_commas(doc)
        repair_ocr_date_brackets(doc)
        repair_ocr_ellipses(doc)
        repair_ocr_sign_order(doc)
        repair_ocr_range_order(doc)
        if ocr and getattr(doc, "_rtl", False):
            from heocr.ocr.rtl_number_commas import apply_falling

            apply_falling(doc.blocks)
    from heocr.ocr import call_failures

    if ocr and ocr_note_order and (kind.format == "pdf" or kind.format in IMAGE_FORMATS):
        from heocr.pdf.note_order import apply as order_notes

        doc.options["ocr"]["note_order"] = True
        order_notes(doc)
    if document_roles and (kind.format == "pdf" or kind.format in IMAGE_FORMATS):
        from heocr.pdf.document_roles import apply

        apply(doc)
        frames_marked = False
        if kind.format == "pdf":
            from heocr.pdf.frames import mark as mark_frames

            frames_marked = mark_frames(doc, body)
            from heocr.pdf.slide_shapes import mark as mark_slide_shapes

            frames_marked = mark_slide_shapes(doc, body) or frames_marked
        if frames_marked or any("document_roles_ordered" in page.flags for page in doc.pages):
            doc.options["document_roles"] = True
        if kind.format == "pdf":
            if footnote_zones:
                from heocr.pdf.footnote_zone import mark as mark_footnote_zone
                from heocr.pdf.pdfium_lock import PDFIUM

                with PDFIUM:
                    mark_footnote_zone(doc, body)
            from heocr.pdf.footnote_links import mark as mark_footnote_links

            mark_footnote_links(doc, body, endnotes=document_roles)
    if kind.format == "pdf":
        from heocr.pdf.list_items import mark as mark_list_items

        mark_list_items(doc, wide=pdf_wide_lists)
        if pdf_tagged_headings:  # after the lists: an item stays an item
            from heocr.pdf.tagged_headings import mark as mark_tagged_headings

            doc.options["pdf_tagged_headings"] = True
            mark_tagged_headings(doc, body)
    failed = call_failures(doc)
    if form_fields:
        from heocr.pdf.form_fields import mark

        doc.options["form_fields"] = True
        mark(doc)
    if failed:
        # Never silent: a failed or timed-out Tesseract call leaves its reading out wherever it happened.
        doc.flags.append("ocr_call_failed")
        doc.unread.append(
            Unread(scope="document", reason="ocr_call_failed",
                   detail=f"{failed} Tesseract call(s) failed or timed out; what they would have read is missing")
        )
    if join_tables:
        from heocr.pdf.table_continuations import mark

        mark(doc, body if kind.format == "pdf" else None)
    if crnn_word_confidence:
        for block in doc.blocks:
            for line in block.lines or []:
                line._align_words()
    if vlm is not None:
        from heocr.ocr.vlm import read_pages

        read_pages(doc, body, vlm)
    if ocr and repairs and doc._rtl and (kind.format == "pdf" or kind.format in IMAGE_FORMATS):
        from heocr.ocr import note_marks

        note_marks.apply(doc)
    if doc._hw_diagnostics is not None:
        from heocr.handwriting_notebook import report

        report(doc)
    if text_form != _text_form.AS_READ:
        _text_form.apply_to_document(doc, text_form)
    return doc


def _catalog(source):
    if source is None:
        source = os.environ.get("HEOCR_FORM_TEMPLATES") or None
    if source is None:
        return None
    from heocr.form_registration import FormCatalog

    return source if isinstance(source, FormCatalog) else FormCatalog(source)


def _extract_image(source: Source, **options) -> Document:
    body = _source_bytes(source)
    if identify(body).format not in IMAGE_FORMATS:
        raise ValueError("extract_images needs standalone image inputs")
    with _temporary_models():
        return extract(body, **options)


def extract_images(sources: Iterable[Source], *, workers: int = 1, **options) -> Iterator[Document]:
    """Read standalone images in input order with up to eight workers.

    Each input uses the same settings and record format as :func:`extract`.
    Frames of a multi-page image stay in one record. Increase ``workers`` to overlap
    OCR of independent images, with at most that many inputs in flight. Exhaust the
    iterator or close it to join the workers if you stop reading early.
    """
    if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= 8:
        raise ValueError("workers must be an integer from 1 through 8")
    if options.get("ocr", True) and options.get("form_acceptance", True):
        if (catalog := _catalog(options.get("form_templates"))) is not None:
            options["form_templates"] = catalog
    read_image = partial(_extract_image, **options)
    if workers == 1:
        yield from map(read_image, sources)
        return
    sources = iter(sources)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = deque(executor.submit(read_image, source) for source in islice(sources, workers))
        while pending:
            yield pending.popleft().result()
            for source in islice(sources, 1):
                pending.append(executor.submit(read_image, source))
