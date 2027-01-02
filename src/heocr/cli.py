"""The ``heocr`` command."""

from __future__ import annotations

import argparse
import json
import signal
import sys
from os import altsep, sep
from pathlib import Path

from heocr import __version__
from heocr.api import DEFAULT_MODEL, PHOTO_PREPROCESS_MODES, _source_bytes, extract
from heocr.contract import MAX_PAGES
from heocr.convert import CONVERSIONS, SOFFICE_NOT_FOUND
from heocr.handwriting import HandwritingConfig
from heocr.handwriting_page import SEGMENTERS as HW_PAGE_SEGMENTERS, HandwritingPageConfig
from heocr.models import missing_readers
from heocr.ocr import unavailable_reason
from heocr.ocr.convention import CONVENTIONS
from heocr.ocr.phone_profile import PHONE_PROFILES
from heocr.ocr.routes import (
    CAPTURE_MODELS, DEFAULT_DOMAIN, DOMAINS, FAST_MIX_PROFILES, FAST_MIX_TABLE_PROFILES, candidates,
)
from heocr.ocr.specialists import CATEGORIES
from heocr.ocr.vlm import (ARMS as VLM_ARMS, BASE_MODEL as VLM_BASE, BASE_REVISION as VLM_REVISION,
                           DEFAULT_MODE as VLM_DEFAULT_MODE, HEAVY_BASE_MODEL as VLM_HEAVY_BASE,
                           HEAVY_BASE_REVISION as VLM_HEAVY_REVISION, MAX_NEW_TOKENS as VLM_MAX_NEW_TOKENS, MODES as VLM_MODES,
                           VlmConfig)
from heocr.ocr.vlm_vllm import VlmUnavailable


_FORMATS = ("text", "markdown", "json", "docx", "xlsx", "csv", "forms", "hocr", "alto", "pdf")
_BY_SUFFIX = {".md": "markdown", ".markdown": "markdown", ".json": "json", ".txt": "text", ".docx": "docx", ".xlsx": "xlsx", ".csv": "csv",
              ".hocr": "hocr", ".alto": "alto", ".pdf": "pdf"}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="heocr",
        usage="%(prog)s [options] FILE [FILE ...] [-o OUTPUT]\n       %(prog)s --download-model NAME",
        description="Extract Hebrew text from documents. Try heocr page.pdf or heocr page.pdf -o page.txt.",
        epilog="For local release engineering QA, use heocr regress --help.",
    )
    parser.add_argument("file", nargs="*", help="input document(s): PDF, DOCX, DOC, RTF, ODT, XLSX, ODS, XLS, PPTX, ODP, PPT, HTML or an image; "
                        "use - to read from standard input. With several files, -o names an output folder")

    common = parser.add_argument_group("Common options")
    documents = parser.add_argument_group("Document formats and conversion")
    forms = parser.add_argument_group("Forms and tables")
    engines = parser.add_argument_group("OCR engines and models")
    handwriting = parser.add_argument_group("Handwriting")
    reading = parser.add_argument_group("Reading order and text repairs")
    photos = parser.add_argument_group("Photos and scans")
    hybrid = parser.add_argument_group("Hybrid OCR and costs")

    common.add_argument("--workers", type=int, choices=(1, 2), default=1,
                        help="read independent image files concurrently, writing in input order (default: 1)")
    common.add_argument("-o", "--output", help="one input: name a file, e.g. -o page.txt; several inputs: name a folder, e.g. -o out/ (default: standard output for one input)")
    common.add_argument(
        "-f",
        "--format",
        choices=_FORMATS,
        help="output format: text, markdown, hocr, alto, json, forms (hdoc_form.v1 JSON), pdf (searchable PDF), docx (a Word file), xlsx (the tables, a sheet each) or csv (-o NAME.csv writes NAME.csv for one table or NAME-1.csv, NAME-2.csv, ... for several; on standard output a blank line separates tables) (default: from the output suffix, else text)",
    )
    reading.add_argument(
        "--no-repairs",
        action="store_true",
        help="turn every repair rule off: output the extracted text byte for byte",
    )
    common.add_argument("--no-ocr", action="store_true", help="do not run OCR; pages that need it are reported unread")
    common.add_argument("--force-ocr", action="store_true", help="read every PDF page by OCR, ignoring its text layer (a workaround for a text layer heocr reads badly)")
    documents.add_argument("--literal-labels", action="store_true",
                        help="keep literal list labels and only explicit headings in Word and PowerPoint Markdown")
    documents.add_argument("--docx-fields", action=argparse.BooleanOptionalAction, default=True,
                        help="export cached PAGE and NUMPAGES fields from Word paragraphs (on by default; --no-docx-fields turns it off)")
    documents.add_argument("--document-roles", action=argparse.BooleanOptionalAction, default=True,
                        help="tag page headers, footnotes and footers, with pagewise JSON order (on by default; --no-document-roles turns it off)")
    documents.add_argument("--footnote-zones", action=argparse.BooleanOptionalAction, default=True,
                        help="find PDF footnotes below their separator, a block per note (on by default, with the document roles; "
                             "--no-footnote-zones turns it off)")
    documents.add_argument("--pdf-tagged-headings", action="store_true",
                        help="mark the headings that a PDF names in its own structure tags (off by default: a few marks are wrong and most headings are missed)")
    documents.add_argument("--pdf-wide-lists", action=argparse.BooleanOptionalAction, default=True,
                        help="mark bulleted lists in a PDF's text layer, and each numbered or lettered list by itself (on by default; "
                             "--no-pdf-wide-lists marks only a page whose numbers all count on)")
    engines.add_argument("--ocr-line-v6", metavar="MODEL", help="reread Rivok Full prose lines with the pinned local v6 model")
    engines.add_argument("--ocr-line-batch", action="store_true", help="batch Rivok and v6 prose crops within each page (needs --ocr-line-v6)")
    engines.add_argument("--ocr-number-batch", action="store_true", help="batch full-page OCR number-word rereads")
    documents.add_argument("--pdf-inline-brackets", action=argparse.BooleanOptionalAction, default=True,
                        help="recover brackets around witnessed native Latin identifiers inside Hebrew PDF text")
    engines.add_argument("--crnn-model", metavar="MODEL", help="read OCR page prose with a local CPU ONNX line model")
    engines.add_argument("--crnn-sha256", metavar="HEX", help="expected SHA-256 of the ONNX model")
    engines.add_argument("--crnn-convention", choices=CONVENTIONS,
                        help="print convention for a convention-aware local CRNN model")
    engines.add_argument("--nakdan-model", metavar="MODEL", help="use a local ONNX prior for printed Hebrew points")
    engines.add_argument("--nakdan-sha256", metavar="HEX", help="expected SHA-256 of the pointing prior")
    engines.add_argument("--crnn-word-confidence", action="store_true", help="include CRNN word and letter confidence in JSON")
    handwriting.add_argument("--handwriting", metavar="MODEL", help="opt into Kraken on scan pages with a local .safetensors recognizer")
    handwriting.add_argument("--handwriting-sha256", metavar="HEX", help="expected SHA-256 of the handwriting recognizer")
    handwriting.add_argument("--handwriting-mode", choices=("auto", "force"), help="auto gates scan pages, force declares them handwritten")
    handwriting.add_argument("--handwriting-detector", choices=("tags", "geometry"), help="automatic handwriting gate (default: tags)")
    handwriting.add_argument("--handwriting-segmenter", metavar="MODEL", help="local .safetensors segmentation model, required for the tags detector")
    handwriting.add_argument("--handwriting-segmenter-sha256", metavar="HEX", help="expected SHA-256 of the supplied segmenter")
    handwriting.add_argument("--hw-page-path", choices=HW_PAGE_SEGMENTERS, metavar="SEGMENTER",
                        help="read image-only pages whole as handwriting: find the lines with SEGMENTER (kraken-blla: "
                             "Kraken's bundled blla, needs the handwriting extra, probe only; kraken-own: the same Kraken "
                             "path with a local .safetensors model from --hw-page-segmenter; heocr: a local ONNX segmenter, "
                             "provisional; ruled: read only the response bands on a ruled worksheet, requires SciPy)")
    handwriting.add_argument("--hw-page-mode", choices=("force", "auto", "confident", "guarded", "competing"),
                        help="force (default) reads every image-only page this way; auto reads every page as today and "
                             "reads a page again this way when the geometry gate finds it handwritten and its print reading is weak; "
                             "confident prefers a confident handwriting reading even over strong print; "
                             "guarded checks geometry, codes, print and line confidence. Competing compares ink, geometry and CTC evidence "
                             "(guarded and competing require the handwriting-guard extra)")
    handwriting.add_argument("--hw-page-rectify", action="store_true",
                        help="flatten bent sheets before handwriting line detection and return boxes on the original page")
    handwriting.add_argument("--hw-page-segmenter", metavar="MODEL",
                        help="local segmentation model: .safetensors for kraken-own, ONNX for heocr")
    handwriting.add_argument("--hw-page-segmenter-sha256", metavar="HEX", help="expected SHA-256 of --hw-page-segmenter")
    handwriting.add_argument("--hw-page-reader", metavar="MODEL",
                        help="local ONNX handwriting line reader to use instead of the bundled one (same inputs and outputs)")
    handwriting.add_argument("--hw-page-reader-sha256", metavar="HEX", help="expected SHA-256 of --hw-page-reader")
    reading.add_argument(
        "--check-numbers",
        choices=("suspect", "tables", "all", "off"),
        help="read numbers a second time: suspect digit groups of text layers and the numbers of OCR pages, also every table cell, "
             "all amounts and dates, or off (default: suspect, on photos only doubtful numbers that stand alone or in tables)",
    )
    forms.add_argument("--form-templates", metavar="JSON", type=Path,
                        help="local printed form catalog for field verification (default: HEOCR_FORM_TEMPLATES)")
    forms.add_argument("--form-acceptance", action=argparse.BooleanOptionalAction, default=True,
                        help="verify individual fields in known forms for page JSON (default: on)")
    forms.add_argument("--form-fields", action="store_true",
                        help="include supported label/value associations in JSON block checks")
    forms.add_argument("--form-scan-marks", action="store_true",
                        help="verify printed X marks on scanned forms for -f forms")
    forms.add_argument("--form-grid-recovery", action="store_true",
                        help="recover corroborated grid fields from OCR for -f forms")
    forms.add_argument("--join-form-pages", action="store_true",
                        help="join explicitly continued sections across adjacent pages for -f forms")
    documents.add_argument("--no-convert", action="store_true", help="do not convert DOC, RTF, ODT, ODS, XLS, ODP or PPT with LibreOffice; they are reported unread")
    documents.add_argument("--soffice", help="the LibreOffice program (soffice), when it is not on the PATH")
    documents.add_argument("--convert-timeout", type=float, metavar="SECONDS", help="time limit for one LibreOffice conversion (default: 180)")
    documents.add_argument("--max-pages", type=int, default=MAX_PAGES, metavar="N", help=f"read at most N pages or image frames (default: {MAX_PAGES}); the rest are reported unread")
    documents.add_argument("--no-resume", action="store_true", help="do not save or reuse finished pages of long PDFs in your private local cache")
    documents.add_argument("--time-limit", type=float, metavar="SECONDS", help="stop reading a document after SECONDS (none by default); what is left is reported unread")
    common.add_argument("--ocr-lang", default="heb", help="Tesseract language list (default: heb; e.g. heb+eng)")
    engines.add_argument("--psm", type=int, default=3, help="Tesseract page segmentation mode (default: 3)")
    engines.add_argument("--tesseract", help="the tesseract program, when it is not on the PATH")
    engines.add_argument(
        "--ocr-model",
        metavar="MODEL",
        help="OCR model. Use auto for experimental Automatic routing across the four measured models. "
        f"Use a versioned model ID or select one with {', '.join(DOMAINS)}. "
        "Use stock for Tesseract's installed language data or pass a local .traineddata path. "
        f"The default for Hebrew OCR is {DEFAULT_DOMAIN} (Modern MEASURED), with stock fallback when unavailable.",
    )
    engines.add_argument(
        "--download-model",
        metavar="NAME",
        help="install a SHA-256-verified model in the local cache (the default recognizer and the photo detector are already in the release wheel). "
        "The kind's name works too for a model of old, literary or pointed print "
        "(old-print, modern-literature, pointed). Use fullypointed for the optional reader and its prerequisites. "
        "Use auto for the four measured models, the photo detector and the standard line readers.",
    )
    reading.add_argument("--reading-order", choices=("network", "rules"), default="network",
                        help="how the lines of a page read by OCR are put in order: by the bundled order network (default) or by heocr's rules")
    ink_gaps = reading.add_mutually_exclusive_group()
    ink_gaps.add_argument("--ocr-ink-gap-split", action="store_true", default=None,
                        help="split scan boxes at gaps confirmed by ink and nearby rows (default)")
    ink_gaps.add_argument("--no-ocr-ink-gap-split", dest="ocr_ink_gap_split", action="store_false",
                        help="keep scan boxes whole at ink gaps")
    numeric = reading.add_mutually_exclusive_group()
    numeric.add_argument("--ocr-numeric-alternatives", action="store_true", default=None,
                        help="verify certain numeric alternatives by rereading the same scan line crop (default)")
    numeric.add_argument("--no-ocr-numeric-alternatives", dest="ocr_numeric_alternatives", action="store_false",
                        help="skip the numeric reread of scan line crops")
    leaders = reading.add_mutually_exclusive_group()
    leaders.add_argument("--ocr-print-dot-leaders", action="store_true", default=None,
                         help="transcribe printed dot leaders on other Hebrew scans as well as gazette covers")
    leaders.add_argument("--no-ocr-print-dot-leaders", dest="ocr_print_dot_leaders", action="store_false",
                         help="skip transcribing printed dot leaders, including on gazette covers")
    reading.add_argument("--ocr-verified-gutters", action="store_true",
                        help="experimental: split scan notes and numeric table cells at corroborated gutters")
    reading.add_argument("--ocr-gutter-reread", action="store_true",
                        help="experimental: read a margin note and adjacent body line in separate crops")
    wrapped = reading.add_mutually_exclusive_group()
    wrapped.add_argument("--ocr-wrapped-rule-tables", action="store_true", default=None,
                        help="recover wrapped table rows between matching rules on scans (default)")
    wrapped.add_argument("--no-ocr-wrapped-rule-tables", dest="ocr_wrapped_rule_tables", action="store_false",
                        help="skip wrapped-row recovery between table rules on scans")
    reading.add_argument("--ocr-note-order", action=argparse.BooleanOptionalAction, default=True,
                        help="order detached display sidebars and cited section notes on Hebrew OCR pages (default: on)")
    official = reading.add_mutually_exclusive_group()
    official.add_argument("--ocr-official-order", action="store_true", default=None,
                        help="put a detached folio after its imprint on supported scanned Hebrew gazettes (default)")
    official.add_argument("--no-ocr-official-order", dest="ocr_official_order", action="store_false",
                        help="keep detached gazette folios where OCR placed them")
    pointed = reading.add_mutually_exclusive_group()
    pointed.add_argument("--ocr-pointed", choices=("fullypointed",), default=True,
                         help="For scans of pages that are pointed throughout. On partly pointed pages it can leave marks out. "
                              "For those, and for phone photos, keep the default reader.")
    pointed.add_argument("--no-ocr-pointed", dest="ocr_pointed", action="store_false",
                         help="read pointed print with the default model too: no pointed sample, no switch, no suggestion")
    reading.add_argument("--text-form", choices=("as_read", "nfc", "unicode"), default="as_read",
                        help="how the output text is spelled: as_read (default) keeps it exactly as read; nfc applies "
                             "Unicode NFC and writes Hebrew presentation forms and Yiddish ligatures as plain letters and "
                             "marks; unicode also writes geresh, gershayim and maqaf for an ASCII apostrophe, double quote "
                             "or hyphen between Hebrew letters (a colon stays a colon; no reader produces teamim)")
    handwriting.add_argument("--no-handwriting-lines", dest="handwriting_lines", action="store_false",
                        help="never read a one-line image again with the handwriting reader; keep the print reading")
    handwriting.add_argument("--hw-auto-page", action=argparse.BooleanOptionalAction, default=True,
                        help="detect ruled notebooks and compare handwritten worksheet responses (default: on)")
    handwriting.add_argument("--hw-auto-line", action="store_true",
                        help="try the handwriting reader first on a detected single line in a wide single-frame image")
    handwriting.add_argument("--hw-nc", action="store_true",
                        help="read handwriting with the NON-COMMERCIAL reader heocr-reader-handwriting-nc (CC BY-NC-SA "
                             "4.0, based on Mishkefet-v1 by Itay Inbar); download it first")
    handwriting.add_argument("--hw-nc-bundle", metavar="DIR", type=Path,
                        help="like --hw-nc, with a local NC bundle: DIR holds PINS.json and the files it pins")
    handwriting.add_argument("--hw-nc-line", action="store_true",
                        help="read a single-frame image as one handwritten line, using --hw-nc or --hw-nc-bundle")
    handwriting.add_argument("--hw-nc-half-char-lm", action="store_true",
                        help="halve the character language model weight when using --hw-nc or --hw-nc-bundle")
    engines.add_argument("--ocr-capture-type", choices=CAPTURE_MODELS,
                        help="opt into experimental OCR routing for a declared capture")
    engines.add_argument("--ocr-router", choices=("v2", "specialist"),
                        help="opt into capture routing or category specialist routing")
    engines.add_argument("--ocr-category", choices=CATEGORIES, help="print category for specialist routing")
    engines.add_argument("--ocr-specialist-config", type=Path, help="local JSON routing table for specialist routing")
    engines.add_argument("--ocr-layout", choices=("v1",),
                        help="enable geometric OCR layout for columns, cells, mixed runs and clipped edges")
    forms.add_argument("--tables", choices=("tableformer",),
                        help="opt into local TableFormer table proposals")
    forms.add_argument("--join-tables", action="store_true",
                        help="join verified table continuations in CSV/XLSX, keeping the first header")
    forms.add_argument("--tables-models", type=Path, metavar="DIR",
                        help="directory holding the pinned TableFormer and layout models")
    engines.add_argument("--ocr-old-print-model", metavar="MODEL",
                        help="enable historical-print detection with router v2 and a pinned local P-hist v2 model")
    hybrid.add_argument("--ocr-hybrid", choices=("haiku",),
                        help="consent to sending selected OCR images to Anthropic (uses ANTHROPIC_API_KEY)")
    hybrid.add_argument("--ocr-hybrid-old-print", action="store_true",
                        help="declare old print and also send a local R8b OCR draft for correction")
    hybrid.add_argument("--ocr-hybrid-confidence", type=float, metavar="SCORE",
                        help="with router v2, send only line crops and local OCR below this score (0 to 100)")
    hybrid.add_argument("--ocr-hybrid-max-usd", metavar="USD",
                        help="cap the Anthropic list-price cost per document (default: 1.00)")
    hybrid.add_argument("--ocr-hybrid-dry-run", action="store_true",
                        help="estimate the document's cost upper bound locally without sending anything")
    engines.add_argument("--profile", choices=(*PHONE_PROFILES, *FAST_MIX_PROFILES),
                        help="use an opt-in phone or mixed-capture OCR profile")
    photos.add_argument("--phone-model", type=Path, metavar="FILE",
                        help="local .traineddata for the phone-specialist line slot")
    photos.add_argument("--phone-model-sha256", metavar="HEX",
                        help="required SHA-256 of the local phone specialist model")
    photos.add_argument("--ocr-phone-latin-edges", action="store_true",
                        help="reread isolated mixed-script headers and footers on near phone captures with fast-mix")
    photos.add_argument("--ocr-oblique-rivok", action="store_true",
                        help="use local Rivok Full on supported rectified phone lines with fast-mix")
    photos.add_argument("--ocr-issuer-staggered-lanes", action="store_true",
                        help="split overlapping OCR lines at a supported issuer lane boundary with fast-mix")
    photos.add_argument("--ocr-retry-empty", action="store_true",
                        help="experimental: read a page again with a local threshold when it comes out with no word")
    photos.add_argument("--ocr-straighten-photos", action="store_true",
                        help="experimental: straighten image inputs turned by more than 3 degrees before OCR")
    reading.add_argument("--ocr-flag-numbers", action="store_true",
                        help="experimental: flag numbers the OCR text may have missed; no text changes")
    documents.add_argument("--pptx-text-boxes", action=argparse.BooleanOptionalAction, default=True,
                        help="mark distinct side-by-side native text boxes in PowerPoint")
    documents.add_argument("--pptx-hidden-slides", action="store_true",
                        help="read PowerPoint slides hidden in the presentation too (by default each is one unread entry)")
    documents.add_argument("--xlsx-merge-spans", action="store_true",
                        help="preserve native Excel merge spans across otherwise empty rows and columns")
    documents.add_argument("--xlsx-visible-only", action="store_true",
                        help="omit hidden Excel sheets, rows and columns from text and Markdown only, with counts")
    documents.add_argument("--xlsx-split-tables", action="store_true",
                        help="read each block of rows between empty rows of an Excel sheet as a table of its own")
    reading.add_argument("--ocr-boundary-punctuation", action="store_true",
                        help="experimental: corroborate visible word-boundary punctuation on modern raster pages")
    reading.add_argument("--ocr-rtl-number-commas", action="store_true",
                        help="experimental: keep visibly separated numbers in right-to-left lists on scans")
    reading.add_argument("--ocr-drop-leaders", action="store_true",
                        help="experimental: paint over the dotted leaders of fill-in forms before OCR")
    reading.add_argument("--ocr-tick-boxes", action=argparse.BooleanOptionalAction, default=None,
                        help="find printed tick boxes on scans and say which are marked (default: on)")
    forms.add_argument("--ocr-digit-boxes", action=argparse.BooleanOptionalAction, default=None,
                        help="read numbers written one digit to a box on scans (default: on)")
    reading.add_argument("--ocr-under-stamps", choices=["off", "colour", "all"], default=None,
                        help="take stamps, pens and shading in another ink out before reading: coloured ink only (default), or all, with paler ink and grey shading")
    reading.add_argument("--ocr-recover-lines", action=argparse.BooleanOptionalAction, default=True,
                        help="recover missed OCR lines in all image formats, and short text left out of scans (default: on)")
    engines.add_argument("--ocr-numeric-lattice", metavar="FILE",
                        help="refine dense numeric scans with a local JSON lattice model (enables grid and turns)")
    engines.add_argument("--ocr-numeric-lattice-sha256", metavar="HEX",
                        help="required SHA-256 of the local numeric lattice model")
    forms.add_argument("--ocr-numeric-headers", action=argparse.BooleanOptionalAction, default=None,
                        help="group merged titles and ruled headers on dense numeric scans (default: on)")
    forms.add_argument("--ocr-numeric-grid", action=argparse.BooleanOptionalAction, default=None,
                        help="try the bundled numeric lattice (default: automatic on table-like scans)")
    forms.add_argument("--ocr-table-turns", action="store_true",
                        help="force the four-way numeric orientation check even outside automatic table detection")
    photos.add_argument("--ocr-try-turns", action=argparse.BooleanOptionalAction, default=None,
                        help="read a page on its side or head, when it does not read well as it stands (default: on)")
    photos.add_argument("--ocr-photo-pieces", action=argparse.BooleanOptionalAction, default=None,
                        help="read a photographed page piece by piece, with the text detector (default: on)")
    engines.add_argument("--ocr-line-reader", action=argparse.BooleanOptionalAction, default=None,
                        help="read the lines of scans with HeOCR's line reader; Tesseract finds them (default: on)")
    reading.add_argument("--join-paragraphs", action=argparse.BooleanOptionalAction, default=True,
                        help="in text, Markdown and Word, join the printed lines of an OCR or PDF text-layer paragraph into one; --no-join-paragraphs "
                             "keeps every line as read (default: on)")
    reading.add_argument("--ocr-footer-order", action="store_true",
                        help="finish the body before an isolated footer on fast-mix scan and issuer OCR pages")
    photos.add_argument("--ocr-phone-geometry", action="store_true",
                        help="reread isolated lines on angled phone images with supported paper edges")
    forms.add_argument("--ocr-scan-tables", action=argparse.BooleanOptionalAction, default=None,
                        help="find tables on scanned pages with the bundled page detector, also with an open frame or partial rules; "
                             "--no-ocr-scan-tables turns it off (default: on with OCR)")
    forms.add_argument("--ocr-phone-tables", action="store_true",
                        help="recover ruled table and form grids on angled phone images")
    photos.add_argument("--ocr-phone-max-edge", type=int, metavar="PX",
                        help="limit the OCR raster's long edge for standalone phone images")
    photos.add_argument("--photo-preprocess", choices=PHOTO_PREPROCESS_MODES,
                        help="select Otsu thresholding for phone photos, with optional 300 DPI retry for unread ink")
    common.add_argument("-q", "--quiet", action="store_true", help="do not report unread parts on stderr (a missing OCR model is still reported)")
    parser.add_argument("--version", action="version", version=f"heocr {__version__}")
    vlm = parser.add_argument_group("Whole-page VLM (opt-in; heavy: heocr[heavy] and an 80 GB CUDA GPU; light: heocr[vlm], a GPU in practice; "
                                    "used by itself only on pages with a table, on a CUDA GPU with the models already here)")
    vlm.add_argument("--no-vlm", action="store_true",
                     help="never use the VLM by itself (it runs only on a CUDA GPU with its models on this machine; also $HEOCR_VLM=off)")
    vlm.add_argument("--vlm-base", metavar="DIR_OR_HF_REF",
                     help=f"the base model: heavy, a local snapshot of {VLM_HEAVY_BASE} (revision {VLM_HEAVY_REVISION[:12]}) "
                          f"or hf://{VLM_HEAVY_BASE}@{VLM_HEAVY_REVISION}; light, a local snapshot of {VLM_BASE} "
                          f"(revision {VLM_REVISION[:12]})")
    vlm.add_argument("--vlm-adapter", metavar="DIR_OR_HF_REF",
                     help="the adapter: local directory or hf://OWNER/REPO@COMMIT (default: the arm's published adapter)")
    vlm.add_argument("--vlm-mode", choices=sorted(VLM_MODES),
                     help=f"heavy: the 32B reader on vLLM; light: the 8B reader on transformers (default: {VLM_DEFAULT_MODE})")
    vlm.add_argument("--vlm-arm", choices=sorted(VLM_ARMS),
                     help="which pinned model, adapter and decoding (default: the mode's, "
                          + ", ".join(f"{mode} {arm}" for mode, arm in sorted(VLM_MODES.items())) + ")")
    vlm.add_argument("--vlm-device", choices=("auto", "cpu", "cuda"), help="VLM device (default: CUDA when available, otherwise CPU; heavy: CUDA only)")
    vlm.add_argument("--vlm-max-new-tokens", type=int, metavar="N", help=f"generation limit per page (default: {VLM_MAX_NEW_TOKENS})")
    vlm.add_argument("--vlm-batch", type=int, metavar="N", help="heavy: pages per vLLM batch (default: 32)")
    vlm.add_argument("--vlm-merged-dir", metavar="DIR", help="heavy: where the merged bf16 model is kept (default: under the model cache)")
    return parser


def _input_source(file: str) -> Path | bytes:
    if file != "-":
        return Path(file)
    from heocr.api import MAX_FILE_BYTES

    stream = getattr(sys.stdin, "buffer", None)
    if stream is None:
        raise ValueError("binary standard input is unavailable")
    # Read one extra byte to reject oversized input without buffering the rest.
    body = stream.read(MAX_FILE_BYTES + 1)
    if len(body) > MAX_FILE_BYTES:
        raise ValueError(f"standard input exceeds the limit of {MAX_FILE_BYTES} bytes")
    return body


def _terminate(signum, frame) -> None:
    # Python's default for SIGTERM ends the process at once; leaving through SystemExit runs the context managers
    # and atexit handlers that remove temporary folders (and subprocess.run kills a running Tesseract on the way).
    raise SystemExit(128 + signal.SIGTERM)


def main(argv: list[str] | None = None) -> int:
    """The command line. SIGTERM ends it with status 143 after the usual clean-up; library use installs no handler."""
    from heocr import _updates
    from heocr._image_batch import command

    worker = _updates.check()
    try:
        with command():
            return _run_with_signals(argv)
    finally:
        if worker is not None:
            worker.join(timeout=0.5)


def _run_with_signals(argv):
    if signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL:  # ignored, or the calling program has its own
        return _main(argv)
    try:
        signal.signal(signal.SIGTERM, _terminate)
    except (ValueError, OSError):  # not the main thread, or signals cannot be set here
        return _main(argv)
    try:
        return _main(argv)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)


def _main(argv: list[str] | None = None) -> int:
    from heocr.pdf import resume

    try:
        with resume.command() as checkpoints:
            return _command(argv, checkpoints)
    except KeyboardInterrupt:
        return 130


def _command(argv, checkpoints) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["regress"]:
        from heocr.regress import main as regress

        return regress(argv[1:])
    parser = _parser()
    args = parser.parse_args(argv)
    if args.download_model:
        if args.profile or args.phone_model is not None or args.phone_model_sha256 is not None:
            parser.error("phone specialist options cannot download a model")
        if args.ocr_hybrid_dry_run:
            parser.error("--ocr-hybrid-dry-run cannot download a model")
        from heocr.models import (
            FULLYPOINTED_LINE_READER, ModelError, deprecated_model_alias, download, files_for, other_files, public_model_id,
        )

        if notice := deprecated_model_alias(args.download_model):
            print(f"heocr: {notice}", file=sys.stderr)
        if args.download_model == "auto":
            names = (*candidates().values(), *(name for name in other_files() if name != FULLYPOINTED_LINE_READER.name))
        else:
            names = files_for(args.download_model)
        try:
            for name in names:
                path = download(name)
                print(f"heocr: {public_model_id(name)} is ready ({path.name}, sha256 checked)", file=sys.stderr)
        except (ModelError, OSError) as exc:
            print(f"heocr: {exc}", file=sys.stderr)
            if str(exc).startswith("unknown model"):
                print(f"heocr: or a kind of print: {', '.join(candidates())}; or auto for all", file=sys.stderr)
            return 1
        return 0
    if not args.file:
        parser.error("a file is required")
    if args.output is not None:
        # Path strips a trailing separator, even if the intended folder doesn't exist.
        raw = args.output
        args.output = Path(raw)
        if len(args.file) == 1 and (raw.endswith((sep, altsep or sep)) or args.output.is_dir()):
            print("heocr: for one input, -o needs a file name. Try -o out/page.txt in an existing folder.", file=sys.stderr)
            return 1
    if args.ocr_hybrid_dry_run:
        if len(args.file) > 1:
            parser.error("--ocr-hybrid-dry-run reads one file at a time")
        if args.profile or args.phone_model is not None or args.phone_model_sha256 is not None:
            parser.error("phone specialist options are for local OCR")
        if args.ocr_hybrid is None or args.no_ocr:
            parser.error("--ocr-hybrid-dry-run requires --ocr-hybrid haiku and OCR")
        from heocr.ocr.hybrid import estimate_cost, parse_cap, parse_confidence

        try:
            confidence = parse_confidence(args.ocr_hybrid_confidence, router=args.ocr_router,
                                          old_print=args.ocr_hybrid_old_print or args.ocr_old_print_model is not None)
            cap = parse_cap(args.ocr_hybrid_max_usd)
            estimate = estimate_cost(_input_source(args.file[0]), max_pages=args.max_pages, cap=cap)
            if confidence is not None:
                estimate["confidence_below"] = confidence
                if confidence == 0:
                    estimate["estimated_max_usd"] = "0"
            report = json.dumps(estimate, indent=2) + "\n"
            if args.output:
                args.output.write_text(report, encoding="utf-8")
            else:
                sys.stdout.write(report)
        except (OSError, ValueError, EOFError) as exc:
            print(f"heocr: {exc}", file=sys.stderr)
            return 1
        return 0
    if len(args.file) > 1:
        if not args.output:
            parser.error("with several input files, -o must name an output folder")
        if "-" in args.file:
            parser.error("standard input (-) can only be read on its own")
    fmt = args.format or "text"
    if not args.format and len(args.file) == 1 and args.output:
        fmt = ("alto" if args.output.name.lower().endswith(".alto.xml")
               else _BY_SUFFIX.get(args.output.suffix.lower(), "text"))
    if fmt == "pdf" and not args.output and sys.stdout.isatty():
        parser.error("give -o FILE.pdf or redirect the PDF output")
    if fmt in ("docx", "xlsx") and not args.output and sys.stdout.isatty():
        parser.error(f"a {'Word' if fmt == 'docx' else 'workbook'} file is not shown on a terminal: give -o FILE.{fmt}, or redirect the output")
    if args.workers > 1:
        if len(args.file) < 2 or fmt not in ("text", "markdown", "json"):
            parser.error("--workers 2 requires multiple image files and text, Markdown or JSON output")
        if args.ocr_hybrid or args.vlm_base is not None or args.tables is not None:
            parser.error("--workers 2 is for local image reading without optional table or VLM models")
    try:
        vlm = None if args.no_vlm else "auto"
        if any(value is not None for value in (args.vlm_base, args.vlm_adapter, args.vlm_mode, args.vlm_arm, args.vlm_device,
                                               args.vlm_max_new_tokens, args.vlm_batch, args.vlm_merged_dir)):
            if args.vlm_base is None:
                raise ValueError("the VLM reader needs --vlm-base")
            if args.no_vlm:
                raise ValueError("--no-vlm cannot be combined with the VLM options")
            vlm = VlmConfig(args.vlm_base, args.vlm_adapter, arm=args.vlm_arm, mode=args.vlm_mode,
                            device=args.vlm_device or "auto",
                            max_new_tokens=VLM_MAX_NEW_TOKENS if args.vlm_max_new_tokens is None else args.vlm_max_new_tokens,
                            batch=32 if args.vlm_batch is None else args.vlm_batch, merged_dir=args.vlm_merged_dir)
        handwriting = None
        if args.handwriting is not None:
            handwriting = HandwritingConfig(
                args.handwriting, args.handwriting_sha256 or "", args.handwriting_mode or "auto",
                args.handwriting_segmenter, args.handwriting_segmenter_sha256,
                detector=args.handwriting_detector or "tags",
            )
        elif any((args.handwriting_sha256, args.handwriting_mode, args.handwriting_segmenter,
                  args.handwriting_segmenter_sha256, args.handwriting_detector)):
            raise ValueError("handwriting options require --handwriting MODEL")
        if args.hw_page_path is not None:
            if handwriting is not None:
                raise ValueError("--hw-page-path and --handwriting are two routes: choose one")
            handwriting = HandwritingPageConfig(
                args.hw_page_path, args.hw_page_mode or "force", args.hw_page_segmenter, args.hw_page_segmenter_sha256,
                args.hw_page_reader, args.hw_page_reader_sha256, reader_nc=args.hw_nc_bundle or args.hw_nc or None,
                reader_nc_half_char_lm=args.hw_nc_half_char_lm, rectify=args.hw_page_rectify)
        elif args.hw_page_rectify or any(value is not None for value in (
                args.hw_page_mode, args.hw_page_segmenter, args.hw_page_segmenter_sha256,
                args.hw_page_reader, args.hw_page_reader_sha256)):
            raise ValueError("the --hw-page-* options require --hw-page-path SEGMENTER")
        if args.hw_nc or args.hw_nc_bundle:
            from heocr.ocr.handwriting_nc import HTR_FORMAT, bundle_format

            htr = bundle_format(args.hw_nc_bundle) == HTR_FORMAT
            if htr and args.hw_nc_half_char_lm:
                raise ValueError("--hw-nc-half-char-lm needs an NC bundle with a character language model")
            print("heocr: --hw-nc reads handwriting with a model licensed CC BY-NC-SA 4.0"
                  + ("" if htr else " (based on Mishkefet-v1 by Itay Inbar)")
                  + ": non-commercial use only.", file=sys.stderr)
        if args.ocr_hybrid and not args.no_ocr:
            if args.ocr_hybrid_confidence is not None:
                content = "Selected line images and their local OCR drafts"
            else:
                content = "Page images and local OCR drafts" if args.ocr_hybrid_old_print else "Page images"
            print(f"heocr: {content} may be sent to Anthropic when ANTHROPIC_API_KEY is set.", file=sys.stderr)
        # No --ocr-model: heocr.extract's own default, which decides the model and the stock fallback.
        from heocr.models import deprecated_model_alias

        if args.ocr_model is not None and (notice := deprecated_model_alias(args.ocr_model)):
            print(f"heocr: {notice}", file=sys.stderr)
        ocr_model = DEFAULT_MODEL if args.ocr_model is None else args.ocr_model
    except (OSError, ValueError, VlmUnavailable) as exc:
        print(f"heocr: {exc}", file=sys.stderr)
        return 1
    if len(args.file) > 1:
        suffix = {"text": ".txt", "markdown": ".md", "json": ".json", "forms": ".json", "alto": ".alto.xml"}.get(fmt, f".{fmt}")
        outputs = [(name, args.output / f"{Path(name).stem}{suffix}") for name in args.file]
        if len({str(output).casefold() for _, output in outputs}) != len(outputs):  # one file on a case-blind disk
            parser.error("several input files would write to the same output file; rename one of them")
        try:
            args.output.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            print(f"heocr: {exc}", file=sys.stderr)
            return 1
    else:
        outputs = [(args.file[0], args.output)]
    inputs = [Path(name) for name, _ in outputs if name != "-"]
    for _, output in outputs:
        if output is not None and any(_same_file(output, path) for path in inputs):
            parser.error(f"the output {output} is one of the input files; write it elsewhere")
    read = extract
    if args.workers > 1:
        from heocr._image_batch import ordered_reader

        read = ordered_reader(outputs)
    status, pointed_hint_shown, table_hint_shown, tesseract_hint_shown = 0, False, False, False
    csv_written: dict[str, str] = {}  # table file (one file on a case-blind disk) -> the input it came from
    for name, output in outputs:
        checkpoints.prepare(args)
        try:
            source = _input_source(name)
            if fmt in ("hocr", "alto", "pdf"):
                # Use exactly the same bytes for recognition and ink fitting.
                source = _source_bytes(source)
            doc = read(
                source,
                repairs=not args.no_repairs,
                ocr=not args.no_ocr,
                ocr_lang=args.ocr_lang,
                ocr_psm=args.psm,
                tesseract=args.tesseract,
                ocr_model=ocr_model,
                ocr_pointed=args.ocr_pointed,
                handwriting_lines=args.handwriting_lines,
                handwriting_auto_page=args.hw_auto_page,
                handwriting_auto_line=args.hw_auto_line,
                handwriting_nc=args.hw_nc_bundle or args.hw_nc or None,
                handwriting_nc_line=args.hw_nc_line,
                handwriting_nc_half_char_lm=args.hw_nc_half_char_lm and (
                    args.hw_page_path is None or (args.hw_page_mode in ("auto", "confident", "guarded", "competing") and args.handwriting_lines)),
                reading_order=args.reading_order,
                pdf_inline_brackets=args.pdf_inline_brackets,
                ocr_router=args.ocr_router,
                ocr_category=args.ocr_category,
                ocr_specialist_config=args.ocr_specialist_config,
                ocr_layout=args.ocr_layout,
                ocr_old_print_model=args.ocr_old_print_model,
                ocr_hybrid=args.ocr_hybrid,
                ocr_hybrid_old_print=args.ocr_hybrid_old_print,
                ocr_hybrid_confidence=args.ocr_hybrid_confidence,
                ocr_hybrid_max_usd=args.ocr_hybrid_max_usd,
                ocr_capture_type=args.ocr_capture_type,
                ocr_line_v6=args.ocr_line_v6,
                ocr_line_batch=args.ocr_line_batch,
                ocr_number_batch=args.ocr_number_batch,
                photo_preprocess=args.photo_preprocess,
                ocr_phone_geometry=args.ocr_phone_geometry,
                ocr_phone_tables=args.ocr_phone_tables,
                ocr_scan_tables=args.ocr_scan_tables,
                ocr_table_turns=args.ocr_table_turns,
                ocr_numeric_grid=args.ocr_numeric_grid,
                ocr_numeric_headers=args.ocr_numeric_headers,
                ocr_numeric_lattice=args.ocr_numeric_lattice,
                ocr_numeric_lattice_sha256=args.ocr_numeric_lattice_sha256,
                ocr_phone_max_edge=args.ocr_phone_max_edge,
                profile=args.profile,
                ocr_phone_latin_edges=args.ocr_phone_latin_edges,
                ocr_oblique_rivok=args.ocr_oblique_rivok,
                ocr_issuer_staggered_lanes=args.ocr_issuer_staggered_lanes,
                ocr_footer_order=args.ocr_footer_order,
                ocr_note_order=args.ocr_note_order,
                ocr_boundary_punctuation=args.ocr_boundary_punctuation,
                ocr_numeric_alternatives=args.ocr_numeric_alternatives,
                ocr_rtl_number_commas=args.ocr_rtl_number_commas,
                ocr_official_order=args.ocr_official_order,
                ocr_ink_gap_split=args.ocr_ink_gap_split,
                ocr_verified_gutters=args.ocr_verified_gutters,
                ocr_gutter_reread=args.ocr_gutter_reread,
                ocr_wrapped_rule_tables=args.ocr_wrapped_rule_tables,
                ocr_retry_empty=args.ocr_retry_empty,
                ocr_straighten_photos=args.ocr_straighten_photos,
                ocr_flag_numbers=args.ocr_flag_numbers,
                ocr_drop_leaders=args.ocr_drop_leaders,
                ocr_print_dot_leaders=args.ocr_print_dot_leaders,
                ocr_tick_boxes=args.ocr_tick_boxes,
                ocr_digit_boxes=args.ocr_digit_boxes,
                ocr_under_stamps={"off": False, "all": True}.get(args.ocr_under_stamps, args.ocr_under_stamps),
                ocr_recover_lines=args.ocr_recover_lines,
                ocr_try_turns=args.ocr_try_turns,
                ocr_photo_pieces=args.ocr_photo_pieces,
                ocr_line_reader=args.ocr_line_reader,
                document_roles=args.document_roles,
                footnote_zones=args.footnote_zones,
                pdf_wide_lists=args.pdf_wide_lists,
                pdf_tagged_headings=args.pdf_tagged_headings,
                docx_fields=args.docx_fields,
                literal_labels=args.literal_labels,
                phone_model=args.phone_model,
                phone_model_sha256=args.phone_model_sha256,
                force_ocr=args.force_ocr,
                crnn_model=args.crnn_model,
                crnn_sha256=args.crnn_sha256,
                crnn_convention=args.crnn_convention,
                nakdan_model=args.nakdan_model,
                nakdan_sha256=args.nakdan_sha256,
                crnn_word_confidence=args.crnn_word_confidence,
                handwriting=handwriting,
                vlm=vlm,
                check_numbers=False if args.check_numbers == "off" else args.check_numbers,
                form_fields=args.form_fields or fmt == "forms",
                form_templates=args.form_templates,
                form_acceptance=args.form_acceptance,
                form_scan_marks=args.form_scan_marks and fmt == "forms",
                form_grid_recovery=args.form_grid_recovery and fmt == "forms",
                convert=not args.no_convert,
                soffice=args.soffice,
                convert_timeout=args.convert_timeout,
                max_pages=args.max_pages,
                time_limit=args.time_limit,
                pptx_text_boxes=args.pptx_text_boxes,
                pptx_hidden_slides=args.pptx_hidden_slides,
                xlsx_merge_spans=args.xlsx_merge_spans,
                xlsx_split_tables=args.xlsx_split_tables,
                xlsx_visible_only=args.xlsx_visible_only,
                text_form=args.text_form,
                tables=args.tables,
                tables_models=args.tables_models,
                join_tables=args.join_tables,
                join_paragraphs=args.join_paragraphs,
            )
            if fmt == "pdf":
                from heocr.pdf.searchable import searchable_pdf, write_searchable_pdf

                if output:
                    write_searchable_pdf(doc, source, output)
                    layout = None
                else:
                    layout = searchable_pdf(doc, source)
            elif fmt == "hocr":
                layout = doc.to_hocr(source)
            elif fmt == "alto":
                layout = doc.to_alto(source)
        except ImportError as exc:
            if args.tables is None and args.profile not in FAST_MIX_TABLE_PROFILES:
                raise
            print(f"heocr: {exc}", file=sys.stderr)
            status = 1
            continue
        except (OSError, ValueError, VlmUnavailable) as exc:
            where = f"{name}: " if len(outputs) > 1 else ""
            print(f"heocr: {where}{exc}", file=sys.stderr)
            status = 1
            continue
        try:
            if fmt in ("hocr", "alto", "pdf"):
                out = layout
            elif fmt == "csv":
                text = _csv(doc, output, name, csv_written)
                out = None if text is None else text.encode("utf-8")  # bytes: CRLF stays CRLF on every platform
            elif fmt == "docx":
                out = doc.to_docx()
            elif fmt == "xlsx":
                out = doc.to_xlsx()
            elif fmt == "json":
                out = doc.to_json() + "\n"
            elif fmt == "forms":
                out = json.dumps(doc.to_forms(join_pages=args.join_form_pages), ensure_ascii=False, indent=2) + "\n"
            elif fmt == "markdown":
                out = doc.markdown
            else:
                out = doc.text
            if out is None:
                pass  # written already, one file per table
            elif isinstance(out, bytes):
                if output:
                    output.write_bytes(out)
                else:
                    sys.stdout.buffer.write(out)
            elif output:
                output.write_text(out, encoding="utf-8")
            else:
                if hasattr(sys.stdout, "reconfigure"):
                    sys.stdout.reconfigure(encoding="utf-8")
                sys.stdout.write(out)
            if checkpoints.file is not None and not output:
                sys.stdout.flush()
            checkpoints.stop(complete="time_limit_reached" not in doc.flags)
        except OSError as exc:
            where = f"{name}: " if len(outputs) > 1 else ""
            print(f"heocr: {where}{exc}", file=sys.stderr)
            status = 1
            continue
        # OCR that could not start changes the results, so it is reported even with --quiet.
        if "tesseract_unavailable" in doc.flags and not tesseract_hint_shown:
            tesseract_hint_shown = True  # once, however many files
            print(_tesseract_warning(doc), file=sys.stderr)
        if not args.no_ocr and _ocr_never_started(doc):
            print(f"heocr: {name + ': ' if len(outputs) > 1 else ''}nothing was read, because OCR could not start "
                  f"({unavailable_reason(doc)})", file=sys.stderr)
            status = 1
        # A missing OCR model changes them too.
        for line in _model_warnings(doc):
            print(line, file=sys.stderr)
        if "photo_detector_unavailable" in doc.flags:
            print("heocr: the photo reader (ppocrv5_mobile_det.onnx) could not be opened, so this page was read "
                  "the ordinary way. If the file is missing, run heocr --download-model ppocrv5_mobile_det.", file=sys.stderr)
        if "print_line_reader_unavailable" in doc.flags:
            print("heocr: old, literary and pointed print is read better with its line reader, which is not installed. "
                  "Release wheels of heocr include it; otherwise run heocr --download-model heocr_lines_print once (17 MB).", file=sys.stderr)
        if "handwriting_forced_unread" in doc.flags:
            pages = sorted({item.page + 1 for item in doc.unread if item.reason == "handwriting_forced_unread" and item.page is not None})
            print(f"heocr: {name + ': ' if len(outputs) > 1 else ''}handwriting mode is force, and the handwriting route could not read page(s) "
                  f"{', '.join(map(str, pages))}; they are left unread, not read with print OCR (see unread in the JSON record).",
                  file=sys.stderr)
            status = 1
        if "fullypointed_line_reader_unavailable" in doc.flags:
            print("heocr: the fully pointed reader is unavailable. Using the usual fallback. "
                  "Run heocr --download-model fullypointed once.", file=sys.stderr)
        if "pointed_line_reader_unavailable" in doc.flags:
            print("heocr: pointed print is read better with its own line reader, which is not installed, so the print line reader "
                  "read it. Run heocr --download-model pointed once (18.3 MB).", file=sys.stderr)
        if "pointed_line_reader_outdated" in doc.flags and not pointed_hint_shown:
            pointed_hint_shown = True  # once, however many files
            print("heocr: the installed pointed print reader is from an earlier release and is no longer used. "
                  "Run heocr --download-model pointed once (18.3 MB).", file=sys.stderr)
        if "table_line_reader_unavailable" in doc.flags and not table_hint_shown:
            table_hint_shown = True  # once, however many files
            (reader,) = missing_readers(["table_line_reader_unavailable"])
            print(f"heocr: the table reader {reader['name']} is unavailable. The page reader read the cells instead. "
                  f"Run {reader['install']} if the model is missing or damaged. "
                  "If it is already installed, check ONNX Runtime and NumPy.", file=sys.stderr)
        if "ocr_old_print_model_unavailable" in doc.flags:
            print("heocr: warning: the local P-hist v2 model is missing or failed its pin. Using router v2.", file=sys.stderr)
        if "ocr_hybrid_local_fallback" in doc.flags:
            reasons = sorted({p.signals["ocr_hybrid"] for p in doc.pages
                              if p.signals.get("ocr_hybrid") not in (None, "hosted")})
            print(f"heocr: used local OCR fallback on hybrid pages ({', '.join(reasons)})", file=sys.stderr)
        if not args.quiet:
            route = (doc.options.get("ocr") or {}).get("model_route", {})
            if suggestion := route.get("suggestion"):
                print(f"heocr: {suggestion['message']}", file=sys.stderr)
            for page in doc.pages:
                count = page.signals.get("ocr_table_figures_unconfirmed")
                if count:
                    print(f"heocr: page {page.index + 1}: check the figures of the table against the page: {count} of its cells or rows "
                          "could not be confirmed (table_figures_unconfirmed)", file=sys.stderr)
            for item in doc.unread:
                where = f"page {item.page + 1}: " if item.page is not None else ""
                message = item.detail
                if item.reason == "converter_unavailable" and message == f"format {doc.format}; {SOFFICE_NOT_FOUND}":
                    target = CONVERSIONS[doc.format][1]
                    message = (f"format {doc.format}; LibreOffice not found. Install LibreOffice or use --soffice PATH "
                               f"to point to its executable. You can also save a copy as .{target} and read that copy.")
                detail = f" ({message})" if message and not (doc._xlsx_visible_only and item._xlsx_hidden_sheet) else ""
                hint = {
                    "pdf_encrypted": " Open the PDF with its password and export an unlocked copy, then run heocr on that copy.",
                    "pdf_unreadable": " Check that the PDF opens in a viewer. Download it again or export a fresh PDF.",
                    "ocr_found_no_text": " If you see text, try a sharper image or check --ocr-lang.",
                }.get(item.reason, "")
                print(f"heocr: unread: {where}{item.reason}{detail}{hint}", file=sys.stderr)
    return status


def _same_file(a: Path, b: Path) -> bool:
    """Whether two paths name one existing file."""
    try:
        return a.exists() and b.exists() and a.samefile(b)
    except OSError:
        return False


def _csv(doc, output: "Path | None", name: str, written: dict[str, str]) -> "str | None":
    """The tables as CSV: one file each when there are several and an output name is given (NAME-1.csv, ...;
    then None), else all of them in one text, separated by an empty line. ``written``: the files of the inputs before
    this one; none of them is written over (the second table of "a" and the only one of "a-2" have one name)."""
    from heocr.table_export import tables, to_csv

    found = tables(doc)
    if not found:
        print("heocr: no tables were found", file=sys.stderr)
    several = output is not None and len(found) > 1
    if output is not None:
        paths = [output.with_name(f"{output.stem}-{i}{output.suffix or '.csv'}") for i in range(1, len(found) + 1)] if several else [output]
        for path in paths:
            if earlier := written.get(str(path).casefold()):
                raise FileExistsError(f"{path.name} already holds a table of {earlier}, so the tables of {name} were not written; "
                                      "rename one of the two input files")
        written.update((str(path).casefold(), name) for path in paths)
    if several:
        for path, block in zip(paths, found):
            path.write_text(to_csv(block), encoding="utf-8", newline="")
        return None
    return "\r\n".join(to_csv(block) for block in found)


def _tesseract_warning(doc) -> str:
    """What is missing when Tesseract is not here or does not start, and how to install it on this system."""
    install = {
        "darwin": "Install it with Homebrew: brew install tesseract tesseract-lang.",
        "win32": "Install it from https://github.com/UB-Mannheim/tesseract/wiki, with Hebrew ticked under the additional languages.",
    }.get(sys.platform, "On Debian and Ubuntu: sudo apt install tesseract-ocr tesseract-ocr-heb tesseract-ocr-eng.")
    return (f"heocr: warning: Tesseract, which heocr needs for scans and photos, could not be used ({unavailable_reason(doc)}). "
            f"{install} If it is installed already, give its path with --tesseract or HEOCR_TESSERACT.")


def _ocr_never_started(doc) -> bool:
    """Whether the document has no text at all and OCR, which it needed, could not start."""
    needed = "tesseract_unavailable" in doc.flags or any(item.reason == "ocr_route_unavailable" for item in doc.unread)
    return needed and not doc.text.strip()


def _model_warnings(doc) -> list[str]:
    """Warnings when a local OCR model was unavailable and another model read instead."""
    if "tesseract_unavailable" in doc.flags:
        return []  # no model reads without Tesseract; its own warning says so
    if "phone_model_fallback" in doc.flags:
        return ["heocr: warning: Modern v1 is unavailable. The phone profile used Modern Documents."]
    if "bundled_model_unavailable" not in doc.flags and "routed_model_unavailable" not in doc.flags:
        return []
    model = (doc.options.get("ocr") or {}).get("model", "the default model")
    return [
        f"heocr: warning: the OCR model {model} is not installed. "
        "OCR falls back to stock Tesseract language data when available."
    ]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
