"""Bounded per-document OCR model selection and capture classification."""

from __future__ import annotations

import re
import unicodedata
from io import BytesIO

from heocr.contract import time_up

DEFAULT_DOMAIN = "modern-documents"
SCAN_DOMAINS = (DEFAULT_DOMAIN, "modern-literature", "old-print")
ROUTES: dict[str, str | None] = {
    DEFAULT_DOMAIN: "heocr_modern_measured",
    "old-print": "heocr_phist_measured",
    "modern-literature": "heocr_literature",
    "pointed": "heocr_pointed",
}
DOMAINS = tuple(ROUTES)

# D2e3 uses a single model per input based on capture metadata supplied by the caller.
RIVOK_FULL = "heb_rivok"
FAST_MIX_V1 = "fast-mix-v1"
FAST_MIX_V2 = "fast-mix-v2"
FAST_MIX_V3 = "fast-mix-v3"
FAST_MIX_DOC_V1 = "fast-mix-doc-v1"
FAST_MIX_TABLE_PROFILES = (FAST_MIX_V3, FAST_MIX_DOC_V1)
FAST_MIX_PROFILES = (FAST_MIX_V1, FAST_MIX_V2, *FAST_MIX_TABLE_PROFILES)
PHOTO_CAPTURES = ("phone", "iphone", "pixel", "camera-photo")
CAPTURE_MODELS = {
    "phone": "heocr_modern_v1",
    "iphone": "heocr_modern_v1",
    "pixel": "heocr_modern_v1",
    "scanner": RIVOK_FULL,
    "issuer-render": RIVOK_FULL,
}


def capture_model_for(capture_type: str) -> str:
    """Select a model for an explicitly declared capture."""
    if not isinstance(capture_type, str) or capture_type not in CAPTURE_MODELS:
        raise ValueError(f"ocr_capture_type must be one of: {', '.join(CAPTURE_MODELS)}")
    return CAPTURE_MODELS[capture_type]


def classify_capture(body: bytes, file_format: str) -> tuple[str | None, str, str | None]:
    """Return the capture label, evidence and model override for the opt-in reader."""
    if file_format == "pdf":
        # The PDF reader already decides if a page or region needs OCR.
        return "pdf-render", "pdf_container", RIVOK_FULL
    if file_format in ("jpeg", "png"):
        from PIL import ExifTags, Image, ImageOps

        from heocr.ocr.phone_geometry import _sheet
        from heocr.ocr.regions import MAX_RENDER_PIXELS

        try:
            with Image.open(BytesIO(body)) as image:
                if file_format == "jpeg":
                    photo = image.getexif().get_ifd(ExifTags.IFD.Exif)
                    if photo.get(ExifTags.Base.ExposureTime) or photo.get(ExifTags.Base.FocalLength):
                        return "camera-photo", "camera_exif", CAPTURE_MODELS["phone"]
                if image.mode == "RGB" and image.width * image.height <= MAX_RENDER_PIXELS:
                    gray = ImageOps.exif_transpose(image.convert("L"))
                    if _sheet(gray) is not None:
                        return "camera-photo", "camera_perspective", CAPTURE_MODELS["phone"]
        except (OSError, ValueError, Image.DecompressionBombError):
            pass  # The image reader handles decode errors and unread reporting.
    return None, "no_capture_evidence", None


def model_for(domain: str) -> str | None:
    """The model a domain routes to (a released model's name), or None for stock ``heb``."""
    if domain not in ROUTES:
        raise ValueError(f"unknown print domain {domain!r}; known: {', '.join(DOMAINS)}")
    return ROUTES[domain]


def candidates() -> dict[str, str | None]:
    """The distinct models ``auto`` may choose between, by domain."""
    return dict(ROUTES)


# Reuse the first page OCR for geometry and the default-model scores.
PROBE_LINES = 4
OFFICE_PROBE_LINES = 24  # already recognized by the page reader
PROBE_PAGES = 3
PROBE_MIN_WORDS = 3
# Probe scores use the same fixed-point scale as the fit. Each center is
# the DEV median of (documents - literature, old print - literature, max score).
_PROBE_SCORE_SCALE = 100_000
_PROBE_MARGIN = 4_000
_LINE_PROBE_MARGIN = 1_000  # require a clear lead on the same crop, without page-score centers
_PROBE_CENTERS = {
    DEFAULT_DOMAIN: (540, -430, 93_510),
    "modern-literature": (-110, -600, 92_570),
    "old-print": (-640, -690, 93_375),
}
POINTED_MIN_LETTERS = 30
POINTED_MIN_DENSITY = 0.20  # selected on pointed and unpointed DEV probes

_HEBREW_WORD = re.compile(r"[א-ת]{2,}")
_MARKS = r"֑-ׇֽֿׁׂׅׄ"
_HEBREW_MARK = re.compile(rf"[{_MARKS}]")
_LETTER_AND_MARKS = re.compile(rf"[א-ת][{_MARKS}]*")
# The vowels and meteg distinguish sustained pointing. Isolated dagesh,
# shin/sin dots, cantillation and Hebrew punctuation do not.
_POINT = re.compile(r"[ְ-ׇֻֽ]")
_OFFICE_LABEL = re.compile(
    r"(?<![א-ת])[והבלכמ]{0,2}(מספר|מכרז|סעיף|תקנה|טופס|תאריך|חשבונית|מציע|הצעה|התקשרות|ערבות|"
    r"אספקה|ספק|מזמין|חתימה|מסמך|רכש|הצהרה|התחייבות)(?![א-ת])"
)
_OFFICE_VALUE = re.compile(r"(?<!\d)(?:\d{1,2}[./]\d{1,2}[./]20\d{2}|\d{2,}[/-]\d{2,}|\d[\d,.]*\s*₪|₪\s*\d)")
_NUMBERED_ROW = re.compile(r"^\s*\d+(?:\.\d+)*[.)-]?\s+(?=[א-ת])")


def _plain(text: str) -> str:
    return _HEBREW_MARK.sub("", unicodedata.normalize("NFKD", text))


def point_density(text: str) -> tuple[int, float]:
    """Return the Hebrew base-letter count and fraction with vowel marks."""
    text = unicodedata.normalize("NFKD", text)
    # Count only marks on a Hebrew base, and at most once per letter.
    groups = _LETTER_AND_MARKS.findall(text)
    return len(groups), sum(bool(_POINT.search(group)) for group in groups) / len(groups) if groups else 0.0


def _decision(domain: str, reason: str, **evidence) -> dict:
    return {"decided": True, "domain": domain, "model": model_for(domain), "reason": reason, **evidence}


def _start() -> dict:
    if len(set(ROUTES.values())) == 1:
        return _decision(DEFAULT_DOMAIN, "single_candidate")
    return {"decided": False, "crops": [], "pages": 0}


def current(doc) -> tuple[str | None, dict]:
    """(model, route record) for the decision or the default while sampling."""
    if doc._route is None:
        doc._route = _start()
    state = doc._route
    if state["decided"]:
        record = {"mode": "auto", **{key: value for key, value in state.items() if key != "decided"}}
        return state["model"], record
    model = model_for(DEFAULT_DOMAIN)
    return model, {"mode": "auto", "domain": DEFAULT_DOMAIN, "model": model, "reason": "before_decision"}


def pending(doc) -> bool:
    """Whether the document's automatic OCR route still needs probe evidence."""
    if (doc._ocr_settings or {}).get("model") != "auto":
        return False
    if doc._route is None:
        doc._route = _start()
    return not doc._route["decided"]


def born_digital(doc) -> None:
    """Use the document model for native formats or a visible native PDF layer."""
    if ((doc._ocr_settings or {}).get("model") == "auto"
            and (doc._route is None or not (doc._route["decided"] or doc._route["pages"]))):
        doc._route = _decision(DEFAULT_DOMAIN, "born_digital")


def manual_record(model: str) -> dict:
    for domain, routed in ROUTES.items():
        if model == routed:
            return {"mode": "fixed", "domain": domain, "model": model, "reason": "manual_override"}
    return {"mode": "fixed", "model": model}


def fixed_record(doc, model: str) -> dict:
    record = manual_record(model)
    if doc._print_evidence and model == doc._print_evidence["model"]:
        record.update(reason="book_print", requested=model_for(DEFAULT_DOMAIN),
                      **{key: value for key, value in doc._print_evidence.items() if key != "model"})
        return record
    evidence = doc._pointed_evidence
    if evidence and model == model_for("pointed"):
        record.update(reason="sustained_vowel_marks", requested=model_for(DEFAULT_DOMAIN), **evidence)
        return record
    suggestion = doc.options.get("ocr", {}).get("model_route", {}).get("suggestion")
    if suggestion:
        record.update(reason="default_model", suggestion=suggestion)
    elif doc._default_model and model == model_for(DEFAULT_DOMAIN):
        record["reason"] = "default_model"  # nobody chose the model: not a manual override
    return record


def pointed_evidence(doc, page_count, read_page) -> dict | None:
    """Sample a bounded set of raster pages; the evidence when the print has sustained niqqud, else None.

    At most three previews of at most ``EDGE`` pixels, before any page is read; it reads no clock, so a time limit
    is spent by the reading, which checks it page by page."""
    from PIL import Image

    from heocr.ocr import pointed_hint as hint

    if page_count < 1:
        return None
    totals = []
    for index in hint.page_indexes(page_count):
        try:
            image = read_page(index)
            if image is not None:
                with image:
                    totals.append((index, *hint.sample(image)))
        except (OSError, ValueError, EOFError, Image.DecompressionBombError):
            continue  # the regular reader accounts for unreadable pages
    checked = sum(count for _, count, _ in totals)
    marked = sum(count for _, _, count in totals)
    if checked < hint.MIN_LINES or marked < 5 or marked / checked < hint.MIN_MARKED_SHARE:
        return None
    return {"sampled_pages": [index for index, _, _ in totals], "marked_lines": marked, "checked_lines": checked}


def pointed_line_reader_here() -> bool:
    """Whether the pointed line reader is already here (no download): the per-page pass then runs on documents that are
    not switched to the pointed model."""
    from heocr.models import POINTED_LINE_READER, ModelError, locate

    try:
        locate(POINTED_LINE_READER)
    except (ModelError, OSError):
        return False
    return True


def detect_pointed(doc, page_count, read_page) -> None:
    """Before the pages are read: read sustained pointed print with the pointed model.

    Runs only when the caller left the default model. Sustained marks in the sample switch the whole document, letters
    too, to the pointed model when it is installed. A document that is not switched keeps the default model, and with
    the pointed line reader here each of its pages is probed as it is read (``crnn.pointed_page``); an earlier release's
    reader is updated for that when the first page needs it (``crnn._pointed_reader_path``). Without that reader
    and without the pointed model, the route record suggests the pointed one instead."""
    settings = doc._ocr_settings
    if not settings:
        return
    evidence = pointed_evidence(doc, page_count, read_page)
    from heocr.models import older_pointed_reader_here

    if not pointed_line_reader_here() and not older_pointed_reader_here():  # with an earlier one the first page that needs it fetches its successor
        doc._pointed_pass = False
    if evidence is None:
        return
    from heocr.ocr import _released_model_missing

    pointed = model_for("pointed")
    if not _released_model_missing(pointed, include_downloads=True):
        settings["model"] = pointed
        doc._pointed_evidence = evidence
        doc._pointed_pass = False  # the pointed model reads the document: no page is probed
        return
    if getattr(doc, "_pointed_pass", False):
        return  # its pages are probed: nothing to install
    record = manual_record(settings["model"])
    record.update(reason="default_model", suggestion={
        "model": "pointed", "reason": "sustained_vowel_marks",
        "message": "This looks like pointed print. Use --ocr-model pointed to read it. "
                   "To install its model, run heocr --download-model pointed.",
        **evidence,
    })
    doc.options["ocr"]["model_route"] = record


def detect_print_kind(doc, page_count, read_page) -> None:
    """Before the pages are read: read a scanned book with the model of its print, old or literary.

    Runs only when the caller left the default model and the pages show no sustained vowel marks. The letters of at most
    three pages decide (``print_kind``), for the whole document; where they do not clearly show a book, it stays a modern
    document. ``read_page(index, edge)`` gives a page as a picture, or None for a page that is not read by OCR."""
    from PIL import Image

    from heocr.ocr import _released_model_missing, pointed_hint, print_kind

    settings = doc._ocr_settings
    if not settings or settings["model"] != model_for(DEFAULT_DOMAIN) or doc.options["ocr"].get("model_route", {}).get("suggestion"):
        return
    try:
        print_kind.load()
    except (ImportError, OSError):
        return  # without numpy or the classifier's file the default stands
    sampled, pages = [], []
    for index in pointed_hint.page_indexes(page_count):
        try:
            image = read_page(index, print_kind.EDGE)
            if image is not None:
                with image:
                    found = print_kind.scores(image)
                sampled.append(index)
                pages.append(found)
        except (OSError, ValueError, EOFError, Image.DecompressionBombError):
            continue  # the regular reader accounts for unreadable pages
    domain = print_kind.choose(pages)
    if domain is None or _released_model_missing(model_for(domain), include_downloads=True):
        return
    settings["model"] = model_for(domain)
    doc.components["print_kind:heocr_print_kind.npz"] = f"sha256:{print_kind.SHA256}"
    doc._print_evidence = {"model": model_for(domain), "sampled_pages": sampled,
                           "book_pages": sum(print_kind.page_kind(found) == "book" for found in pages)}


def model_switch(requested: str, engine) -> dict:
    return {"requested": requested, "effective": engine.lang if engine is not None else None,
            "switch_reason": "model_unavailable"}


def finish(doc) -> None:
    """Write the document-level decision, including documents read without OCR."""
    model = (doc._ocr_settings or {}).get("model")
    if model == "auto":
        if pending(doc):
            reason = "probe_incomplete" if doc._route["crops"] else "probe_no_lines"
            doc._route = _decision(DEFAULT_DOMAIN, reason)
        _, route = current(doc)
        previous = doc.options["ocr"].get("model_route", {})
        if previous.get("domain") == route["domain"]:
            for key in ("model", "unavailable", "requested", "effective", "switch_reason"):
                if key in previous:
                    route[key] = previous[key]
        doc.options["ocr"]["model_route"] = route
    elif model in ROUTES.values() and model is not None:
        route = fixed_record(doc, model)
        if "routed_model_unavailable" in doc.flags:
            engine = doc._ocr_engine
            route.update(model=engine.lang if engine is not None else None, unavailable=model, **model_switch(model, engine))
        elif doc._ocr_error and doc._ocr_engine is None:
            route.update(model=None, unavailable=model)
        doc.options["ocr"]["model_route"] = route


def observe(doc, image, result, dpi: int, last_page: bool = False) -> bool:
    """Keep a bounded sample. Return true when the chosen model differs from the default."""
    state = doc._route
    state["pages"] += 1
    office_lines = state.setdefault("office_lines", [])
    office_lines.extend(line.text for line in result.lines[:OFFICE_PROBE_LINES - len(office_lines)])
    for line in result.lines:
        if len(state["crops"]) >= PROBE_LINES:
            break
        if len(_HEBREW_WORD.findall(_plain(line.text))) >= PROBE_MIN_WORDS:
            x0, y0, x1, y1 = (int(v) for v in line.bbox)
            crop = image.crop((max(0, x0 - 2), max(0, y0 - 2), x1 + 2, y1 + 2))
            state["crops"].append((crop, dpi, line.text, line.confidences))
    if len(state["crops"]) >= PROBE_LINES or state["pages"] >= PROBE_PAGES or last_page:
        _decide(doc)
        return doc._route["model"] != model_for(DEFAULT_DOMAIN)
    return False


def _score(texts: list[str], confidences: list[float]) -> float:
    """Mean word confidence minus the share of misspelt Hebrew words."""
    from heocr.pdf.reader import misspelt_share

    usable = [c for c in confidences if c >= 0]
    confidence = sum(usable) / len(usable) / 100 if usable else 0.0
    return round(confidence - (misspelt_share(_plain(" ".join(texts))) or 0.0), 4)



def choose_line_crop(doc, readings, unavailable, skipped=()) -> str:
    """Choose among same-crop line reads without the page probe's word floor. ``skipped``: kinds not read, by design."""
    evidence = {"scope": "line_crop"}
    if unavailable:
        evidence["probe_unavailable"] = unavailable
    if skipped:
        evidence["probe_skipped"] = list(skipped)
    if "pointed" in readings:
        letters, density = point_density(readings["pointed"].lines[0].text)
        evidence.update(niqqud_letters=letters, niqqud_density=round(density, 4))
        if letters >= 8 and density >= POINTED_MIN_DENSITY:
            doc._route = _decision("pointed", "line_crop_niqqud", **evidence)
            return "pointed"
    scores = {}
    for domain in SCAN_DOMAINS:
        if domain in readings:
            line = readings[domain].lines[0]
            if domain == DEFAULT_DOMAIN or _HEBREW_WORD.search(_plain(line.text)):
                scores[domain] = _score([line.text], line.confidences)
    ranked = sorted(scores, key=scores.get, reverse=True)
    domain = ranked[0] if ranked else DEFAULT_DOMAIN
    reason = "line_crop_print_probe" if scores else "line_crop_no_comparable_text"
    if (DEFAULT_DOMAIN in scores and domain != DEFAULT_DOMAIN
            and round((scores[domain] - scores[ranked[1]]) * _PROBE_SCORE_SCALE) < _LINE_PROBE_MARGIN):
        domain, reason = DEFAULT_DOMAIN, "line_crop_probe_close"
    doc._route = _decision(domain, reason, scores=scores, **evidence)
    return domain


def _reread(doc, model, crops):
    from heocr.ocr import OcrUnavailable, engine_for_model

    if time_up(doc) or (engine := engine_for_model(doc, model)) is None:
        return None
    texts, confidences = [], []
    for crop, dpi, _, _ in crops:
        if time_up(doc):
            return None
        try:
            result = engine.recognize(crop, dpi=dpi, psm=7)
        except OcrUnavailable:
            return None
        texts.extend(line.text for line in result.lines)
        confidences.extend(c for line in result.lines for c in line.confidences)
    return texts, confidences


def _choose_scan_domain(scores: dict[str, float]) -> tuple[str, str]:
    points = {domain: round(scores[domain] * _PROBE_SCORE_SCALE) for domain in SCAN_DOMAINS if domain in scores}
    ranked = sorted(points, key=points.get, reverse=True)
    if len(ranked) < len(SCAN_DOMAINS) or points[ranked[0]] - points[ranked[1]] >= _PROBE_MARGIN:
        return ranked[0], "probe"

    documents, literature, old_print = (points[domain] for domain in SCAN_DOMAINS)
    vector = (documents - literature, old_print - literature, points[ranked[0]])

    def distance(domain: str) -> tuple[int, int]:
        return (sum(abs(value - center) for value, center in zip(vector, _PROBE_CENTERS[domain])),
                -points[domain])

    return min(SCAN_DOMAINS, key=distance), "probe_nearest"


def _decide(doc) -> None:
    crops = doc._route["crops"]
    if not crops:
        doc._route = _decision(DEFAULT_DOMAIN, "probe_no_lines")
        return
    evidence = {}
    unavailable = []
    pointed = _reread(doc, model_for("pointed"), crops)
    if pointed is None:
        unavailable.append("pointed")
    else:
        letters, density = point_density(" ".join(pointed[0]))
        evidence = {"niqqud_letters": letters, "niqqud_density": round(density, 4)}
        if letters >= POINTED_MIN_LETTERS and density >= POINTED_MIN_DENSITY:
            doc._route = _decision("pointed", "probe_niqqud", **evidence)
            return

    modern_texts = [text for _, _, text, _ in crops]
    scores = {DEFAULT_DOMAIN: _score(modern_texts, [c for _, _, _, cs in crops for c in cs])}
    for domain in SCAN_DOMAINS[1:]:
        model = model_for(domain)
        if model == model_for(DEFAULT_DOMAIN):
            continue
        sample = _reread(doc, model, crops)
        if sample is None:
            unavailable.append(domain)
        elif len(_HEBREW_WORD.findall(_plain(" ".join(sample[0])))) >= PROBE_MIN_WORDS:
            scores[domain] = _score(*sample)
    if unavailable:
        evidence["probe_unavailable"] = unavailable
    domain, reason = _choose_scan_domain(scores)
    # Short confidence probes conflate modern administrative print with books. Require repeated, distinct
    # label-and-value evidence and keep clear specialist wins and the earlier niqqud decision.
    lines = set(map(_plain, doc._route.get("office_lines", modern_texts)))
    fields = sum(bool(_OFFICE_LABEL.search(text) and _OFFICE_VALUE.search(text)) for text in lines)
    labels = {label for text in lines for label in _OFFICE_LABEL.findall(text)}
    numbered = sum(bool(_NUMBERED_ROW.match(text)) for text in lines)
    numeric_rows = sum(any(c.isdecimal() for c in text) for text in lines)
    structured = fields >= 1 and (
        len(labels) >= 3 and numbered >= 2 or len(labels) >= 4 and numeric_rows >= 4
    )
    if fields >= 2 or structured:
        evidence.update(office_probe_rows=fields, office_probe_numbered_rows=numbered, office_probe_numeric_rows=numeric_rows)
        gap = round((max(scores.values()) - scores[DEFAULT_DOMAIN]) * _PROBE_SCORE_SCALE)
        if domain != DEFAULT_DOMAIN and gap < (_PROBE_MARGIN * 2 if structured else _PROBE_MARGIN):
            domain = DEFAULT_DOMAIN
            reason = "probe_office_structure" if structured else "probe_office_fields"
    doc._route = _decision(domain, reason, scores=scores, **evidence)
