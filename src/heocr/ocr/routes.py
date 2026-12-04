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
PROBE_PAGES = 3
PROBE_MIN_WORDS = 3
# Probe scores use the same fixed-point scale as the fit. Each center is
# the DEV median of (documents - literature, old print - literature, max score).
_PROBE_SCORE_SCALE = 100_000
_PROBE_MARGIN = 4_000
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
    record = doc.options.get("ocr", {}).get("model_route", {})
    if record.get("mode") == "marks" and (record.get("automatic") or record.get("suggestion")):
        return dict(record)
    return manual_record(model)


def _pointed_witness(doc, read_page, windows, models):
    from heocr.contract import Document
    from heocr.models import ModelError
    from heocr.ocr import Tesseract, pointed_probe as probe
    from heocr.ocr.crnn import line_reader_for

    work = Document(doc.sha256, 0, doc.format, doc.format_evidence,
                    options={"crnn": {"word_confidence": True}}, _deadline=doc._deadline)
    print_reader = line_reader_for(work, models[1])
    if print_reader is None:
        raise ModelError("pointed print line reader is unavailable")
    modern_reader = line_reader_for(work, models[0])
    if modern_reader is None:
        return None
    settings = doc._ocr_settings
    engines = [Tesseract.find(settings["cmd"], lang=settings["lang"], model=model) for model in models]
    for engine in engines:
        engine.read_marks = doc.options.get("repairs", True)
    vocabulary = probe.dictionary()
    combined = [[], []]
    details = []
    for index, sample in sorted(windows):
        if time_up(doc):
            return None
        with read_page(index, detail=True) as image, probe.crop(image, sample.strip) as strip:
            readings = [probe.read_strip(work, engine, reader, strip)
                        for engine, reader in zip(engines, (modern_reader, print_reader), strict=True)]
        details.append([probe.features(lines, vocabulary) for lines in readings])
        for results, reading in zip(combined, readings, strict=True):
            results.extend(reading)
    return {"pair": [probe.features(lines, vocabulary) for lines in combined], "strips": details}


def _pointed_samples(read_page, indexes):
    from PIL import Image

    from heocr.ocr import pointed_probe as probe

    samples = []
    for index in indexes:
        try:
            image = read_page(index)
            if image is not None:
                with image:
                    samples.append((index, probe.sample(image)))
        except (OSError, ValueError, EOFError, Image.DecompressionBombError):
            continue  # the regular reader accounts for unreadable pages
    return samples


def detect_pointed(doc, page_count, read_page) -> None:
    """Find sustained raster marks, then compare two small readings before switching."""
    from PIL import Image

    from heocr.models import PRINT_LINE_READER, ModelError, resolve
    from heocr.ocr import OcrUnavailable, pointed_probe as probe
    from heocr.pdf.reader import _ordinary_reading

    settings = doc._ocr_settings
    if not settings or not settings.pop("detect_pointed", False) or page_count < 2:
        return
    indexes = set(probe.page_indexes(page_count))
    samples = _pointed_samples(read_page, sorted(indexes))
    checked = sum(sample.checked for _, sample in samples)
    if not checked:
        return
    marked = sum(sample.marked for _, sample in samples)
    record = {"mode": "marks", "domain": DEFAULT_DOMAIN, "model": settings["model"],
              "reason": "sparse_vowel_marks", "sampled_pages": [index for index, _ in samples],
              "marked_lines": marked, "checked_lines": checked}
    doc.options["ocr"]["model_route"] = record
    if checked < probe.MIN_LINES:
        record["reason"] = "too_few_strips"
        return
    if marked / checked < probe.POLICY["marks"]:
        return
    if marked >= 5:
        record["suggestion"] = {
            "model": "pointed", "reason": "sustained_vowel_marks",
            "message": "This looks like pointed print. Use --ocr-model pointed to read it.",
        }
    if not settings.get("line_reader") or settings["psm"] != 3 or not doc._rtl or not _ordinary_reading(doc):
        record["reason"] = "pointed_line_reader_disabled"
        return
    # Check the intermediate pages too when the first pass finds marks. Three
    # samples alone could let two pointed end pages outvote an unpointed body.
    extra = {page_count // 4, 3 * page_count // 4} - indexes
    if page_count > 3:
        samples.extend(_pointed_samples(read_page, sorted(extra)))
        indexes.update(extra)
        checked = sum(sample.checked for _, sample in samples)
        marked = sum(sample.marked for _, sample in samples)
        record.update(marked_lines=marked, checked_lines=checked)
    pointed_pages = [(i, p) for i, p in samples if p.checked >= probe.MIN_LINES
                     and p.marked / p.checked >= probe.POLICY["marks"]]
    record["sampled_pages"] = sorted(indexes)
    record["pointed_pages"] = sorted(i for i, _ in pointed_pages)
    if len(pointed_pages) * 2 <= len(indexes):
        record["reason"] = "too_few_pointed_pages"
        return
    windows = sorted(((i, p) for i, p in pointed_pages if p.strip),
                     key=lambda v: (-v[1].strip_marks, -v[1].marked, v[0]))[:2]
    if len(windows) < 2:
        record["reason"] = "too_few_pointed_pages"
        return
    if time_up(doc):
        return
    specialist = model_for("pointed")
    try:
        resolve(specialist)
    except ModelError:
        record.update(reason="pointed_model_unavailable", unavailable=specialist)
        if "suggestion" in record:
            record["suggestion"]["message"] += " Install it with heocr --download-model pointed."
        return
    try:
        comparison = _pointed_witness(doc, read_page, windows, (settings["model"], specialist))
    except ModelError:
        record.update(reason="pointed_line_reader_unavailable", unavailable=PRINT_LINE_READER.name)
        if "suggestion" in record:
            record["suggestion"]["message"] += " Install its line reader with heocr --download-model heocr_lines_print."
        return
    except (OcrUnavailable, OSError, ValueError, EOFError, Image.DecompressionBombError):
        comparison = None
    if comparison is None or time_up(doc):
        record["reason"] = "pointed_probe_unavailable"
        return
    edge = probe.EDGE
    evidence = {"marks": {edge: {"checked": checked, "marked": marked}}, "witness": {edge: comparison}}
    record["probe_pages"] = sorted(index for index, _ in windows)
    record["probe"] = [{key: round(value, 4) for key, value in reading.items()} for reading in comparison["pair"]]
    if probe.choose(evidence, probe.POLICY):
        record.pop("suggestion", None)
        record.update(
            domain="pointed", model=specialist, reason="pointed_probe_won", automatic=True,
            message="Automatically chose the pointed reader because the vowel marks and sample OCR agreed. "
                    "Turn this off with --no-ocr-pointed or ocr_pointed=False.",
        )
        settings["model"] = specialist
        doc.options["ocr"]["model"] = specialist
    else:
        record["reason"] = "pointed_probe_did_not_win"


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
            route.update({key: previous[key] for key in ("model", "unavailable") if key in previous})
        doc.options["ocr"]["model_route"] = route
    elif model in ROUTES.values() and model is not None:
        route = fixed_record(doc, model)
        if "routed_model_unavailable" in doc.flags:
            engine = doc._ocr_engine
            route.update(model=engine.lang if engine is not None else None, unavailable=model)
        elif doc._ocr_error and doc._ocr_engine is None:
            route.update(model=None, unavailable=model)
        doc.options["ocr"]["model_route"] = route


def observe(doc, image, result, dpi: int, last_page: bool = False) -> bool:
    """Keep a bounded sample. Return true when the chosen model differs from the default."""
    state = doc._route
    state["pages"] += 1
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

    scores = {DEFAULT_DOMAIN: _score([text for _, _, text, _ in crops], [c for _, _, _, cs in crops for c in cs])}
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
    doc._route = _decision(domain, reason, scores=scores, **evidence)
