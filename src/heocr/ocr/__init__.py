"""The OCR route: pages and regions whose text exists only as an image.

D2e runs stock Tesseract (``heocr.ocr.tesseract``). HeOCR's own recognizers, through kraken in
the ``[ocr]`` extra, follow in a later slice. OCR text is always marked unverified, with its
engine, settings and confidence.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

from heocr.ocr.tesseract import OcrUnavailable, Tesseract, TesseractUnavailable

if TYPE_CHECKING:  # pragma: no cover
    from heocr.contract import Document


def engine_for(doc: "Document") -> Tesseract | None:
    """The document's OCR engine, found once; None when OCR is off or unavailable (reason kept).

    With ``ocr_model="auto"`` it is the engine of the model the route table and the probe chose for the
    document (``heocr.ocr.routes``), or the fallback domain's while the probe is still sampling."""
    settings = doc._ocr_settings
    if settings is None:
        return None
    if settings.get("model") == "auto":
        model, route = routes.current(doc)
        engine = engine_for_model(doc, model)
        if engine is None and model is not None:
            engine = engine_for_model(doc, None)
            if engine is None and "tesseract_unavailable" in doc.flags:
                route.update(unavailable=model)  # no model reads without Tesseract, so none is called missing
            else:
                # The routed model is not here (neither bundled nor downloaded): stock heb reads instead, and the
                # document says so. Never silent.
                if engine is not None and "tesseract_unavailable" in doc.flags:
                    doc.flags.remove("tesseract_unavailable")  # it started the second time
                if "routed_model_unavailable" not in doc.flags:
                    doc.flags.append("routed_model_unavailable")
                route.update(unavailable=model, **routes.model_switch("auto", engine))
        route["model"] = engine.lang if engine is not None else None
        doc.options["ocr"]["model_route"] = route
        if engine is not None:
            engine.route = route
        return engine
    if doc._ocr_engine is None and doc._ocr_error is None:
        requested_model = model = settings.get("model")
        capture = settings.get("capture_type")
        fallback = settings.get("fallback_to_stock", False)
        specialist = settings.get("specialist")
        selection, route = specialist if specialist is not None else (None, None)
        profile = (doc.options.get("ocr") or {}).get("profile")
        from heocr.ocr.phone_profile import MODERN_MODEL, PHONE_PROFILES

        phone = profile is not None and profile.get("name") in PHONE_PROFILES
        if phone and model == MODERN_MODEL and _released_model_missing(model, include_downloads=True):
            model = routes.model_for(routes.DEFAULT_DOMAIN)
            if _released_model_missing(model, include_downloads=True):
                raise ValueError("Phone OCR has no usable page model. Run: heocr --download-model phone-specialist")
            from heocr.models import MODELS

            if "phone_model" not in settings:
                profile["line_model_sha256"] = MODELS[model].sha256
            route = {
                "mode": "capture", "capture_type": capture, "unavailable": requested_model,
                "reason": "phone_model_fallback",
            }
            doc.flags.append("phone_model_fallback")
            warnings.warn(
                f"the phone profile's model {requested_model} is not installed; reading with {model}. "
                f"Run: heocr --download-model {requested_model}", RuntimeWarning, stacklevel=2)
        engine = None
        if selection is not None and selection.name != model:
            try:
                engine = Tesseract.find(settings["cmd"], lang=settings["lang"], psm=settings["psm"],
                                        **selection.engine_options())
                if parent := selection.check_codec(engine):
                    route = {**route, "codec_parent_sha256": parent}
            except OcrUnavailable:
                engine = None
                route = {**route, "reason": "specialist_unavailable", "unavailable": selection.name}
                doc.flags.append("ocr_specialist_unavailable")
        try:
            if engine is None:
                if ((capture is None or specialist is not None) and model is not None
                        and _released_model_missing(model, include_downloads=fallback)):
                    flag = "routed_model_unavailable" if fallback else "bundled_model_unavailable"
                    if flag not in doc.flags:
                        doc.flags.append(flag)
                    model = None
                engine = Tesseract.find(settings["cmd"], lang=settings["lang"], psm=settings["psm"], model=model)
            if route is not None:
                engine.route = {**route, "model": engine.lang}
                if model is None:
                    engine.route["fallback_unavailable"] = requested_model
            elif capture is not None:
                engine.route = {"mode": "capture", "capture_type": capture, "model": settings["model"],
                                "reason": settings["capture_reason"]}
            elif requested_model is not None:
                domain_model = requested_model if model is None and fallback else engine.lang
                engine.route = (routes.fixed_record(doc, domain_model) if doc._pointed_evidence or doc._default_model
                                else routes.manual_record(domain_model))
                if model is None:
                    engine.route.update(model=engine.lang, unavailable=requested_model,
                                        **routes.model_switch(requested_model, engine))
            elif language_route := doc.options["ocr"].get("model_route"):
                engine.route = language_route
            engine.photo_gray_otsu = settings.get("photo_gray_otsu", False)
            engine.read_marks = doc.options.get("repairs", True)
            doc._ocr_engine = engine
            doc.components.update(engine.provenance())
        except OcrUnavailable as exc:
            if phone:
                raise ValueError(f"Phone OCR could not start: {exc}") from exc
            _record_unavailable(doc, exc)
    return doc._ocr_engine


def _record_unavailable(doc: "Document", exc: OcrUnavailable) -> None:
    """Keep the first reason OCR could not start, and flag the document when it is Tesseract itself."""
    doc._ocr_error = doc._ocr_error or str(exc)
    if isinstance(exc, TesseractUnavailable) and "tesseract_unavailable" not in doc.flags:
        doc.flags.append("tesseract_unavailable")


def _released_model_missing(model: str, *, include_downloads: bool) -> bool:
    """Whether a model eligible for stock fallback resolves nowhere."""
    from heocr.models import MODELS, ModelError, resolve

    released = MODELS.get(model)
    if released is None or not (released.bundled or include_downloads):
        return False
    try:
        resolve(model)
    except ModelError:
        return True
    return False


def engine_for_model(doc: "Document", model: str | None) -> Tesseract | None:
    """The engine for one model (None: stock ``lang``), found once per document; None when unavailable."""
    settings = doc._ocr_settings
    if model in doc._ocr_engines:
        return doc._ocr_engines[model]
    try:
        engine = Tesseract.find(settings["cmd"], lang=settings["lang"], psm=settings["psm"], model=model)
        doc.components.update(engine.provenance())
        engine.photo_gray_otsu = settings.get("photo_gray_otsu", False)
        engine.read_marks = doc.options.get("repairs", True)
    except OcrUnavailable as exc:
        _record_unavailable(doc, exc)
        engine = None
    doc._ocr_engines[model] = engine
    if doc._ocr_engine is None:
        doc._ocr_engine = engine
    return engine


NUMBER_LANG = "eng"  # stock eng reads digits far better than stock heb, which drops or misreads isolated digits


def number_model_for(doc: "Document") -> Tesseract | None:
    """Stock ``eng`` at the document's Tesseract, found once; None when it is not installed, which is no fault in itself."""
    if doc._number_engine is None and doc._number_error is None:
        try:
            doc._number_engine = Tesseract.find(doc._ocr_settings["cmd"], lang=NUMBER_LANG, psm=7)
            doc.components["tesseract:number_lang"] = NUMBER_LANG
            for language, sha in doc._number_engine.models.items():
                doc.components[f"tesseract:{language}.traineddata"] = f"sha256:{sha}"
        except OcrUnavailable as exc:
            doc._number_error = str(exc)
    return doc._number_engine


def number_engine_for(doc: "Document") -> Tesseract | None:
    """The engine for second readings of numbers: stock ``eng`` at the same Tesseract, found once.

    Stock ``heb`` misreads isolated digits often (a table cell's "8,500,000" as "00"), so a
    number's second reading is in ``eng``. When ``eng`` is not installed, the document's own
    engine reads instead, and the document says so (``numbers_read_with_main_model``).
    """
    main = engine_for(doc)
    if main is None:
        return None
    numbers = number_model_for(doc)
    if numbers is None and "numbers_read_with_main_model" not in doc.flags:
        doc.flags.append("numbers_read_with_main_model")
    return numbers or main


def latin_reviewer_for(doc: "Document") -> Tesseract | None:
    """Find a stock mixed-language reviewer once, when the English pass proposes Latin text."""
    lang = "heb+eng"
    key = ("stock_language", lang)
    if key not in doc._ocr_engines:
        try:
            engine = Tesseract.find(doc._ocr_settings["cmd"], lang=lang, psm=7)
        except OcrUnavailable:
            engine = None
        if engine is not None:
            doc.components["tesseract:latin_review_lang"] = lang
            for language, sha in engine.models.items():
                doc.components[f"tesseract:latin_review:{language}.traineddata"] = f"sha256:{sha}"
        doc._ocr_engines[key] = engine
    return doc._ocr_engines[key]


def unavailable_reason(doc: "Document") -> str:
    if doc._ocr_settings is None:
        return "ocr turned off"
    return doc._ocr_error or "ocr unavailable"


def call_failures(doc: "Document") -> int:
    """Tesseract calls of this document that failed or timed out, over all its engines. A caller that
    catches the failure and carries on (a second reading, a check) leaves its reading out; this count
    is how the record says so (``ocr_call_failed``)."""
    engines = {id(e): e for e in (doc._ocr_engine, doc._number_engine, *doc._ocr_engines.values()) if e is not None}
    return sum(getattr(e, "failures", 0) for e in engines.values())


def layout_confidence(lines) -> tuple[int, float | None]:
    """The word count and mean scored confidence of the original layout reading."""
    confidences = [c for line in lines for c in line.confidences if c >= 0]
    return sum(len(line.confidences) for line in lines), round(sum(confidences) / len(confidences), 2) if confidences else None


def block_ocr(engine: Tesseract, lines) -> dict:
    """The ``ocr`` object of one block: engine, settings, and its own words and mean confidence."""
    words, confidence = layout_confidence(lines)
    return {
        "status": "unverified",
        "engine": "tesseract",
        "lang": engine.lang,
        "psm": engine.psm,
        "words": words,
        "mean_confidence": confidence,
        **({"model_route": dict(engine.route)} if getattr(engine, "route", None) else {}),
    }


from heocr.ocr import routes  # noqa: E402  (after engine_for_model, which it imports lazily)

__all__ = ["NUMBER_LANG", "OcrUnavailable", "Tesseract", "block_ocr", "call_failures", "engine_for", "engine_for_model", "number_engine_for", "number_model_for", "routes", "unavailable_reason"]
