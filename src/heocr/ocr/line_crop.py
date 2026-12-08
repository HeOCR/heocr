"""Read a standalone image of one printed line without page segmentation."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import math
from typing import NamedTuple

from heocr.contract import Page, Unread, time_up
from heocr.ocr import OcrUnavailable, engine_for, engine_for_model, routes, unavailable_reason
from heocr.ocr.regions import MAX_RENDER_PIXELS, paper_level
from heocr.ocr.tesseract import DEFAULT_PSM, OcrResult

_SINGLE_LINE = 7
_RAW_LINE = 13
_MIN_RAW_CONFIDENCE = 50


class TextBand(NamedTuple):
    left: int
    top: int
    right: int
    bottom: int
    crop_top: int
    crop_bottom: int


def text_band(image) -> TextBand | None:
    """Locate the text band and any edge fragments to trim, in original pixels."""
    if image.width < 2 * image.height or image.height < 5:
        return None

    import numpy as np
    from PIL import Image

    sample = image.copy()
    sample.thumbnail((1200, 400), Image.Resampling.BOX)
    ink = np.asarray(sample) < paper_level(sample) - 30
    rows = ink.sum(axis=1)
    peak = int(rows.max())
    if peak < 2:
        return None  # dust
    ink_columns = np.flatnonzero(ink.any(axis=0))
    ink_width = int(ink_columns[-1] - ink_columns[0]) + 1
    if peak >= .8 * ink_width:
        return None  # a ruling across the content, even on a page with wide blank margins
    occupied = np.flatnonzero(rows >= max(2, .08 * peak))
    if len(occupied) < 3:
        return None
    # Ignore an isolated row of specks, but don't merge two bodies of text
    # separated by the whitespace between lines.
    groups = np.split(occupied, np.flatnonzero(np.diff(occupied) > max(2, .06 * sample.height)) + 1)
    groups = [group for group in groups if rows[group].sum() >= .13 * rows[occupied].sum()]
    if not groups:
        return None
    main = max(groups, key=lambda group: group[-1] - group[0])
    top, bottom = int(main[0]), int(main[-1]) + 1
    top_limit, bottom_limit = 0, sample.height
    for group in groups:
        if group is main:
            continue
        # A tight line cut from a page can include the edge of its neighbor.
        # A second full-height row, or an interior row, still needs page layout.
        if group[-1] - group[0] + 1 >= .75 * (bottom - top):
            return None
        if group[0] <= 1:
            top_limit = int(group[-1]) + 1
        elif group[-1] >= sample.height - 2:
            bottom_limit = int(group[0])
        else:
            return None
    # Include punctuation above or below the main text band.
    pad = max(1, (bottom - top) // 4)
    top, bottom = max(top_limit, top - pad), min(bottom_limit, bottom + pad)
    _, columns = np.nonzero(ink[top:bottom])
    left, right = int(columns.min()), int(columns.max()) + 1
    if right - left < bottom - top:
        return None
    return TextBand(
        math.floor(left * image.width / sample.width), math.floor(top * image.height / sample.height),
        math.ceil(right * image.width / sample.width), math.ceil(bottom * image.height / sample.height),
        math.ceil(top_limit * image.height / sample.height), math.floor(bottom_limit * image.height / sample.height),
    )


def _read(engine, image, dpi, stop):
    """A bounded single-line read with the existing raw-line fallback."""
    from PIL import ImageOps

    for psm, normalize in ((_SINGLE_LINE, False), (_RAW_LINE, False), (_SINGLE_LINE, True)):
        if stop():
            break
        try:
            crop = ImageOps.autocontrast(image) if normalize else image
            result = engine.recognize(crop, dpi=dpi, psm=psm)
        except OcrUnavailable:
            continue
        if len(result.lines) != 1 or not any(c.isalnum() for c in result.lines[0].text):
            continue
        if (psm == _SINGLE_LINE and not normalize) or (result.mean_confidence or 0) >= _MIN_RAW_CONFIDENCE:
            return result, psm
    return None


def _engine_and_reading(doc, crop, dpi, automatic):
    settings = doc._ocr_settings
    if automatic:
        settings["model"] = "auto"
    main = engine_for(doc)
    stop = lambda: time_up(doc)
    first = _read(main, crop, dpi, stop) if main is not None else None
    if not automatic:
        return main, first
    readings = {routes.DEFAULT_DOMAIN: first} if first else {}
    missing = []
    for domain, model in routes.candidates().items():
        if domain == routes.DEFAULT_DOMAIN or stop():
            continue
        engine = engine_for_model(doc, model)
        if engine is None:
            missing.append(domain)
        elif (result := _read(engine, crop, dpi, stop)) is not None:
            readings[domain] = result
    domain = routes.choose_line_crop(doc, {key: value[0] for key, value in readings.items()}, missing)
    return engine_for(doc), readings.get(domain)


def _image_ocr_line(result, zoom, pad, width, height, top):
    """Return the one OCR line and its words in the original frame."""
    def box(coords):
        return [max(0, min(edge, (value - pad) / zoom + offset))
                for value, edge, offset in zip(coords, (width, height, width, height), (0, top, 0, top), strict=True)]

    line = result.lines[0]
    words = [replace(word, bbox=box(word.bbox)) for word in line.words]
    return replace(line, bbox=box(line.bbox), words=words)


def read_line_crop(doc, index, image, scale, width, height, signals, flags, band):
    from PIL import Image, ImageOps

    from heocr.ocr.crnn import read_page_lines
    from heocr.pdf.reader import _ocr_blocks, _own_line_reader

    settings = doc._ocr_settings
    automatic = settings["model"] == "auto" or (
        settings["model"] == routes.model_for(routes.DEFAULT_DOMAIN) and settings.get("fallback_to_stock")
    )
    # Read the chosen horizontal band and retain the side bearings of the crop.
    # Every model gets the same image, and the records use the original frame.
    strip = image
    if band.crop_top or band.crop_bottom < image.height:
        strip = image.crop((0, band.crop_top, image.width, band.crop_bottom))
    zoom = min(3, max(1, math.ceil(24 / (band.bottom - band.top))))
    pad = 10
    while (zoom * strip.width + 2 * pad) * (zoom * strip.height + 2 * pad) > MAX_RENDER_PIXELS:
        if zoom == 1:
            pad = 0  # the image reader already bounded the original frame
            break
        zoom -= 1
    enlarged = strip if zoom == 1 else strip.resize((zoom * strip.width, zoom * strip.height), Image.Resampling.BICUBIC)
    crop = ImageOps.expand(enlarged, border=pad, fill=paper_level(image)) if pad else enlarged
    dpi = min(2400, max(1, round(scale * zoom * 72)))
    engine, reading = _engine_and_reading(doc, crop, dpi, automatic)
    signals.update(ocr_line_crop=True, ocr_line_crop_dpi=dpi)
    flags = [*flags, "ocr_line_crop"]
    chars = 0
    if reading is not None:
        result, psm = reading
        line = _image_ocr_line(result, zoom, pad, *image.size, band.crop_top)
        first = len(doc.blocks)
        with _own_line_reader(doc, "T5", signals) as select:
            if select is not None:
                select(engine, signals)
            chars = _ocr_blocks(doc, index, engine, OcrResult([line]), scale, flags=("ocr_line_crop",))
            if doc._crnn is not None:
                original = deepcopy(doc.blocks[first:])
                revised = chars + read_page_lines(doc, doc.blocks[first:], image, scale)
                if revised > 0:
                    chars = revised
                else:
                    doc.blocks[first:] = original
                    signals["ocr_line_crop_reader_fallback"] = "empty_neural_read"
        signals["ocr_line_crop_psm"] = psm
        doc.components["tesseract:psm"] = str(psm)
        for block in doc.blocks[first:]:
            if block.ocr is not None:
                block.ocr["psm"] = psm
                if engine.route:
                    block.ocr["model_route"] = dict(engine.route)
    if chars <= 0:
        if time_up(doc):
            reason, detail = "time_limit", "the time limit expired during single-line OCR"
        elif engine is None:
            reason, detail = "ocr_route_unavailable", unavailable_reason(doc)
        elif engine.failures:
            reason, detail = "ocr_failed", "single-line OCR failed to return text"
        else:
            reason, detail = "ocr_found_no_text", "single-line image contains ink but OCR returned no text"
        flags.append(reason)
        doc.unread.append(Unread(scope="line", reason=reason, page=index, bbox=[value / scale for value in band[:4]], detail=detail))
    doc.pages.append(Page(index, width, height, "T5", "ocr" if engine is not None else "none", signals,
                          {"chars_total": 0, "chars_read": 0, "chars_ocr": max(0, chars),
                           "status": "ocr" if chars > 0 else "unread"}, flags))


def accepts_settings(doc) -> bool:
    """Keep explicit page modes and specialist pipelines on their current paths."""
    from heocr.pdf.reader import _ordinary_reading

    settings = doc._ocr_settings
    return bool(settings and settings["psm"] in (DEFAULT_PSM, _SINGLE_LINE) and _ordinary_reading(doc)
                and not (doc._ocr_numbers is True and doc.options.get("check_numbers")))
