"""Read a standalone image of one printed line without page segmentation."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import math
import re

from heocr.contract import Page, Unread, time_up
from heocr.ocr import OcrUnavailable, engine_for, engine_for_model, routes, unavailable_reason
from heocr.ocr.regions import MAX_RENDER_PIXELS, paper_level
from heocr.ocr.tesseract import DEFAULT_PSM, OcrResult

_SINGLE_LINE = 7
_MIN_ASPECT = 3.0  # an image is read as one line when it is at least this many times as wide as it is high
_RAW_LINE = 13
_MIN_RAW_CONFIDENCE = 50
_HEBREW_RUN = re.compile(r"([א-ת֑-ׇ]+)")
_INLINE_CODE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*\((?=[^()]*[A-Za-z])(?=[^()]*[0-9])[^()]+\)")
_LATIN = re.compile(r"[A-Za-z]")
_SIGN = re.compile(r"[+−-]")
_LOOKALIKES = str.maketrans("OIl", "011")
_MIN_INLINE_CODE_CONFIDENCE = 85


_STACKED_VALLEY = .74


_CUT_HEIGHT = .90  # a neighbour's cut edge is under this share of the line's height (DEV, 12-10; .65 on 12-09)
_CUT_INK = .40     # and holds under this share of the ink


def _stacked_lines(sample) -> bool:
    """Whether the rows show two bodies of text with nearly blank rows between them.

    Speckle on aged paper can fill the whitespace between lines, so one band is
    found where there are two or three. After a median filter removes the
    speckle, the rows between lines hold far less ink than the lines on either
    side. Within one line of Hebrew print, the rows between the strong top and
    bottom strokes of the letters keep more ink than that.
    """
    import numpy as np
    from PIL import ImageFilter

    smooth = sample.filter(ImageFilter.MedianFilter(3))
    rows = (np.asarray(smooth) < paper_level(smooth) - 30).sum(axis=1).astype(float)
    rows = np.convolve(rows, np.ones(3) / 3, mode="same")
    core = np.flatnonzero(rows >= .5 * rows.max()) if rows.max() > 0 else []
    if len(core) < 3:
        return False  # the filter can erase thin strokes; keep the band found without it
    inner = rows[core[0]:core[-1] + 1]
    before = np.maximum.accumulate(inner)
    after = np.maximum.accumulate(inner[::-1])[::-1]
    sides = np.minimum(before[:-2], after[2:])
    return bool(len(sides) and (1 - inner[1:-1] / sides).max() >= _STACKED_VALLEY)


def _ruling(rows, ink_width) -> bool:
    """A ruling is a thin run of nearly solid rows standing well above the rows around it. A dense row inside a body
    of text on textured paper (old-document renders, aged scans) rises gradually out of its neighbours instead."""
    import numpy as np

    full = np.flatnonzero(rows >= .8 * ink_width)
    runs = np.split(full, np.flatnonzero(np.diff(full) > 1) + 1)
    height = len(rows)
    for run in runs:
        if len(run) > max(3, .15 * height):
            continue
        reach = max(2, len(run) + 1)
        around = np.concatenate([rows[max(0, run[0] - reach):run[0]], rows[run[-1] + 1:run[-1] + 1 + reach]])
        if around.size == 0 or rows[run].max() - np.median(around) >= .25 * ink_width:
            return True
    return False


def _lines_under_speckle(image) -> bool:
    """True when speckled paper hides the whitespace between two or more lines of text. A 5-pixel median clears
    isolated specks but keeps strokes; it counts only when there was speckle to clear (the densest row loses ink),
    the strokes survive it (the densest row keeps at least half), and each gap it opens is, in the image as given,
    no inkier than the margins: a median can also cut thin strokes and split one line into its tops and bases."""
    import numpy as np
    from PIL import Image, ImageFilter

    def profile(picture):
        picture.thumbnail((1200, 400), Image.Resampling.BOX)
        return (np.asarray(picture) < paper_level(picture) - 30).sum(axis=1)

    raw, rows = profile(image.copy()), profile(image.filter(ImageFilter.MedianFilter(5)))
    peak, raw_peak = int(rows.max()), int(raw.max())
    if raw_peak < 2 or not .5 * raw_peak <= peak <= .95 * raw_peak:
        return False
    occupied = np.flatnonzero(rows >= max(2, .08 * peak))
    groups = np.split(occupied, np.flatnonzero(np.diff(occupied) > max(2, .06 * len(rows))) + 1)
    groups = [group for group in groups if rows[group].sum() >= .13 * rows[occupied].sum()]
    if len(groups) < 2:
        return False
    inside = np.zeros(len(rows), bool)
    for group in groups:
        inside[group[0]:group[-1] + 1] = True
    margin = float(np.median(raw[~inside]))
    gaps = [raw[upper[-1] + 1:lower[0]].mean() for upper, lower in zip(groups, groups[1:])]
    return all(gap - margin <= .06 * (raw_peak - margin) for gap in gaps)


_FLAT_WINDOW = 10  # the paper is estimated over a tenth of the image's height (DEV, 12-10)
_FLAT_INK = .75     # a pixel under this share of the paper's brightness around it is ink


def _lines_on_aged_paper(sample) -> bool:
    """True when two or more lines show once the paper is flattened (0.4.9).

    On aged paper (texture, stains, uneven light) the rows between two lines can be as dark as faded strokes, so the
    image's ink seems to be one band. The paper's own brightness is estimated around every pixel (the brightest
    pixels within a tenth of the image's height, smoothed), and ink is what is clearly darker than the paper there.
    The lines then separate again; the cut edge of a neighbour line is set aside as in ``text_band``.
    """
    return len(_flat_paper_lines(sample)) >= 2


def _flat_paper_lines(sample):
    """The row groups of the lines in ``sample`` once its paper is flattened (see ``_lines_on_aged_paper``), the cut
    edges of neighbour lines set aside; each group is an array of the sample's rows."""
    import numpy as np
    from PIL import ImageFilter

    size = max(5, (sample.height // _FLAT_WINDOW) | 1)
    paper = sample.filter(ImageFilter.MaxFilter(size)).filter(ImageFilter.GaussianBlur(size))
    ink = np.asarray(sample, float) < _FLAT_INK * np.maximum(1, np.asarray(paper, float))
    rows = ink.sum(axis=1)
    peak = int(rows.max())
    occupied = np.flatnonzero(rows >= max(2, .08 * peak))
    if peak < 2 or len(occupied) < 3:
        return []
    groups = np.split(occupied, np.flatnonzero(np.diff(occupied) > max(2, .06 * sample.height)) + 1)
    groups = [group for group in groups if rows[group].sum() >= .13 * rows[occupied].sum()]
    groups, _ = _without_cut_neighbours(groups, rows, sample.height)
    return groups


def line_bands(image) -> list[tuple[int, int]]:
    """The top and bottom rows, in the image's own pixels, of each line of text that shows once the paper is flattened,
    from the top down, each with a quarter of its height around it for points and marks (0.4.10). An image of one
    line gives one band; textured or stained paper does not join two lines into one band, as it can for the page
    reader."""
    from PIL import Image

    sample = image.copy()
    sample.thumbnail((1200, 400), Image.Resampling.BOX)
    scale = image.height / sample.height
    bands = []
    for group in _flat_paper_lines(sample):
        top, bottom = int(group[0]), int(group[-1]) + 1
        pad = max(1, (bottom - top) // 4)
        bands.append((max(0, math.floor((top - pad) * scale)), min(image.height, math.ceil((bottom + pad) * scale))))
    return bands


def _without_cut_neighbours(groups, rows, height):
    """Set aside the cut edges of neighbour lines (0.4.9).

    A line cropped from a page often keeps a strip of the line above or below it: the vowel points, descenders or
    ascenders of the neighbour, cut by the crop, or most of the neighbour when the crop is loose. Such a strip touches
    the top or bottom edge of the image, is shorter than the line itself (under nine tenths of its height) and holds
    less ink. A second line of the image's own, even a tightly cropped one,
    is as tall as the first or carries as much ink, so it is still counted.
    """
    import numpy as np

    if len(groups) < 2:
        return groups, []
    main = max(groups, key=lambda group: rows[group].sum())
    height_main, ink = main[-1] - main[0] + 1, rows[np.concatenate(groups)].sum()
    cut = [group for group in groups if group is not main and (group[0] <= 1 or group[-1] >= height - 2)
           and group[-1] - group[0] + 1 < _CUT_HEIGHT * height_main and rows[group].sum() < _CUT_INK * ink]
    return [group for group in groups if not any(group is edge for edge in cut)], cut


def text_band(image, *, veto: bool = True, allow_cut_neighbours: bool = True) -> tuple[int, int, int, int] | None:
    """Bound the ink of one horizontal text band, in the original image pixels (see ``band_and_reason``)."""
    return band_and_reason(image, veto=veto, allow_cut_neighbours=allow_cut_neighbours)[0]


def band_and_reason(image, *, veto: bool = True, allow_cut_neighbours: bool = True):
    """Bound the ink of one horizontal text band, in the original image pixels, and say which test refused the image
    ("" when a band is found; None for the band otherwise).
    ``veto=False`` skips the stacked-lines test (the band of 0.4.8).
    ``allow_cut_neighbours=False`` requires a band without detected text at its edges."""
    if image.width < _MIN_ASPECT * image.height or image.height < 5:
        return None, "aspect"

    import numpy as np
    from PIL import Image

    sample = image.copy()
    sample.thumbnail((1200, 400), Image.Resampling.BOX)
    ink = np.asarray(sample) < paper_level(sample) - 30
    rows = ink.sum(axis=1)
    peak = int(rows.max())
    if peak < 2:
        return None, "dust"  # dust
    ink_columns = np.flatnonzero(ink.any(axis=0))
    ink_width = int(ink_columns[-1] - ink_columns[0]) + 1
    if peak >= .8 * ink_width and _ruling(rows, ink_width):
        return None, "ruling"  # a ruling across the content, even on a page with wide blank margins
    occupied = np.flatnonzero(rows >= max(2, .08 * peak))
    if len(occupied) < 3:
        return None, "few_rows"
    # Ignore an isolated row of specks, but don't merge two bodies of text
    # separated by the whitespace between lines.
    groups = np.split(occupied, np.flatnonzero(np.diff(occupied) > max(2, .06 * sample.height)) + 1)
    groups = [group for group in groups if rows[group].sum() >= .13 * rows[occupied].sum()]
    cut = []
    if allow_cut_neighbours:
        groups, cut = _without_cut_neighbours(groups, rows, sample.height)
    if len(groups) != 1 or (veto and _stacked_lines(sample)):
        return None, "groups_or_stacked"
    if _lines_under_speckle(image):
        return None, "speckle"  # lines on speckled paper, joined by the speckle
    if _lines_on_aged_paper(sample):
        return None, "aged_paper"  # lines on aged paper, joined by its texture, stains or uneven light
    top, bottom = int(groups[0][0]), int(groups[0][-1]) + 1
    # Include punctuation and vowel points above or below the main text band, but not a neighbour line's cut edge.
    pad = max(1, (bottom - top) // 4)
    top, bottom = max(0, top - pad), min(sample.height, bottom + pad)
    for edge in cut:
        if edge[-1] < groups[0][0]:
            top = max(top, (int(edge[-1]) + 1 + int(groups[0][0])) // 2)
        else:
            bottom = min(bottom, (int(edge[0]) + int(groups[0][-1]) + 1) // 2)
    _, columns = np.nonzero(ink[top:bottom])
    left, right = int(columns.min()), int(columns.max()) + 1
    if right - left < bottom - top:
        return None, "narrow"
    return (math.floor(left * image.width / sample.width), math.floor(top * image.height / sample.height),
            math.ceil(right * image.width / sample.width), math.ceil(bottom * image.height / sample.height)), ""


def _read(engine, image, dpi, stop):
    """A bounded single-line read with the existing raw-line fallback."""
    for psm in (_SINGLE_LINE, _RAW_LINE):
        if stop():
            break
        try:
            result = engine.recognize(image, dpi=dpi, psm=psm)
        except OcrUnavailable:
            continue
        if len(result.lines) != 1 or not any(c.isalnum() for c in result.lines[0].text):
            continue
        if psm == _SINGLE_LINE or (result.mean_confidence or 0) >= _MIN_RAW_CONFIDENCE:
            return result, psm
    return None


def _engine_and_reading(doc, crop, dpi, automatic):
    settings = doc._ocr_settings
    asked = settings["model"] == "auto"  # ocr_model="auto"; otherwise the default model, which falls back as it always has
    if automatic:
        settings["model"] = "auto"
    main = engine_for(doc)
    stop = lambda: time_up(doc)
    first = _read(main, crop, dpi, stop) if main is not None else None
    if not automatic:
        return main, first
    readings = {routes.DEFAULT_DOMAIN: first} if first else {}
    missing, skipped = [], []
    for domain, model in routes.candidates().items():
        if domain == routes.DEFAULT_DOMAIN or stop():
            continue
        if not asked:
            # The default model reads a one-line image with the modern model alone, as 0.4.13 did once the other kinds'
            # models were bundled (0.4.14): read with them, handwritten lines lost characters (ivrit.ai, restricted-eval#3342).
            skipped.append(domain)
            continue
        engine = engine_for_model(doc, model)
        if engine is None:
            missing.append(domain)
        elif (result := _read(engine, crop, dpi, stop)) is not None:
            readings[domain] = result
    domain = routes.choose_line_crop(doc, {key: value[0] for key, value in readings.items()}, missing, skipped)
    return engine_for(doc), readings.get(domain)


def _image_ocr_line(result, zoom, pad, width, height):
    """Return the one OCR line and its words in the original frame."""
    def box(coords):
        return [max(0, min(edge, (value - pad) / zoom))
                for value, edge in zip(coords, (width, height, width, height), strict=True)]

    line = result.lines[0]
    words = [replace(word, bbox=box(word.bbox)) for word in line.words]
    return replace(line, bbox=box(line.bbox), words=words)


def _keep_inline_codes(first, second: str) -> str:
    """Keep a confident parenthesized Latin code between unchanged Hebrew runs."""
    if not _INLINE_CODE.search(first.text):
        return second
    first_words = [word for word in first.words if _LATIN.search(word.text)]
    if (not first_words
            or sum(word.confidence for word in first_words) < _MIN_INLINE_CODE_CONFIDENCE * len(first_words)):
        return second
    before, after = (_HEBREW_RUN.split(text) for text in (first.text, second))
    if len(before) < 5 or before[1::2] != after[1::2]:
        return second

    def letters_and_figures(text):
        return "".join(char for char in text if char.isalnum()).translate(_LOOKALIKES)

    for index in range(2, len(before) - 1, 2):
        original, revised = before[index], after[index]
        if (_INLINE_CODE.search(original)
                and _SIGN.findall(original) == _SIGN.findall(revised)
                and letters_and_figures(original) == letters_and_figures(revised)):
            after[index] = original
    return "".join(after)


_RULE_SHARE = .6  # a row is a rule when this share of the width is darker than the paper
_RULE_TOTAL = .2  # the rules together are at most this share of the height
_RULE_AROUND = .45  # the rows next to a rule are at most this dark on average
_RULE_THICK = .12  # and a rule is at most this share of the height thick
_RULE_MAX_ROWS = 12  # all the painted rows of one crop together
_RULE_MIN_SHARE = .06  # of the crop's height


def without_ruling(image):
    """The image of a single line with the horizontal ruling of its paper taken out, or None when it shows none.

    A rule is a thin run of rows in which most of the width is darker than the paper (any colour: blue, grey or black).
    Where the rows just above and below the rule are paper, the rule is painted over with the paper; where ink touches
    it (a letter crossing the rule) the pixels stay. Only line-shaped images are looked at, so a page is never changed.
    """
    import numpy as np
    from PIL import Image

    if image.width < 3 * image.height or image.height < 12:
        return None
    gray = image.convert("L")
    paper = paper_level(gray)
    pixels = np.asarray(gray).astype(int)
    dark = pixels < paper - 15
    share = dark.mean(axis=1)
    rows = np.flatnonzero(share >= _RULE_SHARE)
    if rows.size == 0:
        return None
    if rows.size > _RULE_TOTAL * image.height:
        return None  # mostly dark rows: a block of ink or a dark ground, not a ruled sheet
    runs = np.split(rows, np.flatnonzero(np.diff(rows) > 3) + 1)  # rules a row or two apart count as one
    height = image.height
    painted = np.asarray(image.convert("RGB")).copy()
    changed = False
    ruled_rows = 0
    for run in runs:
        if run[-1] - run[0] + 1 > max(3, _RULE_THICK * height):
            continue  # a block of ink, not a rule
        top, bottom = max(0, run[0] - 1), min(height, run[-1] + 2)  # the soft edge of the rule belongs to it
        if top < 1 or bottom >= height:
            continue  # at the edge of the image: no way to tell a rule from the text
        reach = max(3, bottom - top)
        if share[max(0, top - reach):top].mean() > _RULE_AROUND or share[bottom:bottom + reach].mean() > _RULE_AROUND:
            continue  # a rule stands out of the rows around it; the thick edge of a dense body of text does not
        crossing = dark[top - 1] | dark[bottom]  # a stroke touches the rule from above or from below
        free = ~crossing
        band = painted[top:bottom]
        band[:, free] = (paper, paper, paper)
        changed = True
        ruled_rows += bottom - top
    if not changed or ruled_rows > _RULE_MAX_ROWS or ruled_rows < _RULE_MIN_SHARE * height:
        # A rule is a few rows, and a real part of a tight crop: a tall crop with thin rules reads fine as it is
        # (light-ruled Pinkas crops read worse after the paint-out), a wide band of painted rows is no ruling.
        return None
    return Image.fromarray(painted, "RGB").convert(image.mode if image.mode in ("L", "RGB") else "RGB")


def line_band(doc, image, scale) -> tuple[int, int, int, int] | None:
    """The band to read as one line: the band of 0.4.8. The stacked-lines test of 0.4.8.1 and 0.4.8.2 is not
    used here: on real single lines of some scripts it sent the line to the page reader, which read it worse.
    An image whose single-line read is empty still falls back to the page reader (see read_line_crop)."""
    return text_band(image, veto=False)


def _band_by_line_reader(doc, index, image, scale, band, dpi, signals) -> int:
    """Read the band as one line with the document's line reader; add its block and return its characters (0: none)."""
    from PIL import ImageOps

    from heocr.contract import Block, Line

    reader = doc._crnn
    framed = ImageOps.expand(image, border=max(4, image.height // 8), fill=paper_level(image))
    try:
        reading = reader.read_many([framed], word_confidence=True)[0]
    except Exception:  # a reader failure leaves the page reading to try
        return 0
    text = " ".join(reading.text.split()) if reading is not None else ""
    if not any(character.isalpha() for character in text) or reading.confidence is None:
        return 0
    bbox = [value / scale for value in band]
    doc.blocks.append(Block(
        kind="text", source="ocr", tool=reader.version, page=index, text=text, bbox=bbox, direction="rtl",
        lines=[Line(text, bbox)],
        ocr={"status": "unverified", "engine": "crnn", "model_sha256": reader.sha256, "lang": "heb", "dpi": dpi,
             "words": len(text.split()), "mean_confidence": round(100 * reading.confidence, 2)},
        flags=["ocr_unverified", "ocr_line_crop", "ocr_line_reader_only"]))
    signals["ocr_line_crop_reader_only"] = True
    return len("".join(text.split()))


def read_line_crop(doc, index, image, scale, width, height, signals, flags, band) -> bool:
    """Read a one-band image as a single line. Return False, leaving the document as it was,
    when single-line OCR returns no text so that the caller reads the image as a page."""
    from PIL import Image, ImageOps

    from heocr.ocr.crnn import read_page_lines
    from heocr.pdf.reader import _ocr_blocks, _own_line_reader

    settings = doc._ocr_settings
    automatic = settings["model"] == "auto" or (
        settings["model"] == routes.model_for(routes.DEFAULT_DOMAIN) and settings.get("fallback_to_stock")
    )
    # A tiny line magnified with its whole frame is easier to read. Retain the
    # same pixels and padding for every model and put resulting boxes back.
    zoom = min(3, max(1, math.ceil(24 / (band[3] - band[1]))))
    pad = 10
    while (zoom * image.width + 2 * pad) * (zoom * image.height + 2 * pad) > MAX_RENDER_PIXELS:
        if zoom == 1:
            pad = 0  # the image reader already bounded the original frame
            break
        zoom -= 1
    enlarged = image if zoom == 1 else image.resize((zoom * image.width, zoom * image.height), Image.Resampling.BICUBIC)
    crop = ImageOps.expand(enlarged, border=pad, fill=paper_level(image)) if pad else enlarged
    dpi = min(2400, max(1, round(scale * zoom * 72)))
    snapshot = (len(doc.blocks), dict(doc.components), dict(signals), list(doc.flags), settings["model"],
                deepcopy(getattr(doc, "_route", None)), deepcopy(doc.options.get("ocr", {}).get("model_route")))
    engine, reading = _engine_and_reading(doc, crop, dpi, automatic)
    signals.update(ocr_line_crop=True, ocr_line_crop_dpi=dpi)
    flags = [*flags, "ocr_line_crop"]
    chars = 0
    if reading is not None:
        result, psm = reading
        line = _image_ocr_line(result, zoom, pad, *image.size)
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
                    if engine.lang == routes.model_for(routes.DEFAULT_DOMAIN) and len(doc.blocks) == first + 1:
                        block = doc.blocks[first]
                        mixed = _keep_inline_codes(line, block.text)
                        if mixed != block.text:
                            from heocr.textflags import text_flags

                            chars += len("".join(mixed.split())) - len("".join(block.text.split()))
                            stale = set(text_flags(block.text))
                            block.text = block.lines[0].text = mixed
                            block.lines[0]._align_words()
                            block.flags[:] = [flag for flag in block.flags if flag not in stale] + text_flags(mixed)
                            signals["ocr_line_crop_inline_code"] = "tesseract"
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
    if chars <= 0 and engine is not None and not engine.failures and not time_up(doc):
        # Single-line OCR found no line, but the band is one line: HeOCR's line reader for this model reads the band on
        # its own before the page reading. It gives no reading for an image it cannot read as one line (0.4.9).
        del doc.blocks[snapshot[0]:]
        with _own_line_reader(doc, "T5", signals) as select:
            if select is not None:
                select(engine, signals)
            if doc._crnn is not None:
                chars = _band_by_line_reader(doc, index, image, scale, band, dpi, signals)
        if chars > 0:
            flags.append("ocr_line_reader_only")
    if chars <= 0 and engine is not None and not engine.failures and not time_up(doc):
        # The band test can take a short multi-line image for one line; a page reading may find its text.
        blocks, components, before, doc_flags, model, route, record = snapshot
        del doc.blocks[blocks:]
        doc.components.clear()
        doc.components.update(components)
        doc.flags[:] = doc_flags
        settings["model"] = model
        if hasattr(doc, "_route"):
            doc._route = route
        if record is None:
            doc.options.get("ocr", {}).pop("model_route", None)
        else:
            doc.options["ocr"]["model_route"] = record
        signals.clear()
        signals.update(before, ocr_line_crop_page_fallback=True)
        return False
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
        doc.unread.append(Unread(scope="line", reason=reason, page=index, bbox=[value / scale for value in band], detail=detail))
    doc.pages.append(Page(index, width, height, "T5", "ocr" if engine is not None else "none", signals,
                          {"chars_total": 0, "chars_read": 0, "chars_ocr": max(0, chars),
                           "status": "ocr" if chars > 0 else "unread"}, flags))
    return True


def accepts_settings(doc) -> bool:
    """Keep explicit page modes and specialist pipelines on their current paths."""
    from heocr.pdf.reader import _ordinary_reading

    settings = doc._ocr_settings
    return bool(settings and settings["psm"] in (DEFAULT_PSM, _SINGLE_LINE) and _ordinary_reading(doc)
                and not (doc._ocr_numbers is True and doc.options.get("check_numbers")))
