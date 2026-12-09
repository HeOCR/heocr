"""Handwritten lines at default settings (0.4.8.4): a one-line image that the print readers read badly is read by the
handwriting reader as well, and its reading is kept when it holds more Hebrew.

heocr reads every image with its print readers first, as before. Only a one-line image whose print reading is weak
is looked at again:

- the image was read as one line (the line-crop route) and the router's score of that reading (mean word confidence
  less the share of misspelt words, ``routes._score``) is under ``WEAK_SCORE``; or
- the print readers found no text at all in an image at least ``MIN_LINE_ASPECT`` times as wide as it is high.

The handwriting reader (heocr-reader-handwriting v1.0, bundled) then reads the whole image as one line, and its
reading replaces the print reading only when it is richer: more Hebrew words, or as many words and more Hebrew
letters. A printed line that the print reader read well is never read again, and a page that is not one line never
goes to this reader. The limits were set on development lines only (printed line panels of training scans and
synthetic old print, lines of Rashi script, and handwritten lines of training writers).

Before the handwriting reader's reading is kept, the print line reader (HeOCR's own reader of printed lines, the one the
line-crop route uses) reads the whole image as one line too (0.4.9). When the page reader found no text or little
text in a line of printed type, for example a line of pointed print whose vowel marks keep it off the line-crop route,
that reading is the better one: it is kept when it is at least as sure as the handwriting reader's
(``PRINT_LINE_MARGIN``) and richer than the print reading it replaces. Handwritten lines, which the print line reader
reads with low confidence, still go to the handwriting reader.

``extract(..., handwriting_lines=False)`` or ``heocr --no-handwriting-lines`` keeps the print reading in every case.
The experimental Kraken route (``handwriting=HandwritingConfig(...)``) is separate and is not changed by this.
"""

from __future__ import annotations

import re
from statistics import mean

from heocr.contract import Block, Line, Page, time_up

WEAK_SCORE = 0.5  # the router's line score under which a printed reading of one line is checked against handwriting
MIN_LINE_ASPECT = 2.5  # width over height: an image with no printed text is read as one handwritten line only when this wide
ALPHABET_SHA256 = "d00ffb524423761a8aebeccce8be07ecda30cedbfb198c4b89428ef2526f5668"
PRIORS_SHA256 = "5d68e8035eed29985d57ce0ee7a6382851083e25cd6a689ac648f0cfabd2e4cc"
PRINT_LINE_MARGIN = 0.0  # the print line reading is kept when its confidence is at least the handwriting reader's plus this (DEV, 12-09)
TOOL = "heocr-reader-handwriting v1.0"
_LETTER = re.compile("[א-ת]")


def enabled(doc) -> bool:
    return bool(doc._handwriting_lines and doc._ocr_settings is not None)


def _reader(doc):
    """The document's handwriting reader, loaded once; None, with a document flag, when it cannot run here."""
    key = "_handwriting_lines_reader"
    if key not in doc.__dict__:
        reader = None
        try:
            from heocr.models import HANDWRITING_READER, bundled_dir, locate
            from heocr.ocr.handwriting_reader import HandwritingLineReader

            model = locate(HANDWRITING_READER)
            data = bundled_dir()
            reader = HandwritingLineReader(
                model, data / "heocr_lines_handwriting.alphabet.json", data / "heocr_lines_handwriting.priors.json.gz",
                alphabet_sha256=ALPHABET_SHA256, priors_sha256=PRIORS_SHA256)
            doc.components[f"handwriting_reader:{HANDWRITING_READER.public_id}"] = f"sha256:{HANDWRITING_READER.sha256}"
        except Exception:  # a missing model, onnxruntime or numpy keeps the print reading
            doc.flags.append("handwriting_reader_unavailable")
        doc.__dict__[key] = reader
    return doc.__dict__[key]


def _measure(text: str) -> tuple[int, int]:
    from heocr.ocr.routes import _HEBREW_WORD, _plain

    return len(_HEBREW_WORD.findall(_plain(text))), len(_LETTER.findall(text))


def _weak(doc, page: Page, text: str, image) -> dict | None:
    """Why the print reading of this image is worth checking against handwriting, or None."""
    if page.signals.get("ocr_line_crop"):
        route = doc.options.get("ocr", {}).get("model_route") or {}
        score = (route.get("scores") or {}).get(route.get("domain"))
        if not text.strip():
            return {"reason": "line_crop_no_text"}
        if score is not None and score < WEAK_SCORE:
            return {"reason": "line_crop_weak", "print_score": score}
        return None
    if not text.strip() and image.width >= MIN_LINE_ASPECT * image.height:
        return {"reason": "line_image_no_text"}
    return None


def _print_line(doc, image):
    """The print line reader's reading of the whole image as one line, or None when it cannot read it here."""
    from PIL import ImageOps

    from heocr.ocr import crnn, routes
    from heocr.ocr.regions import paper_level

    reader = crnn.line_reader_for(doc, routes.model_for(routes.DEFAULT_DOMAIN))
    if reader is None:
        return None
    framed = ImageOps.expand(image, border=max(4, image.height // 8), fill=paper_level(image))
    try:
        reading = reader.read_many([framed], word_confidence=True)[0]
    except Exception:
        return None
    if reading is None or not reading.text.strip() or reading.confidence is None:
        return None
    return reading, reader.version


def _replace(doc, page, index, first_block, first_unread, scale, text, confidence, tool, engine, flag):
    del doc.blocks[first_block:]
    del doc.unread[first_unread:]
    bbox = [0.0, 0.0, page.width, page.height]
    doc.blocks.append(Block(
        kind="text", source="ocr", tool=tool, page=index, text=text, bbox=bbox, direction="rtl",
        lines=[Line(text, bbox)],
        ocr={"status": "unverified", "engine": engine, "lang": "heb", "dpi": round(scale * 72, 1),
             "words": len(text.split()), "mean_confidence": round(100 * confidence, 2)},
        flags=["ocr_unverified", flag]))
    page.route = "ocr"
    page.flags[:] = [f for f in page.flags if f != "ocr_found_no_text"] + [flag]
    page.coverage.update(chars_ocr=len(text), status="ocr")
    page.signals["ocr_engine"] = engine


def reconsider(doc, index: int, image, scale: float, first_block: int, first_unread: int, first_page: int) -> None:
    """Look again at the frame just read (pages ``first_page:``) when it is one line that the print readers read
    badly, and keep the handwriting reader's reading when it is richer. ``image`` is the frame in grey, as read."""
    if len(doc.pages) != first_page + 1 or time_up(doc):
        return
    page = doc.pages[first_page]
    text = " ".join(block.text for block in doc.blocks[first_block:] if block.text)
    why = _weak(doc, page, text, image)
    if why is None:
        return
    reader = _reader(doc)
    if reader is None:
        return
    try:
        written, confidence = reader.read(image)
    except Exception:
        page.flags.append("handwriting_reader_failed")
        return
    words, letters = _measure(written)
    print_words, print_letters = _measure(text)
    chosen = letters > 0 and (words > print_words or (words == print_words and letters > print_letters))
    page.signals["handwriting_lines"] = {**why, "words": words, "print_words": print_words, "letters": letters,
                                         "print_letters": print_letters, "chosen": chosen}
    printed = _print_line(doc, image) if chosen else None
    if printed is not None:
        printed, printed_tool = printed
        line_words, line_letters = _measure(printed.text)
        kept = (printed.confidence >= confidence + PRINT_LINE_MARGIN and line_letters > 0
                and (line_words, line_letters) > (print_words, print_letters))
        page.signals["print_line"] = {"words": line_words, "letters": line_letters,
                                      "confidence": round(printed.confidence, 4),
                                      "handwriting_confidence": round(confidence, 4), "chosen": kept}
        if kept:
            page.signals["handwriting_lines"]["chosen"] = False
            _replace(doc, page, index, first_block, first_unread, scale, printed.text, printed.confidence,
                     printed_tool, "heocr-line-reader", "print_line_reader")
            return
    if not chosen:
        return
    _replace(doc, page, index, first_block, first_unread, scale, written, confidence, TOOL, "heocr-reader-handwriting",
             "handwriting_reader")
