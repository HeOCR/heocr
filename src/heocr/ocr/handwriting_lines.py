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
    if not chosen:
        return
    del doc.blocks[first_block:]
    del doc.unread[first_unread:]
    width, height = page.width, page.height
    bbox = [0.0, 0.0, width, height]
    dpi = round(scale * 72, 1)
    doc.blocks.append(Block(
        kind="text", source="ocr", tool=TOOL, page=index, text=written, bbox=bbox, direction="rtl",
        lines=[Line(written, bbox)],
        ocr={"status": "unverified", "engine": "heocr-reader-handwriting", "lang": "heb", "dpi": dpi,
             "words": len(written.split()), "mean_confidence": round(100 * confidence, 2)},
        flags=["ocr_unverified", "handwriting_reader"]))
    page.route = "ocr"
    page.flags[:] = [flag for flag in page.flags if flag != "ocr_found_no_text"] + ["handwriting_reader"]
    page.coverage.update(chars_ocr=len(written), status="ocr")
    page.signals["ocr_engine"] = "heocr-reader-handwriting"
