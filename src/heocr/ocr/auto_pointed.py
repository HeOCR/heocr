"""Pick a pointed line reader for one scan, after its ordinary reading."""

from __future__ import annotations

import re
import unicodedata

from heocr.contract import time_up
from heocr.ocr import crnn
from heocr.progress import counted

_WORD = re.compile(r"[א-ת][א-ת\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7]*")
_LETTER = re.compile("[א-ת]")
_MARK = re.compile(r"[\u05b0-\u05bc\u05c1\u05c2\u05c7]")


def measure(text: str) -> tuple[int, int]:
    """Marked and eligible Hebrew words. Normalize only the copy used for counting."""
    marked = words = 0
    for match in _WORD.finditer(unicodedata.normalize("NFD", text)):
        word = match[0]
        if len(_LETTER.findall(word)) >= 2:
            words += 1
            marked += bool(_MARK.search(word))
    return marked, words


def _direct(reader, line, original, reading, crop):
    """Keep the ordinary scan reader's direction, sign and punctuation safeguards."""
    reading = crnn.ordered_as(reading, original, line._words, restore_slashes=False)
    text = crnn._settled_by(reader, reading, line._words)
    if (crnn.mostly_latin(original, text) or crnn._unwritable_for(reader, original)
            or crnn.comparison_lost(original, text) or crnn.figures_differ(line.text, text)):
        return line.text
    if original.startswith(("-", "–", "—")) or "…" in original or "..." in original:
        text = crnn.scan_punctuation(text, original, crop, (0, 0, *crop.size))
    return text


def _marked(reader, mode, original, reading, frames, sure, modern):
    """Same choice of whole reading or aligned marks as marks_onto, with one inference."""
    if mode == "arbitrate" and crnn.arbitrated(reader, original, sure, reading):
        return reading.text
    scores = frames.astype(reader._np.float64)
    scores -= reader._np.logaddexp.reduce(scores, axis=-1, keepdims=True)
    result = crnn.constrained_marks(original, scores, reader.alphabet)
    if not result.taken:
        return None
    return crnn.union_dagesh(result.text, modern)[0] if mode == "union" else result.text


def reread(doc, signals, blocks, image, lines, boxes, chosen, before, *, mode=None, sure=None, modern=None) -> int:
    """Reuse the chosen line boxes and convention evidence. No page detection, layout or probe here.

    For a direct pointed read, before contains the original Tesseract lines. For marks on an
    ordinary reader's output it contains only those lines that went through the pointed pass.
    """
    marked, words = measure("\n".join(block.text for block in blocks if block.source == "ocr" and block.kind == "text"))
    signal = {"reader": "pointed", "words": words, "marked": marked,
              "share": round(marked / words, 6) if words else 0.0}
    signals["ocr_pointed_reader"] = signal
    if words < 20:
        signal["reason"] = "too_few_words"
    elif 100 * marked < 61 * words:
        signal["reason"] = "below_threshold"
    elif not chosen:
        signal["reason"] = "no_pointed_lines"
    elif time_up(doc):
        signal["reason"] = "time_limit"
    else:
        reader = crnn._fullypointed_reader(doc, automatic=True)
        if reader is None:
            signal["reason"] = "model_unavailable"
            return 0
        crops = [image.crop(boxes[i]) for i in chosen]
        logits = [] if mode else None
        try:
            results = reader.read_many(crops, alternatives=False, convention_evidence=before,
                                       logits_out=logits, **counted(doc, len(chosen)))
        except (OSError, ValueError):
            signal["reason"] = "read_failed"
            return 0
        changes = []
        for j, (i, reading) in enumerate(zip(chosen, results, strict=True)):
            if time_up(doc):
                signal["reason"] = "time_limit"
                return 0
            block, line = lines[i]
            if (line._inserted or reading is None or reading.confidence is None
                    or reading.confidence < crnn.FULLYPOINTED_MIN_CONFIDENCE or not reading.text.strip()):
                continue
            if mode is None:
                new = _direct(reader, line, before[j], reading, crops[j])
            else:
                new = _marked(reader, mode, before[j], reading, logits[j],
                              sure[j] if sure is not None else None, modern[j] if modern is not None else None)
            if new and new.strip() and new != line.text:
                changes.append((block, line, new))
        signal.update(reader="fullypointed", reason="marked_share", lines=len(chosen), changed=len(changes))
        return crnn._set_line_texts(changes)
    return 0
