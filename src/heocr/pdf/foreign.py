"""Check weak words in foreign prose after the scan route has settled its lines."""

from __future__ import annotations

from collections import defaultdict
from difflib import SequenceMatcher
import re

from heocr.contract import Unread, time_up
from heocr.ocr import OcrUnavailable, Tesseract

# Distinct function words, so a repeated name or one short homograph cannot pick a reader.
_CUES = {
    "eng": "the a an is was that from have of and as be or in with on by which this not to it for but shall his all has are its",
    "deu": "das der die den dem des und ist zu auf mit im nicht von auch sich eine ein wird durch als aus es bei für an hat werden nach seine",
    "fra": "la le les une des du est et en pour que au dans un avec sur qui il ce de ne par pas ses",
    "lat": "est et ut cum ad non in id qui ne sed ex sunt per hoc quod eius esse vel quam",
}
_LATIN = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]{4,}")
# A lone Hebrew glyph *inside* a broken Latin token, never a Hebrew word.
_INTRUSION = re.compile(r"[A-Za-z]{3,}[א-ת][A-Za-z]{3,}[\u200e\u200f]?")


def _language(text):
    words = set(re.findall("[a-zà-öø-ÿ]+", text.lower()))
    (score, lang), (next_score, _), *_ = sorted(
        ((len(words.intersection(cues.split())), lang) for lang, cues in _CUES.items()), reverse=True)
    return lang if score >= 4 and score >= next_score + 2 else None


def _reader(doc, lang):
    key = ("stock_language", lang)
    if key not in doc._ocr_engines:
        try:
            engine = Tesseract.find(doc._ocr_settings["cmd"], lang=lang, psm=7)
        except OcrUnavailable:
            engine = None
        if engine is not None:
            doc.components[f"tesseract:foreign:{lang}.traineddata"] = f"sha256:{engine.models[lang]}"
        doc._ocr_engines[key] = engine
    return doc._ocr_engines[key]


def _weak(line):
    if not line._words or not line.bbox or len(line.text) > 300 or line.text != " ".join(w for w, _ in line._words):
        return []
    if len(line._words) < 3 or len(re.findall("[A-Za-z]{2,}", line.text)) < 3:
        return []
    if any(re.search("[\u0590-\u05ff]", w) and not (c < 20 and _INTRUSION.fullmatch(w)) for w, c in line._words):
        return []
    return [i for i, (w, c) in enumerate(line._words) if (c < 70 and _LATIN.fullmatch(w) and not w.isupper())
            or (c < 20 and _INTRUSION.fullmatch(w))]


def _confirmed(words, i, pair):
    if any(len(r.lines) != 1 or len(r.lines[0].words) != len(words) for r in pair):
        return None
    a, b = (r.lines[0].words for r in pair)
    x, c = words[i]
    y = a[i].text
    # Short words can turn into other real words. Keep a matching neighbour as a position check.
    if (len(y) < 5 or y == x or y != b[i].text or not _LATIN.fullmatch(y) or min(a[i].confidence, b[i].confidence) < 90
            or a[i].confidence < max(92, c + 25) or x[0].isupper() != y[0].isupper()
            or y.isupper() or SequenceMatcher(None, x, y).ratio() < 0.7):
        return None
    # A worn final vowel can look like another vowel at both scales.
    # Agreement alone cannot settle that spelling. Accent repairs still qualify.
    if x[:-1] == y[:-1] and x[-1].lower() in "aeiou" and y[-1].lower() in "aeiou":
        return None
    if not any(0 <= j < len(words) and words[j][0].isalpha() and words[j][0] == a[j].text == b[j].text
               for j in (i - 1, i + 1)):
        return None
    return y, a[i].confidence


def _read(reader, image, scale, group):
    from PIL import Image

    crops = []
    for _, line, _ in group:
        x, y, right, bottom = (round(v * scale) for v in line.bbox)
        box = max(0, x - 4), max(0, y - 4), min(image.width, right + 4), min(image.height, bottom + 4)
        if box[2] <= box[0] or box[3] <= box[1] or (box[2] - box[0]) * (box[3] - box[1]) > 1_000_000:
            return []
        crop = image.crop(box).convert("L")
        crops.extend((crop, crop.resize(tuple(round(n * .8) for n in crop.size), Image.Resampling.LANCZOS)))
    try:
        results = reader.recognize_line_batch(crops, round(scale * 72))
    except OcrUnavailable:
        reader.failures += 1
        return []
    if len(results) != len(crops):
        return []
    return list(zip(results[::2], results[1::2]))


def review(doc, record, blocks, render):
    """Keep word slots and line order. Never replace a Hebrew word or reflow the line."""
    lines = [(b, l) for b in blocks if b.source == "ocr" and b.kind == "text" and b.lines
             and b.text == "\n".join(l.text for l in b.lines) for l in b.lines]
    candidates = [(b, l, weak) for b, l in lines if (weak := _weak(l))]
    if not candidates:
        return
    lang = _language(" ".join(l.text for _, l in lines))
    groups = defaultdict(list)
    remaining = 16  # Bound additional OCR, even in a badly damaged book.
    for block, line, weak in candidates:
        chosen = _language(line.text) or lang
        if chosen and remaining:
            groups[chosen].append((block, line, weak))
            remaining -= 1
        elif not chosen:
            _apply(doc, record, block, line, weak, None)
    rendered = None
    for chosen, group in groups.items():
        if time_up(doc):
            return
        reviewer = _reader(doc, chosen)
        if reviewer is not None:
            rendered = rendered or render()
            pairs = _read(reviewer, *rendered, group)
            if not pairs:
                pairs = [None] * len(group)
        else:
            pairs = [None] * len(group)
        for (block, line, weak), pair in zip(group, pairs, strict=True):
            _apply(doc, record, block, line, weak, pair)


def _apply(doc, record, block, line, weak, pair):
    words = list(line._words)
    for i in weak:
        original = words[i][0]
        replacement = _confirmed(line._words, i, pair) if pair else None
        if replacement:
            flag = "ocr_foreign_word"
        elif _INTRUSION.fullmatch(original):
            flag = "ocr_foreign_unread"
            replacement = ("[…]", 0.0)
            doc.unread.append(Unread(scope="line", reason=flag, page=record.index, bbox=list(line.bbox),
                                     detail="A word in another script could not be read reliably. Check the original line."))
        else:
            continue
        words[i] = replacement
        record.coverage["chars_ocr"] += len(replacement[0]) - len(original)
        record.signals[flag] = record.signals.get(flag, 0) + 1
        for obj in (line, block, record):
            if flag not in obj.flags:
                obj.flags.append(flag)
    if tuple(words) != tuple(line._words):
        line._words = tuple(words)
        line.text = " ".join(w for w, _ in words)
        block.text = "\n".join(l.text for l in block.lines)
