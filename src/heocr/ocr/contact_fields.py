"""Resolve contact separators on modern Hebrew scans using positioned page words."""

from collections import Counter
import re

from heocr import repairs


_LOCAL = r"[A-Za-z0-9_+-]+(?:\.[A-Za-z0-9_+-]+)*"
_HOST = r"(?:[A-Za-z0-9][A-Za-z0-9-]*\.)+[A-Za-z]{2,}"
_EMAIL = re.compile(rf"({_LOCAL})@({_HOST})")
_SPLIT = re.compile(rf"(?<!\S)({_LOCAL})\( ({_HOST})(?=[.,;:]?(?:\s|$))")


def _same_host(first, second):
    """Tolerate one extra letter inside a subdomain, without copying its spelling."""
    if first == second:
        return True
    a, b = first.split("."), second.split(".")
    if len(a) != len(b) or a[0] != b[0] or a[-1] != b[-1]:
        return False
    differences = [(x, y) for x, y in zip(a, b) if x != y]
    if len(differences) != 1:
        return False
    x, y = differences[0]
    return (x.isascii() and y.isascii() and x.isalpha() and y.isalpha()
            and len(y) == len(x) + 1 and len(y) <= 63
            and any(y[:i] + y[i + 1:] == x for i in range(len(y))))


def _supported(words, left, right, *, divider):
    # Compare physical neighbours, independent of the page engine's bidi ordering.
    ordered = sorted(words, key=lambda word: word.bbox[0])
    tokens = [word.text.strip("\u200e\u200f") for word in ordered]
    if tokens.count(left) != 1:
        return False
    i = tokens.index(left)
    if i + 2 >= len(tokens):
        return False
    mark, other = tokens[i + 1:i + 3]
    if divider:
        if mark != "|" or other != right:
            return False
    elif mark not in ("@", "@&") or not _same_host(right, other):
        return False
    span = ordered[i:i + 3]
    if tokens.count(other) != 1 or any(w.inserted or w.unconfirmed for w in span):
        return False
    a, bar, b = (word.bbox for word in span)
    height = min(box[3] - box[1] for box in (a, bar, b))
    overlap = min(a[3], bar[3], b[3]) - max(a[1], bar[1], b[1])
    return (height > 0 and overlap >= height / 2
            and 0 < bar[2] - bar[0] <= (height / 3 if divider else height)
            and 0 <= bar[0] - a[2] <= height and 0 <= b[0] - bar[2] <= height)


def _repair(text, words):
    if "( " not in text and not ("@" in text and " | " in text):
        return None
    if not re.search("[א-ת]{2}", text):
        return None
    # A vertical rule separates RTL fields, even though both values read LTR.
    if text.count("|") == 1 and text.count("@") == 1:
        before, _, after = text.partition(" | ")
        if before and after:
            left, right = before.split(" ")[-1], after.split(" ")[0]
            for mail, web in ((left, right), (right, left)):
                match = _EMAIL.fullmatch(mail)
                if (match and web == "www." + match[2] and text.count(web) == 1
                        and _supported(words, left, right, divider=True)):
                    return len(before) - len(left), len(before) + 3 + len(right), right + " | " + left
    # Only join an unclosed address. Keep the line reader's local part and host.
    if text.count("(") == 1 and ")" not in text and (match := _SPLIT.search(text)):
        if _supported(words, match[1], match[2], divider=False):
            return match.end(1), match.start(2), "@"
    return None


def review(blocks, sources):
    """Both edits preserve the non-space character count."""
    changed = 0
    for block in blocks:
        if (block.ocr or {}).get("engine") != "crnn":
            continue
        counts = Counter()
        for line in block.lines or ():
            source = sources.get(id(line))
            if source is None or line._inserted:
                continue
            edit = _repair(line.text, source.words)
            if not edit:
                continue
            start, end, replacement = edit
            if any(box["start"] < end and box["end"] > start for box in line.number_boxes or ()):
                continue
            counts[line.text[start:end], replacement] += 1
            line.text = line.text[:start] + replacement + line.text[end:]
            line._align_words()
            delta = len(replacement) - (end - start)
            if delta and line.number_boxes:
                line.number_boxes = [
                    {**box, "start": box["start"] + delta, "end": box["end"] + delta}
                    if box["start"] >= end else box for box in line.number_boxes
                ]
            changed += 1
        if counts:
            block.text = "\n".join(line.text for line in block.lines)
            block.repairs.extend(repairs.record(repairs.OCR_CONTACT_FIELDS, counts))
    return changed


_PAIR = re.compile(rf"(?<!\S)www\.({_HOST}) \| ({_LOCAL}@\1) ([A-Za-z]) ([א-ת]{{2,}})(?!\S)")
_ADDRESS = re.compile(rf"www ({_HOST})\u200f")


def _divider(text, words, gray):
    """Require a second physical field boundary, not just a letter beside an address."""
    match = _PAIR.search(text)
    if not match:
        return None
    host, mail, letter, hebrew = match.groups()
    if letter in "Il":  # A single upright stroke may be the actual glyph.
        return None
    if not (_supported(words, mail, "www." + host, divider=True)
            and _supported(words, hebrew, mail, divider=True)):
        return None
    ordered = sorted(words, key=lambda word: word.bbox[0])
    index = next(i for i, w in enumerate(ordered) if w.text.strip("\u200e\u200f") == mail)
    bar = ordered[index - 1]
    x, y, right, bottom = map(round, bar.bbox)
    height = bottom - y
    if bar.confidence < 85 or not 10 <= height <= 160:
        return None
    # Include both margins so a letter with a projecting arm cannot pass as a rule.
    pad = round(height / 4)
    mask = _ink(gray.crop((x - pad, y, right + pad, bottom)))
    box = mask.getbbox()
    if not box or box[2] - box[0] > height / 5 or box[0] >= right - x + pad or box[2] <= pad:
        return None
    for col in range(box[0], box[2]):
        if mask.crop((col, 0, col + 1, height)).histogram()[255] >= .9 * height:
            return match.span(3)
    return None


def _ink(crop):
    from heocr.ocr.regions import INK_LEVEL

    return crop.point(lambda pixel: 255 if pixel < INK_LEVEL else 0)


def _two_stops(crop, left, right):
    """A low dot in the word gap and a separate, matching stop at the RTL end."""
    mask = _ink(crop)
    height = mask.height
    runs = re.finditer(b"\x01+", bytes(mask.getprojection()[0]))
    first, body = next(runs, None), next(runs, None)
    if not body or body.start() - first.end() < height / 5 or body.end() > left:
        return False
    stop = mask.crop((0, 0, first.end(), height)).getbbox()
    # A host's first letter can overhang its word box. Require an isolated
    # band strictly inside the gap, separated from the host on the right.
    band = next((run for run in runs if run.end() > left), None)
    if not band or not left < band.start() < band.end() < right:
        return False
    dot = mask.crop((band.start(), 0, band.end(), height)).getbbox()
    for x, y, r, b in (stop, dot):
        if not (2 <= r - x <= height / 5 and 2 <= b - y <= height / 5 and y >= height / 2):
            return False
    return abs(stop[3] - dot[3]) <= height / 10 and abs((stop[2] - stop[0]) - (dot[2] - dot[0])) <= height / 12


def _address_crop(gray, source, text):
    words = sorted(source.words, key=lambda word: word.bbox[0])
    if [w.text for w in words] != text.split() or any(w.inserted or w.unconfirmed for w in words):
        return None
    x, y, r, b = map(round, source.bbox)
    left, right = round(words[0].bbox[2]) - x, round(words[1].bbox[0]) - x
    if not (12 <= b - y <= 160 and 0 < left < right < r - x <= 2048):
        return None
    crop = gray.crop((x, y, r, b))
    return crop if _two_stops(crop, left, right) else None


def _confirmed(engine, crop, dpi, url):
    from PIL import ImageOps
    from heocr.ocr.tesseract import OcrUnavailable

    try:
        batch = engine.recognize_batch([ImageOps.expand(crop, 15, fill=255)], dpi, psm=8)
    except OcrUnavailable:
        return False
    if len(batch) != 1 or len(batch[0].lines) != 1:
        return False
    vote = batch[0].lines[0].words
    return (len(vote) == 1 and vote[0].text == "." + url and vote[0].confidence >= 50
            and not vote[0].inserted and not vote[0].unconfirmed)


def review_separators(doc, engine, blocks, sources, gray, dpi):
    """Check a disputed rule or a split URL. Spend at most one word reread per page."""
    from heocr.contract import time_up

    changed = added = 0
    can_probe = hasattr(engine, "recognize_batch")
    for block in blocks:
        if (block.ocr or {}).get("engine") != "crnn" or not re.search("[א-ת]{2}", block.text):
            continue
        counts = Counter()
        for line in block.lines or ():
            source = sources.get(id(line))
            if (not source or line.direction != "rtl" or line._inserted
                    or (line.words and line._word_source is None)):
                continue
            text = line.text
            if " | " in text and (span := _divider(text, source.words, gray)):
                start, end = span
                if any(b["start"] < end and b["end"] > start for b in line.number_boxes or ()):
                    continue
                line.text = text[:start] + "|" + text[end:]
                counts[text[start:end], "|"] += 1
            elif can_probe and not line.number_boxes and (match := _ADDRESS.fullmatch(text)):
                crop = _address_crop(gray, source, text)
                if crop is None or time_up(doc):
                    continue
                can_probe = False
                url = "www." + match[1]
                if not _confirmed(engine, crop, dpi, url):
                    continue
                # The leading stop in the physical LTR crop ends the Hebrew sentence.
                line.text = url + " ."
                counts[text, line.text] += 1
                added += 1
            else:
                continue
            line._align_words()
            changed += 1
        if counts:
            block.text = "\n".join(line.text for line in block.lines)
            block.repairs.extend(repairs.record(repairs.OCR_CONTACT_SEPARATORS, counts))
    return changed, added
