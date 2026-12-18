"""Check narrow-letter confusions in a small Hebrew heading against its own type."""

from collections import Counter
import re

from heocr import repairs
from heocr.ocr.boundary_punctuation import MAX_WORD_HEIGHT


_WIDER = {"ו": "ר", "נ": "כ"}
_MIXED = {"crnn_low_confidence_lines", "crnn_characters_missing", "crnn_empty_line"}


def _glyphs(gray, word):
    """Project an isolated word into RTL letter boxes, abstaining on touching ink."""
    x, y, right, bottom = map(round, word.bbox)
    h = bottom - y
    if not (12 <= h <= MAX_WORD_HEIGHT and 0 < right - x <= 2 * h * len(word.text)
            and 0 <= x < right <= gray.width and 0 <= y < bottom <= gray.height):
        return None
    crop = gray.crop((x, y, right, bottom))
    dark, paper = crop.getextrema()
    if paper - dark < 90:
        return None
    ink = crop.point(lambda v: 255 if v < dark + .6 * (paper - dark) else 0)
    runs = list(re.finditer(b"\x01+", bytes(ink.getprojection()[0])))
    if len(runs) != len(word.text):
        return None
    result = []
    for run in reversed(runs):
        letter = ink.crop((run.start(), 0, run.end(), h))
        result.append(letter.crop(letter.getbbox()))
    return result


def _broad_arm(letter, target):
    """Both letters have an overhanging roof. Only kaf has a matching foot."""
    w, h = letter.size
    if h < 10 or not .4 * h <= w <= 1.2 * h:
        return False
    top, middle, foot = (letter.crop((0, a, w, b)).getbbox()
                         for a, b in ((0, h // 3), (h // 3, h - h // 3), (h - h // 3, h)))
    if not top or not middle or not foot or min(top[2], middle[2], foot[2]) < .7 * w:
        return False
    if top[0] > .15 * w or middle[0] - top[0] < .25 * w:
        return False
    return foot[0] <= .15 * w if target == "כ" else foot[0] >= .25 * w


def _confirmed(gray, words, replacement):
    # Compare widths with unchanged instances of the same narrow letter in
    # the heading. A larger body font cannot supply this measurement.
    controls, disputed = {}, []
    for word, wanted in zip(words, replacement, strict=True):
        if not any(c in _WIDER for c in word.text):
            continue
        glyphs = _glyphs(gray, word)
        if not glyphs:
            return False
        for before, after, glyph in zip(word.text, wanted, glyphs, strict=True):
            if before not in _WIDER:
                continue
            if before == after:
                controls.setdefault(before, []).append(glyph)
            else:
                disputed.append((before, after, glyph))
    for before, after, glyph in disputed:
        peers = [p.width for p in controls.get(before, ()) if .8 * glyph.height <= p.height <= 1.2 * glyph.height]
        if not peers or glyph.width < 1.3 * max(peers) or not _broad_arm(glyph, after):
            return False
    return bool(disputed)


def _repeat(blocks, sources, heading):
    """Find an unambiguous repetition, allowing a wrap inside the same paragraph."""
    tokens = tuple(w.text for w in heading.words)
    n = len(tokens)
    choices, confirmed = set(), set()
    for block in blocks:
        if (block.ocr or {}).get("engine") != "crnn" or _MIXED.intersection(block.flags):
            continue
        previous, last = [], None
        for line in block.lines or ():
            source = sources.get(id(line))
            reading = line.text.split()
            if (not source or line._inserted or source.bbox[1] <= heading.bbox[3]
                    or len(source.words) != len(reading)):
                previous = []
                continue
            if previous and not 0 < source.bbox[1] - last[1] <= 3 * (last[3] - last[1]):
                previous = []
            last = source.bbox
            current = list(zip(reading, source.words, strict=True))
            pairs = previous + current
            for i in range(len(pairs) - n + 1):
                if pairs[i][0] != tokens[0] and pairs[i][1].text != tokens[0]:
                    continue
                read, words = zip(*pairs[i:i + n])
                page = tuple(w.text for w in words)
                for candidate in (read, page):
                    if candidate[:2] == tokens[:2] and all(len(x) == len(y) for x, y in zip(tokens, candidate)):
                        choices.add(candidate)
                if (read == page and read in choices
                        and all(w.confidence >= 90 and not w.inserted and not w.unconfirmed
                                and w.bbox[3] - w.bbox[1] > heading.bbox[3] - heading.bbox[1] for w in words)):
                    confirmed.add(read)
            previous = current[-(n - 1):]
    if len(choices) != 1 or choices != confirmed:
        return None
    candidate = choices.pop()
    if candidate != tokens and all(a == b or _WIDER.get(a) == b
                                   for a, b in zip(" ".join(tokens), " ".join(candidate))):
        return candidate
    return None


def review(gray, blocks, sources):
    """Only reconsider the opening line. Keep every word and letter position."""
    if not blocks:
        return 0
    block = blocks[0]
    if (block.kind != "text" or (block.ocr or {}).get("engine") != "crnn" or len(block.lines or ()) != 1
            or block.checks or _MIXED.intersection(block.flags)):
        return 0
    line, = block.lines
    heading = sources.get(id(line))
    if (not heading or not 3 <= len(heading.words) <= 6 or heading.bbox[3] > .2 * gray.height
            or line._inserted or line._scan_verified or line.number_boxes or line.words
            or line.text != block.text or line.text != " ".join(w.text for w in heading.words)
            or any(w.inserted or w.unconfirmed or not re.fullmatch("[א-ת]{2,32}", w.text) for w in heading.words)):
        return 0
    wanted = _repeat(blocks[1:], sources, heading)
    if not wanted or not _confirmed(gray, heading.words, wanted):
        return 0
    text = " ".join(wanted)
    changes = Counter((a, b) for a, b in zip(line.text, text) if a != b)
    block.text = line.text = text
    block.repairs.extend(repairs.record(repairs.OCR_HEADING_LETTERS, changes))
    return 1
