"""Recover a split final word in a Hebrew heading from repetitions on the same page."""

from collections import Counter
import re

from heocr import repairs


_HEBREW = re.compile("[א-ת]{2,}")


def _completion(heading, witnesses):
    words = heading.words
    if len(words) < 4 or not all(_HEBREW.fullmatch(w.text) for w in words):
        return None
    right, left = words[-2:]
    if (min(w.confidence for w in words[:-2]) < 50
            or not all(0 <= w.confidence <= 20 for w in (right, left))):
        return None
    gap = right.bbox[0] - left.bbox[2]
    overlap = min(right.bbox[3], left.bbox[3]) - max(right.bbox[1], left.bbox[1])
    if overlap <= 0 or not 0 <= gap <= .5 * overlap:
        return None

    # A competing completion vetoes the edit, even if only one reader saw it.
    prefix = [w.text for w in words[:-2]]
    n = len(prefix)
    choices = set()
    spans = []
    for line, source in witnesses:
        if source.bbox[1] <= heading.bbox[3]:
            continue
        tokens = line.text.split(maxsplit=n + 1)
        anchors = source.words[:n + 1]
        layout = [w.text for w in anchors]
        for reading in (tokens, layout):
            if len(reading) > n and reading[:n] == prefix:
                choices.add(reading[n])
        if (len(anchors) == n + 1 and layout[:n] == prefix and layout == tokens[:n + 1]
                and all(w.confidence >= 90 and not w.inserted and not w.unconfirmed for w in anchors)):
            spans.append((source.bbox[1], source.bbox[3]))
    if len(choices) != 1 or len(spans) < 2:
        return None
    if min(end for _, end in spans) >= max(start for start, _ in spans):
        return None  # Duplicate boxes cannot corroborate each other.

    word = choices.pop()
    joined = right.text + left.text
    # Keep the outer letters and at least one complete fragment. The
    # other may be damaged, but never add or drop a letter position.
    if (not _HEBREW.fullmatch(word) or len(word) != len(joined)
            or word[0] != joined[0] or word[-1] != joined[-1]
            or not (word.startswith(right.text) or word.endswith(left.text))):
        return None
    differences = sum(a != b for a, b in zip(word, joined))
    if differences <= 3 and differences <= .4 * len(word):
        return word
    return None


def review(blocks, sources, page_height):
    """Use only existing readings. The non-space character count stays unchanged."""
    targets = [b for b in blocks if "crnn_low_confidence" in b.flags and len(b.lines or ()) == 1
               and (b.ocr or {}).get("engine") == "tesseract" and not b.checks]
    if not targets:
        return 0
    # In a mixed block the line reader can leave individual lines to
    # Tesseract. Counting those lines would use the same reading twice.
    mixed = {"crnn_low_confidence_lines", "crnn_characters_missing", "crnn_empty_line"}
    witnesses = []
    for block in blocks:
        if (block.ocr or {}).get("engine") != "crnn" or mixed.intersection(block.flags):
            continue
        for line in block.lines or ():
            source = sources.get(id(line))
            if source and source.words and not line._inserted:
                witnesses.append((line, source))
    changed = 0
    for block in targets:
        line, = block.lines
        source = sources.get(id(line))
        if (not source or not source.words or source.bbox[3] > .2 * page_height
                or line._inserted or line._scan_verified or line.number_boxes or line.words
                or any(w.unconfirmed or w.inserted for w in source.words)
                or line.text != " ".join(w.text for w in source.words)):
            continue
        word = _completion(source, witnesses)
        if word:
            before = " ".join(w.text for w in source.words[-2:])
            block.text = line.text = line.text[:-len(before)] + word
            block.repairs.extend(repairs.record(repairs.OCR_REPEATED_HEADING, Counter({(before, word): 1})))
            changed += 1
    return changed
