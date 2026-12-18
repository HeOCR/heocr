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
