"""Keep the polarity of numeric fields grounded in the two OCR readings."""
from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher
from typing import NamedTuple

_SIGNS = "+-−±"
_MARK = re.compile(f"[{re.escape(_SIGNS)}]+")
_MARKS = rf"{_MARK.pattern}(?:\s+{_MARK.pattern})*"
_NUMBER = re.compile(r"[.,]?\d+(?:[.,:/]\d+|\s+\.\d+|\.\s+\d+|,\s+\d{3}(?!\d))*")
_CURRENCY = "₪$€£"
_PRE = re.compile(rf"({_MARKS})\s*[{_CURRENCY}]?\s*$")
# A minus in a unit is not a polarity. Units can contain letters, slashes and degree signs.
_UNIT = rf"(?:°\s*|[%‰{_CURRENCY}*\"'])*[^\W\d_]*(?:\s*/\s*[^\W\d_]+)*"
_ATTACHED_UNIT = re.compile(_UNIT)
_POST = re.compile(rf"(?:{_UNIT}\s*|\s+{_UNIT}\s*)({_MARKS})")
_CONTROLS = str.maketrans(dict.fromkeys("\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069", " "))
_MINUS = str.maketrans({"−": "-"})
_OFFSET = re.compile(r"\b(?:UTC|GMT)$")
_PHONE = re.compile(r"(?<![\w+])(?:0\d{1,2}-\d{6,8}|\+\d{1,3}-\d{1,4}-\d{5,8}|\+\d{1,3}(?: \d{1,4}){2,4})(?!\d)")
_DATE = re.compile(r"\d{1,2}([./])\d{1,2}\1\d{2,4}")
_YEAR = re.compile(r"\b(?:ה)?תש[א-ת]*[\"״׳'][א-ת]+\s*[-−–—]*\s*$")
_QUANTITY = re.compile(rf"\s*[+−-]?\s*(?P<value>[.,]?\d+(?:[.,]\d+)*(?:\s*{_UNIT})?)\s*[+−-]?\s*")


class _Field(NamedTuple):
    key: str
    start: int
    end: int
    marks: tuple[tuple[int, int], ...]
    label: str
    signs: frozenset[str]
    separators: tuple[bool, bool]
    protected: bool
    joined: bool


def _before(text: str, at: int) -> tuple[int, int] | None:
    mark = _PRE.search(text, 0, at)
    if not mark:
        return None
    start, end = mark.span(1)
    left = text[:start].rstrip()
    if start and text[start - 1].isdigit():
        # 5-9, or 5--9 (one delimiter followed by an actual sign).
        if end - start == 1:
            return None
        start += 1
    elif left[-1:].isdigit() and text[end:at].isspace() and "±" not in text[start:end]:
        return None  # a spaced operator or separator between two values
    return start, end


def _after(text: str, at: int) -> tuple[int, int] | None:
    mark = _POST.match(text, at)
    if not mark:
        return None
    start, end = mark.span(1)
    right = text[end:]
    if (right[:1].isalnum() or re.match(rf"\s*[{_CURRENCY}]?\s*[.,]?\d", right)
            or text[start:end] == "-" and right[:1] in {"–", "—"}):
        return None  # the sign belongs to the next field or separates the two
    return start, end


def _fields(text: str) -> list[_Field]:
    view = text.translate(_CONTROLS)
    phone = [match.span() for match in _PHONE.finditer(view)]
    fields = []
    for number in _NUMBER.finditer(view):
        start, end = number.span()
        prefix, suffix = _before(view, start), _after(view, end)
        marks = tuple(mark for mark in (prefix, suffix) if mark)
        first = prefix[0] if prefix else start
        last = suffix[1] if suffix else _ATTACHED_UNIT.match(view, end).end()
        protected = any(a <= start < b for a, b in phone) or bool(_DATE.fullmatch(number[0])) or bool(_YEAR.search(view[:start]))
        joined = view[first - 1:first].isalpha() and not _OFFSET.search(view[:first])
        signs = frozenset(c for a, b in marks for c in view[a:b].translate(_MINUS) if c in _SIGNS)
        before = view[:first].rstrip()[-1:]
        after = view[last:].lstrip()[:1]
        separators = before in {"–", "—"}, after in {"–", "—"}
        fields.append(_Field(re.sub(r"\D", "", number[0]), start, end, marks, text[first:last], signs, separators, protected, joined))
    return fields


def _onto(source: list[_Field], output: list[_Field]) -> dict[int, _Field]:
    """Join the same values in order. A run of equal length can disagree about digits too."""
    left, right = [f.key for f in source], [f.key for f in output]
    lcounts, rcounts = Counter(left), Counter(right)
    unique = {field.key: i for i, field in enumerate(source) if lcounts[field.key] == rcounts[field.key] == 1}
    known = {i: source[unique[key]] for i, key in enumerate(right) if key in unique}
    matched = set(unique.values())
    for kind, a, b, c, d in SequenceMatcher(None, left, right, autojunk=False).get_opcodes():
        if kind == "equal" or kind == "replace" and b - a == d - c:
            known.update((j, source[i]) for i, j in zip(range(a, b), range(c, d)) if j not in known and i not in matched)
    return known


def _signs(field: _Field | None, other: _Field | None) -> frozenset[str]:
    if not field or field.protected:
        return frozenset()
    if field.joined and not (other and field.key == other.key and field.signs and other.signs and field.signs != other.signs):
        return frozenset()  # a hyphen in an identifier or after a prefix is not usually a sign
    if field.signs == {"-"} and other and "−" not in field.label:
        prefix = any(end <= field.start for _, end in field.marks)
        suffix = any(start >= field.end for start, _ in field.marks)
        if (prefix, suffix) == other.separators and not any(a and b for a, b in zip(field.separators, other.separators, strict=True)):
            return frozenset()  # an ASCII dash where the other reader saw a typographic separator
    return field.signs


def reconcile(first: str, second: str, settled: str) -> tuple[str, tuple[str, str]]:
    """Return a line and evidence of polarity differences, in the order of the output fields.

    A lone sign can stay. Opposite signs give an unsigned magnitude and evidence of both readings.
    Existing typography and digit repairs survive wherever they agree with that decision.
    """
    if not (_MARK.search(first) or _MARK.search(second)):
        return settled, ("", "")
    output = _fields(settled)
    one, two = (_onto(_fields(text), output) for text in (first, second))
    changes, old, new = [], [], []
    for i, field in enumerate(output):
        if field.protected:
            continue
        a, b = one.get(i), two.get(i)
        signs_a, signs_b = _signs(a, b), _signs(b, a)
        if not (signs_a or signs_b):
            continue
        supported = signs_a & signs_b if signs_a and signs_b else signs_a | signs_b
        if signs_a != signs_b:
            old.append(a.label if a else "")
            new.append(b.label if b else "")
        if field.signs == supported:
            continue
        if field.marks:
            for k, (start, end) in enumerate(field.marks):
                sign = "".join(sorted(supported)) if k == 0 else ""
                if not sign and end < field.start and settled[end:field.start].isspace():
                    end = field.start
                if not sign and field.end < start and settled[field.end:start].isspace():
                    start = field.end
                changes.append((start, end, sign))
        else:
            # Add the sign where the digits already are. Do not rewrite the unit or the line order.
            changes.append((field.start, field.start, "".join(sorted(supported))))
    for start, end, sign in sorted(changes, reverse=True):
        settled = settled[:start] + sign + settled[end:]
    return settled, (" ".join(filter(None, old)), " ".join(filter(None, new)))


def _cross(mask) -> bool:
    """A plus has a central stroke across almost its full width and height."""
    import numpy as np

    height, width = mask.shape
    rows = np.flatnonzero(mask.mean(axis=1) >= .75)
    cols = np.flatnonzero(mask.mean(axis=0) >= .75)
    if not (0.78 <= width / height <= 1.65 and 0 < len(rows) <= .3 * height and 0 < len(cols) <= .3 * width):
        return False
    if not (.33 <= rows.mean() / (height - 1) <= .67 and .33 <= cols.mean() / (width - 1) <= .67):
        return False
    across = mask.copy()
    across[max(0, rows.min() - 1):rows.max() + 2, :] = False
    across[:, max(0, cols.min() - 1):cols.max() + 2] = False
    return across.mean() <= .08


def printed_sign(crop, *, inner=False, verify=False) -> str | None:
    """Read an isolated plus or minus without relying on the OCR scores."""
    import numpy as np

    from heocr.ocr.signs import CONTRAST

    gray = np.asarray(crop.convert("L"))
    height, width = gray.shape
    if height < 10 or not (height <= width <= 12 * height):
        return None
    paper, dark = np.percentile(gray, (90, 2))
    if paper - dark < CONTRAST:
        return None
    mark = _sign_in_ink(gray < (paper + dark) / 2, inner)
    # Faint vertical ink can make a plus look like a minus at one contrast level.
    if mark and verify and mark != _sign_in_ink(gray < dark + (paper - dark) * .67, inner):
        return None
    return mark


def _sign_in_ink(ink, inner: bool) -> str | None:
    import numpy as np

    from heocr.ocr.signs import _parts

    height, width = ink.shape
    boxes = []
    for part in _parts(ink):
        if len(part) < 6:
            continue
        y, x = np.asarray(part).T
        boxes.append((int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1), len(part)))
    boxes.sort()
    if len(boxes) < 2:
        return None
    tall = [i for i, (_, top, _, bottom, _) in enumerate(boxes) if bottom - top >= .43 * height]
    if not tall:
        return None
    found = []
    for i in range(len(boxes)):
        if not inner and tall[0] < i < tall[-1]:
            continue
        x, y, right, bottom, area = boxes[i]
        neighbors = boxes[max(0, i - 1):i] + boxes[i + 1:i + 2]
        w, h = right - x, bottom - y
        # Do not inspect joined glyphs or cropped strokes. A second mark beside the same x-span can be the bar of ±.
        if (not (0 < x < right < width and 0 < y < bottom < height and .16 * height <= w <= height)
                or any(max(near[0] - right, x - near[2]) <= 0 for near in neighbors)
                or tall == [i]):
            continue
        if .32 * height <= h <= .9 * height and _cross(ink[y:bottom, x:right]):
            found.append("+")
        elif h <= .44 * w and area >= .66 * w * h and .34 * height <= (y + bottom) / 2 <= .78 * height:
            found.append("-")
    return found[0] if len(found) == 1 else None


def correct_printed_sign(text: str, crop) -> tuple[str, str | None]:
    """Use a clear glyph only where the text describes one whole quantity."""
    quantity = _QUANTITY.fullmatch(text.translate(_CONTROLS))
    if not quantity or not (sign := printed_sign(crop, verify=True)):
        return text, None
    value = text[slice(*quantity.span("value"))].rstrip()
    current = text.strip()
    if current.startswith(sign) or current.endswith(sign) or sign == "-" and (current.startswith("−") or current.endswith("−")):
        return text, None
    return sign + value, sign


def word_signs(first: str, second: str, text: str, words, crop_word) -> tuple[str, str | None]:
    """Settle signs from the image of a uniquely matched Tesseract word."""
    fields = _fields(text)
    one, two = (_onto(_fields(value), fields) for value in (first, second))
    counts = Counter(field.key for field in fields)
    boxes = {}
    for word, box in words:
        parts = _fields(word)
        if len(parts) == 1 and not parts[0].protected and not parts[0].joined:
            boxes.setdefault(parts[0].key, []).append((word, box, parts[0]))
    edits, signs = [], []
    for i, field in enumerate(fields):
        a, b = one.get(i), two.get(i)
        sa, sb = _signs(a, b), _signs(b, a)
        matched = boxes.get(field.key, ())
        if field.protected or sa == sb or "±" in sa | sb or counts[field.key] != 1 or len(matched) != 1:
            continue
        word, box, word_field = matched[0]
        if not word_field.signs and not _QUANTITY.fullmatch(word.translate(_CONTROLS)):
            continue
        # A word box can contain punctuation and other strokes. For opposite readings,
        # use the edge of its ink unless the sign is preceded by a known alphabetic prefix.
        inner = not (sa and sb) or bool(_OFFSET.search(word[:word_field.start].rstrip(_SIGNS + " ")))
        sign = printed_sign(crop_word(box), inner=inner, verify=bool(sa and sb))
        # A mark in a word box can be a neighboring dash or the remaining stroke
        # of a faint cross. A bare horizontal bar cannot reverse the reading here.
        # A whole isolated quantity has its own tighter image check instead.
        if sign != "+" or field.signs == {sign}:
            continue
        signs.append(sign)
        if field.marks:
            edits.extend((start, end, sign if j == 0 else "") for j, (start, end) in enumerate(field.marks))
        else:
            edits.append((field.start, field.start, sign))
    for start, end, sign in sorted(edits, reverse=True):
        text = text[:start] + sign + text[end:]
    return text, " ".join(signs) or None
