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
_UNIT = rf"[°%‰{_CURRENCY}*\"']*[^\W\d_]*(?:/[^\W\d_]+)*"
_ATTACHED_UNIT = re.compile(_UNIT)
_POST = re.compile(rf"(?:{_UNIT}\s*|\s+{_UNIT}\s*)({_MARKS})")
_CONTROLS = str.maketrans(dict.fromkeys("\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069", " "))
_MINUS = str.maketrans({"−": "-"})
_OFFSET = re.compile(r"\b(?:UTC|GMT)$")


class _Field(NamedTuple):
    key: str
    start: int
    end: int
    marks: tuple[tuple[int, int], ...]
    label: str
    signs: frozenset[str]


def _before(text: str, at: int) -> tuple[int, int] | None:
    mark = _PRE.search(text, 0, at)
    if not mark:
        return None
    start, end = mark.span(1)
    left = text[:start].rstrip()
    if start and text[start - 1].isalnum() and not _OFFSET.search(left):
        # 5-9, item A-42, or 5--9 (one delimiter followed by an actual sign).
        if end - start == 1 or not text[start - 1].isdigit():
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
    if right[:1].isalnum() or re.match(rf"\s*[{_CURRENCY}]?\s*[.,]?\d", right):
        return None  # the sign belongs to the next field or separates the two
    return start, end


def _fields(text: str) -> list[_Field]:
    view = text.translate(_CONTROLS)
    fields = []
    for number in _NUMBER.finditer(view):
        start, end = number.span()
        prefix, suffix = _before(view, start), _after(view, end)
        marks = tuple(mark for mark in (prefix, suffix) if mark)
        first = prefix[0] if prefix else start
        last = suffix[1] if suffix else _ATTACHED_UNIT.match(view, end).end()
        signs = frozenset(c for a, b in marks for c in view[a:b].translate(_MINUS) if c in _SIGNS)
        fields.append(_Field(re.sub(r"\D", "", number[0]), start, end, marks, text[first:last], signs))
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
        a, b = one.get(i), two.get(i)
        signs_a, signs_b = a.signs if a else frozenset(), b.signs if b else frozenset()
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
