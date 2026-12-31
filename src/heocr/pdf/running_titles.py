"""Corroborate the wording of a running title across the leaves of a scan."""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
import re
import unicodedata

from heocr.contract import Line, Page


@dataclass(frozen=True)
class Head:
    page: int
    parts: tuple[Line, ...]
    bottom: float
    centre: float
    height: float
    gap: float  # in line heights


def top(page: Page, lines: list[Line], limit: float) -> Head | None:
    """Take the entire outer row or nothing. OCR may have boxed its parts separately."""
    first = min(lines, key=lambda line: line.bbox[1])
    y = first.bbox[1]
    height = first.bbox[3] - y
    if height <= 0:
        return None
    parts = [line for line in lines if line.bbox[1] < first.bbox[3]]
    if len(parts) > 4 or sum(len(line.text) for line in parts) > 72:
        return None
    parts.sort(key=lambda line: -line.bbox[2])
    if any(a.bbox[0] < b.bbox[2] for a, b in zip(parts, parts[1:])):
        return None
    bottom = max(line.bbox[3] for line in parts)
    if any(line.bbox[3] - line.bbox[1] < .5 * (bottom - y) for line in parts):
        return None
    if bottom > min(limit, .16 * page.height) or bottom - y > .032 * page.height:
        return None
    left, right = parts[-1].bbox[0], parts[0].bbox[2]
    if not 0 < right - left <= .80 * page.width:
        return None
    following = min((line.bbox[1] for line in lines if line.bbox[1] >= first.bbox[3]), default=-1)
    if following < bottom:
        return None
    return Head(page.index, tuple(parts), bottom / page.height, (left + right) / (2 * page.width),
                (bottom - y) / page.height, (following - bottom) / (bottom - y))


# Only ordinary, descending Hebrew numerals. A possible numeral is just
# a token until the same count has witnesses on other leaves.
_VALUES = dict(zip("אבגדהוזחטיכלמנסעפצקרשת", (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 200, 300, 400,
), strict=True))


def _number(word: str) -> int | None:
    if re.fullmatch("[0-9]{1,3}", word):
        return int(word)
    if re.fullmatch("[קרשת]?(?:ט[וז]|[יכלמנסעפצ]?[אבגדהוזחט]?)", word) and word:
        return sum(_VALUES[c] for c in word)
    return None


SECTION_LABELS = {"פרק", "שיעור", "סעיף", "סימן", "תרגיל", "חלק"}


def _keys(text: str) -> Iterator[tuple[str, str, int | None]]:
    # Keep every letter in the comparison. A lost space, vowel or dash
    # need not turn the same printed title into a new one.
    words = re.sub(r"[\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7׳״'\"]", "",
                   unicodedata.normalize("NFD", text)).split()
    words = [w for word in words if (w := word.strip("–—-_.:,()[]"))]
    # Some editions print a leaf number in Hebrew beside the Arabic
    # page number. Only set aside that extra word if both counts agree.
    dual = False
    if len(words) >= 3 and re.fullmatch("[0-9]{1,3}", words[-1]) and not words[-2].isascii():
        leaf = _number(words[-2])
        if leaf and int(words[-1]) in (2 * leaf, 2 * leaf - 1):
            words.pop(-2)
            dual = True
    for edge in (None, 0, -1):
        if not words or (len(words) == 1 and edge == -1):
            continue
        number = None
        kind = ""
        rest = words.copy()
        if edge is not None:
            word = rest.pop(edge)
            number = _number(word)
            kind = "dual" if dual else "digits" if word.isascii() else "hebrew"
            if number is None:
                continue
        key = "".join(rest)
        if not key and kind == "digits" and re.fullmatch(r"[–—_ \-]*[0-9]{1,3}[–—_ \-]*", text.strip()):
            yield "", kind, number
        elif 5 <= len(key) <= 48 and key not in SECTION_LABELS and re.fullmatch("[א-ת]+", key):
            yield key, kind, number


def _alike(a: Head, b: Head) -> bool:
    return (abs(a.bottom - b.bottom) <= .035 and abs(a.centre - b.centre) <= .08
            and .65 <= a.height / b.height <= 1.55)


_Series = dict[tuple[str, int, int], set[int]]
_ByPage = dict[tuple[int, str], list[tuple[Head, str, int]]]


def _variant(h: Head, key: str, kind: str, number: int, step: int, pages: _ByPage) -> bool:
    """A damaged letter on the next recto or verso can support an exact pair.

    It cannot qualify the damaged line itself. A new chapter name might
    also differ in a single letter.
    """
    if len(key) < 9:
        return False
    for delta in (-2, 2):
        for b, other, m in pages.get((h.page + delta, kind), ()):
            if (m == number + step * delta and _alike(h, b) and len(key) == len(other)
                    and sum(x != y for x, y in zip(key, other)) == 1):
                return True
    return False


def _counted(h: Head, number: int, nearby: list[tuple[Head, int]], series: _Series,
             key: str, kind: str, pages: _ByPage) -> bool:
    for step in (1, -1):
        # Folio minus signed leaf index is constant through an uninterrupted run.
        offset = number - step * h.page
        if len(series.get((kind, step, offset), ())) >= 5:
            peers = {b.page for b, m in nearby if m == number + step * (b.page - h.page)}
            if len(peers) >= 2 or (key and any(abs(p - h.page) == 2 for p in peers)):
                return True
            if peers and _variant(h, key, kind, number, step, pages):
                return True
        # A digit can be read incorrectly. Require identical wording and a
        # count established on both sides of this leaf. Never discard a
        # different Hebrew word on the assumption that it is a bad folio.
        if key and kind == "digits":
            votes = defaultdict(set)
            for b, m in nearby:
                votes[m - step * b.page].add(b.page)
            if any(len(v) >= 3 and min(v) < h.page < max(v)
                   and len(series[kind, step, k]) >= 5 for k, v in votes.items()):
                return True
    return False


def repeated(heads: list[Head]) -> Iterator[Head]:
    """Index each side separately. A folio can support a title but cannot replace it."""
    series: _Series = defaultdict(set)
    pages: _ByPage = defaultdict(list)
    by_title = defaultdict(list)
    for h in heads:
        for key, kind, number in _keys(" ".join(line.text for line in h.parts)):
            if len(h.parts) > 1 and (not key or number is None):
                continue
            if not key and (abs(h.centre - .5) > .12 or h.gap < .5):
                continue
            if number is not None:
                pages[h.page, kind].append((h, key, number))
                for step in (1, -1):
                    series[kind, step, number - step * h.page].add(h.page)
            by_title[h.page % 2, key, kind].append((h, number))

    for (_, key, kind), occurrences in by_title.items():
        for i, (h, n) in enumerate(occurrences):
            # Bound the work even for a book that repeats the title throughout.
            nearby = [(b, m) for b, m in occurrences[max(0, i - 8):i + 9]
                      if h.page != b.page and _alike(h, b)]
            if n is None:
                if h.gap >= .75 and len({b.page for b, _ in nearby if b.gap >= .75}) >= 2:
                    yield h
            elif nearby and _counted(h, n, nearby, series, key, kind, pages):
                yield h
