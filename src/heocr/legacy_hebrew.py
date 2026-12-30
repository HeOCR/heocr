"""Recognise Hebrew byte ranges exposed through a Western character map.

A range match alone says very little. In particular, a Czech or French word can
contain several of these letters. Look for whole words made out of the range
and reject a font with ordinary Latin spelling. Only a PDF has an independent
witness (the printed glyphs) against which to check a proposed reading.
"""

from __future__ import annotations

import re
from collections import Counter

# Windows-1255, ISO-8859-8 and Mac Hebrew agree on the letters. DOS uses
# different bytes. A missing Windows-1252 character is never a wildcard.
LETTERS = "אבגדהוזחטיךכלםמןנסעףפץצקרשת"
MAPPINGS = {
    f"{source}/{codec}": {c: letter for c, letter in zip(bytes(range(start, start + len(LETTERS))).decode(codec, "replace"), LETTERS)
                          if c != "\ufffd"}
    for source, start, codecs in (("hebrew", 0xE0, ("mac_roman", "latin1")), ("dos862", 0x80, ("cp437", "cp1252", "mac_roman", "latin1")))
    for codec in codecs
}
CODES = frozenset().union(*MAPPINGS.values())
_COMMON = frozenset("של את על עם או אל לא כל גם זה יש אם עד כי בין כך הם אשר היה עוד אחד אין יותר מתוך כבר לפי הוא היא ישראל בית כמו רק אחרי שני שנה שנים היו לפני".split())
_FINAL = frozenset("ךםןףץ")
_MIN_CODES = 12
_MIN_DISTINCT = 6  # A row of repeated bullets or mathematical signs isn't a word.
_MIN_SHARE = 0.80


def suspect(text: str) -> str | None:
    """The dominant byte alphabet, if the original looks unlike Latin prose."""
    if len(text) < _MIN_CODES or text.isascii():
        return None
    counts = Counter(text)
    total = sum(n for c, n in counts.items() if c.isalpha() or c in CODES)
    if total < _MIN_CODES:
        return None
    hits, name = max((sum(counts[c] for c in mapping), name) for name, mapping in MAPPINGS.items())
    if name == "hebrew/mac_roman":
        # A Mac Hebrew word separator looks like a DOS letter in another
        # Western mapping. Count it as spacing in this hypothesis.
        total -= counts["†"]
    if hits < max(_MIN_CODES, _MIN_SHARE * total) or len(counts.keys() & MAPPINGS[name].keys()) < _MIN_DISTINCT:
        return None
    mapping = MAPPINGS[name]
    runs = re.findall("[{}]+".format(re.escape("".join(mapping))), text)
    if not any(len(w) >= 4 for w in runs) or sum(len(w) for w in runs if len(w) >= 2) < hits * _MIN_SHARE:
        return None
    return name


def convincing(words: list[str]) -> bool:
    """Require distinct common words and consistent *logical* final letters."""
    finals = [i == len(w) - 1 for w in words if len(w) > 1 for i, c in enumerate(w) if c in _FINAL]
    return len(_COMMON.intersection(words)) >= 2 and len(finals) >= 3 and sum(finals) >= 0.9 * len(finals)


def suspect_declaration(text: str) -> bool:
    """With no trustworthy picture, flag the declaration and keep the text."""
    for line in text.splitlines():
        if name := suspect(line):
            words = re.findall("[א-ת]+", line.translate(str.maketrans(MAPPINGS[name])))
            if convincing(words) or convincing([w[::-1] for w in words]):
                return True
    return False
