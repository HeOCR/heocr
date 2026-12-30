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
# The high-bit duplicates of space, punctuation and digits in Mac Hebrew.
# Their positions differ from Windows points. Require the characteristic
# punctuation repertoire as well as the independently checked alphabet.
MAC_SYMBOLS = dict(zip(bytes(range(0xA0, 0xC0)).decode("mac_roman"), " !\"#$%₪')(*+,-./0123456789:;<=>?"))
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
    for name, mapping in MAPPINGS.items():
        hits = sum(counts[c] for c in mapping)
        if hits < _MIN_CODES or len(counts.keys() & mapping.keys()) < _MIN_DISTINCT:
            continue
        # Mac Hebrew spaces, digits and dotted leaders can outnumber the
        # letters. Some look like DOS letters under a different encoding.
        other = sum(n for c, n in counts.items() if c not in mapping and (c.isalpha() or c in CODES)
                    and not (name == "hebrew/mac_roman" and c in MAC_SYMBOLS))
        if hits < _MIN_SHARE * (hits + other):
            continue
        runs = re.findall("[{}]+".format(re.escape("".join(mapping))), text)
        if any(len(w) >= 4 for w in runs) and sum(len(w) for w in runs if len(w) >= 2) >= hits * _MIN_SHARE:
            return name
    return None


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
