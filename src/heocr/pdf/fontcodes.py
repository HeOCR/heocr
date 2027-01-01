"""Find unreadable alphabets after the document's font repairs, before trusting the layer."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from heocr.pdf.lines import BuiltLine
from heocr.textflags import is_private_use

# Several words with enough different glyphs to rule out repeated bullets or rules.
MIN_CODES = 12
MIN_DISTINCT = 5
CODE_SHARE = 0.60
# Printable punctuation is weaker evidence than private codes. Require a varied, nearly
# pure alphabet in several runs, with ordinary non-ASCII signs mixed into the punctuation.
MIN_SIGNS = 24
MIN_SIGN_TYPES = 10
SIGN_SHARE = 0.90
# Some PDFs paint words as separate bitmaps. A short opaque folio alone cannot cover
# several rows of word-sized images. Do not apply this exception to a logo or two.
MIN_WORDS_PER_ROW = 4
MIN_IMAGE_ROWS = 3
_SPECIAL = re.compile(
    r"wingdings|webdings|dingbat|symbol|math|music|bravura|maestro|opus|barcode|code.?128|code.?39|"
    r"braille|smtx|cmsy|cmex|stmary|fontawesome|icon|phonetic", re.I,
)


def _word_images(boxes) -> bool:
    rows = Counter()
    for x, y, right, bottom in boxes:
        height = bottom - y
        if 5 <= height <= 25 and right - x >= height:
            # A single bitmap may cover most of the row rather than a single word.
            rows[round(y / 4)] += MIN_WORDS_PER_ROW if right - x >= 12 * height else 1
    return sum(count >= MIN_WORDS_PER_ROW for count in rows.values()) >= MIN_IMAGE_ROWS


def _sign_alphabet(chars: str, total: int) -> bool:
    # Avoid treating legitimate Unicode alphabets and notation (including Braille,
    # music, emoji, mathematical operators and dingbats) as unencoded prose.
    signs = [c for c in chars if ord(c) < 0x2100 and unicodedata.category(c) in {"Po", "So", "Sc", "Sk"}]
    return (len(signs) >= max(MIN_SIGNS, SIGN_SHARE * total) and len(set(signs)) >= MIN_SIGN_TYPES
            and sum(ord(c) >= 128 for c in signs) >= MIN_CODES and len(chars.split()) >= 3)


def unreadable_codes(chars: str, lines: list[BuiltLine], signals: dict, symbols: set[str], boxes) -> tuple[bool, list[BuiltLine]]:
    """Return whole-page failure or the isolated private-code lines beside good native text."""
    total = signals["chars"]
    private = signals["private_use_chars"]
    if not private and (total < MIN_SIGNS or signals["hebrew_letters"] + signals["latin_letters"] > total * (1 - SIGN_SHARE)):
        return False, []
    if private < MIN_CODES:
        if any(_SPECIAL.search(name) for name in signals["fonts"]):
            return False, []
        if 0 < private == total and not symbols and len(boxes) >= MIN_IMAGE_ROWS * MIN_WORDS_PER_ROW:
            return _word_images(boxes), []
        return total >= MIN_SIGNS and _sign_alphabet(chars, total), []

    codes = [c for c in chars if is_private_use(c) and c not in symbols]
    if len(codes) < MIN_CODES or len(set(codes)) < MIN_DISTINCT:
        return False, []
    if any(_SPECIAL.search(a.font) for line in lines for a in line.atoms if a.font and is_private_use(a.text[0])):
        return False, []
    whole = len(codes) >= CODE_SHARE * total
    if not signals["invisible_share"] and total - len(codes) >= MIN_CODES:
        # Cropping a whole line is safe only if it contains no usable text, and
        # there is independent native prose to keep. Do not OCR a mixed word.
        bad = [line for line in lines if _private_line(line, symbols)]
        if bad and any(sum(c.isalpha() for c in line.text) >= MIN_CODES for line in lines):
            isolated = sum(sum(is_private_use(c) for c in line.text) for line in bad)
            if isolated == len(codes):
                return False, bad
    return whole, []


def _private_line(line: BuiltLine, symbols: set[str]) -> bool:
    ink = [a.text[0] for a in line.atoms if not a.is_space]
    return (len(ink) >= MIN_CODES and len(set(ink)) >= MIN_DISTINCT
            and all(is_private_use(c) and c not in symbols for c in ink))
