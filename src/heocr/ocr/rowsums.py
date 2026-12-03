"""What a table's own arithmetic says about its figures: in a price list, a count times a price is the amount.

Where most rows agree with that, a row that does not holds a wrong figure, however sure it was read, and one that does is right.
"""
from __future__ import annotations

import re

_FIGURE = re.compile(r"[₪$€]?(\d{1,3}(?:,\d{3})+|\d{1,7})(\.\d{1,2})?[₪$€]?")
_POINTED = re.compile(r"(?<![\d.,])\d{1,3}\.\d{3}(?![\d.,])")  # 1.048 for 1,048: the thousands' comma read as a point
_AROUND = "‎‏()[]{}|:;"
AGREE = 3  # rows that agree, at least ...
SHARE = 0.5  # ... and this share of the rows with three figures


def figures(text: str) -> list[int | None]:
    """The figures of a row in hundredths, a row's words each on its own; None for a word of digits that is no plain figure."""
    out: list[int | None] = []
    for word in text.split():
        word = word.strip(_AROUND).rstrip(".,")
        if any(ch.isalpha() for ch in word) or not any(ch.isdigit() for ch in word):
            continue
        m = _FIGURE.fullmatch(word)
        out.append(None if m is None else int(m[1].replace(",", "")) * 100 + int(((m[2] or ".0")[1:] + "0")[:2]))
    return out


def _product(row) -> bool:
    """Whether two of three figures, one of them a whole number, make the third."""
    small, middle, large = sorted(row)
    return small > 100 and (small % 100 == 0 or middle % 100 == 0) and abs(small * middle - 100 * large) <= 100


def judge(rows: list[str]) -> dict[int, bool]:
    """For each row of a table that its arithmetic can judge: whether its figures are borne out. Empty when the table has none."""
    pointed = {i for i, row in enumerate(rows) if _POINTED.search(row)}
    read = [figures(_POINTED.sub(lambda m: m[0].replace(".", ","), row)) for row in rows]
    three = [i for i, row in enumerate(read) if len(row) == 3 and None not in row]
    agree = {i for i in three if _product(read[i])} - pointed
    if len(agree) < AGREE or len(agree) < SHARE * len(three):
        return {}
    one = {i for i in three if 100 in read[i] and len(set(read[i])) == 2}  # one piece: its price is its amount
    return {i: i in agree or i in one for i, row in enumerate(read) if len(row) >= 3}
