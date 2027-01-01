"""Distinguish a raised note from the digits of a figure in RTL prose."""

import re

UNCERTAIN = "raised_number_uncertain"
# A stop or comma between note and figure can look exactly like a decimal separator.
FIGURE = re.compile(r"[0-9]+(?:[.,][0-9]+)*(?:%[0-9]*)?")
_YEAR = re.compile(r"(?:18|19|20|21)[0-9]{2}")
_AMOUNT = re.compile(r"[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]{2})?|[0-9]+\.[0-9]{2}")
_CURRENCY = ("₪", "$", "€", "£")


def beside_currency(text, start, end):
    """A sign on either side of this figure, possibly across a single space."""
    return (text[max(0, start - 2):start].rstrip().endswith(_CURRENCY)
            or text[end:end + 2].lstrip().startswith(_CURRENCY))


def boundary(text, boxes, *, currency=False):
    """Return (visual break index, sure) or None. Boxes are (top, bottom) in visual order.

    Compare both size and position. Small digits on the baseline, as in a change
    of font, are not notes. A raised suffix on a plain number could be a power
    or the smaller digits of a price. Require a year, percent or amount there.
    """
    digits = [i for i, ch in enumerate(text) if ch.isdecimal()]
    if len(digits) < 2:
        return None
    height = max(boxes[i][1] - boxes[i][0] for i in digits)
    if height <= 0:
        return None
    bottom = max(boxes[i][1] for i in digits)
    raised = []
    sure = True
    for i in digits:
        top, end = boxes[i]
        size = (end - top) / height
        lift = (bottom - end) / height
        center = lift - (1 - size) / 2
        if .35 <= size <= .88 and .14 <= lift <= .85 and center >= .04:
            raised.append(i)
            sure &= size <= .76 and lift >= .24 and center >= .08
        elif size < .8 or lift > .16:
            return None
    n = len(raised)
    if not 1 <= n <= 2 or n == len(digits):
        return None
    if raised == list(range(n)):
        body = text[n:].lstrip(".,")
        if body.isdecimal() and len(body) > 4:
            return None
        return n, sure
    if raised == list(range(len(text) - n, len(text))):
        body = text[:-n]
        # A whole price can carry its minor units in smaller type. Once the
        # price already includes decimals, a raised suffix is still a note.
        if currency and n == 2 and "." not in body and not body.endswith("%"):
            return None
        # Without a price cue the same ink can mean a power or a note.
        if not currency and re.fullmatch(r"[0-9]+\.[0-9]+", body):
            return len(body), False
        if body.endswith("%") or _YEAR.fullmatch(body) or _AMOUNT.fullmatch(body):
            return len(body), sure
    return None
