"""Conservative arithmetic cells for Excel export. Never infer dates or evaluate text."""

from __future__ import annotations

from decimal import Decimal
import re
from typing import NamedTuple

# Currency and sign may flank the magnitude. A trailing plus can mean "or more".
_CURRENCY = "₪$€£"
_AMOUNT = re.compile(
    r"(?P<sign>[+−-] ?)?(?P<prefix>[₪$€£] ?)?"
    r"(?P<whole>0|[1-9][0-9]{0,2}(?:,[0-9]{3})+|[1-9][0-9]*)"
    r"(?P<frac>\.[0-9]+)?(?P<suffix> ?[%₪$€£])?(?P<trailing>[−-])?"
)
_IDENTIFIER = re.compile(
    r"\b(?:id|sku|code|phone|telephone|fax|zip|section|chapter|account|serial|date|"
    r"סעיף|סעיפים|פרק|קוד|סמל|טלפון|נייד|פקס|מיקוד|זהות|חשבון|תאריך|מזהה|מ[ק.][״\"']?ט|ת[.״\"']?ז)\b",
    re.I,
)
_MONEY = re.compile(r"[₪$€£]|\b(?:amount|price|cost|balance|budget|revenue|סכום|מחיר|עלות|תקציב|יתרה|ביצוע)\b", re.I)


class Column(NamedTuple):
    identifier: bool
    money: bool
    range_labels: bool


def column_context(column: tuple[str, ...]) -> Column:
    """Read label cues, including a header split over several rows."""
    labels = " ".join(t for t in column[:6] if len(t) < 120)
    identifier = bool(_IDENTIFIER.search(labels)) or any(
        t.strip().lower().rstrip(".:") in {"מספר", "מס״ד", "מס״ק", "טל", "tel", "no", "#"} for t in column[:6]
    )
    money = bool(_MONEY.search(labels) or any(re.fullmatch(r"\([1-9][0-9]{0,2}(?:,[0-9]{3})+\)", t) for t in column))
    ranges = any(re.search(r"[0-9] *[-–\xad] *[0-9]|[0-9] *\+$", t) for t in column)
    return Column(identifier, money, ranges)


def _literal(text):
    # The grammar permits only signs, spaces, brackets and a single unit.
    # Percent must remain an Excel scaling instruction.
    literal = text.removesuffix("%")
    return (f'"{literal}"' if literal else "") + ("%" if text.endswith("%") else "")


def accounting_rate(text: str, context: Column) -> tuple[str, str] | None:
    """The caller has checked the rate column and the adjacent negative accounting amount."""
    if context.identifier or context.range_labels:
        return None
    # Keep the percent token on its recorded side, outside the parentheses.
    match = re.fullmatch(r"(% ?)?\(([1-9][0-9]{0,2})\)(%)?", text)
    if not match or bool(match[1]) == bool(match[3]):
        return None
    # Excel scales only when the percent sign is outside quoted literals.
    pattern = {None: '"("0")"%', "%": '%"("0")"', "% ": '%" ("0")"'}[match[1]]
    return format(Decimal("-" + match[2] + "e-2"), "f"), "0%;" + pattern


def amount(text: str, context: Column, *, padded: bool = False) -> tuple[str, str] | None:
    """Return a decimal XML value and its display format, or leave the string intact."""
    if not text or context.identifier or len(text) > 32:
        return None
    brackets = text.startswith("(") and text.endswith(")")
    # Some Word amounts include one final space after the currency symbol.
    padding = " " if len(text) > 1 and text.endswith(" ") and text[-2] in _CURRENCY else ""
    if padded and re.fullmatch(r"[1-9][0-9]{0,2}(?:,[0-9]{3})+ ", text):
        padding = " "
    token = text[1:-1] if brackets else text.removesuffix(padding)
    match = _AMOUNT.fullmatch(token)
    if not match:
        return None
    sign, prefix, whole, frac, suffix, trailing = (s or "" for s in match.groups())
    if (prefix and suffix) or sum(map(bool, (brackets, sign, trailing))) > 1:
        return None
    if context.range_labels and (sign or trailing) and not (context.money or prefix or suffix):
        return None
    if sign.startswith("+") and not (context.money or prefix or suffix or frac):
        return None  # an open-ended bracket, a dialing prefix or a signed count
    if brackets and not (context.money or any(ch in _CURRENCY for ch in token)):
        return None  # parenthesized note labels and statistical qualifiers
    if trailing and not (context.money or frac or suffix or "," in whole):
        return None
    if len(whole) >= 7 and "," not in whole and not (prefix or suffix or context.money):
        return None  # bare phone or ID
    digits = whole.replace(",", "") + frac
    if len(digits.replace(".", "")) > 15 or len(frac) > 11:
        return None  # Excel's precision and display limits
    negative = brackets or sign.startswith(("-", "−")) or bool(trailing)
    # Construct from the complete decimal spelling. A caller's Decimal
    # precision must not round a percentage or signed amount.
    exponent = "e-2" if suffix.endswith("%") else ""
    value = Decimal(("-" if negative else "") + digits + exponent)
    if negative and not value:
        return None  # no negative zero in Excel
    pattern = ("#,##0" if "," in whole else "0") + ("." + "0" * (len(frac) - 1) if frac else "")
    left = ("(" if brackets else "") + sign + prefix
    right = suffix + trailing + (")" if brackets else "") + padding
    code = _literal(left) + pattern + _literal(right)
    if negative:
        code = pattern + ("%" if suffix.endswith("%") else "") + ";" + code
    return format(value, "f"), code
