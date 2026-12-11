"""Read the order of a date from a native PDF table cell."""

import re
from datetime import date

from heocr.pdf.lines import Atom, _units

_YEAR_FIRST = re.compile(r"([0-9]{4}) *(?P<sep>[/\-]) *([0-9]{2}) *(?P=sep) *([0-9]{2})")
_YEAR_LAST = re.compile(r"([0-9]{2}) *(?P<sep>[/\-]) *([0-9]{2}) *(?P=sep) *([0-9]{4})")


def drawn_date(text: str, atoms: list[Atom]) -> str:
    """Undo a bidi reversal of the three fields of an isolated year-first date."""
    reading = _YEAR_LAST.fullmatch(text)
    if reading is None or " " not in text:
        return text
    ink = [atom for atom in atoms if not atom.is_space]
    if not ink or not ink[0].run[0] or any(atom.run != ink[0].run or atom.reflected_number is not None for atom in ink):
        return text
    drawn = "".join(part for part, _ in _units(sorted(atoms, key=lambda a: a.cx))).strip()
    witness = _YEAR_FIRST.fullmatch(drawn)
    if witness is None or " " not in drawn:
        return text
    year, separator, month, day = witness.groups()
    if reading.groups() != (day, separator, month, year):
        return text
    try:
        date(int(year), int(month), int(day))
    except ValueError:
        return text
    return drawn
