"""The XLSX route (D4d): our own reading of SpreadsheetML, each sheet a table block.

- **Sheets** in workbook order. Each one is a heading block with the sheet's name, then a
  table block over the rows and columns that hold a value. Empty rows and columns are left out
  (flagged ``empty_rows_left_out`` / ``empty_columns_left_out``), so a stray value far away
  costs one row or column, not the range between. A chart sheet goes to ``unread``.
- **Values** as Excel shows them, never recalculated:
  - shared and inline strings, rich text included (phonetic runs are not text);
  - a formula's **cached** value; a formula with no cached value is an empty cell flagged
    ``formula_not_cached``;
  - numbers and dates **as their number format displays them** (``General``, ``0.00``,
    ``#,##0``, percentages, currency symbols and literals, accounting layouts, thousands scaling (``#,##0,``),
    scientific (``0.00E+00``), fractions (``# ?/?``), elapsed time (``[h]:mm``), dates and times). When a format
    is beyond this renderer (conditions, engineering notation, DBNum), the cell shows the
    raw value and is flagged ``number_format_unknown``. Excel's locale-dependent short date (id
    14 and 22) is shown day first, as Israeli Excel shows it, and the document is flagged
    ``date_format_locale_assumed``;
  - booleans as TRUE/FALSE, error values as written (flagged ``formula_error``).
- **Merged cells** are spans: the top-left cell gets ``colspan``/``rowspan``, and positions it
  covers in later rows hold empty ``merged_above`` cells, as in the other routes.
  Spreadsheet export retains blank axes inside bounded merges. The ``xlsx_merge_spans``
  opt-in also retains those axes in the record and other views.
- **Direction:** a sheet shown right to left (``sheetView rightToLeft``) is an RTL table.
- **Hidden sheets, rows and columns are read and flagged** (``hidden_sheet`` on the table,
  ``hidden_row`` / ``hidden_column`` on cells), never dropped silently.
- **Also read:** cell comments (role ``comment``, with the cell reference as ``note_id``) and the
  sheet's print header and footer (roles ``header`` and ``footer``, field codes removed).
- **Drawings:** the text of a sheet's shapes and text boxes (role ``textbox``, flag ``from_drawing``, in anchor
  order) and the titles of its charts (flag ``from_chart``; the chart's data stays with the cells it
  charts). A chart sheet gives its titles and its own table.
- **Not read, and recorded:** pictures and shapes without text (``xlsx_drawing_not_read``).
- **Limits,** each with an ``unread`` entry when reached:
  - at most ``MAX_SHEET_CELLS`` cells with a value are held per sheet; the rest are counted
    while the part streams by, never kept (``sheet_truncated``), and the grid is cut to the
    rows that fit the same number of positions;
  - merges are deduplicated, and every position a merge covers is paid from one budget of
    ``MAX_MERGE_POSITIONS``, applied or not; merges that overlap one already applied, or exceed
    the budget, are read unmerged (``merges_not_applied``); at most ``MAX_MERGES`` are read.
"""

from __future__ import annotations

import bisect
import datetime as dt
import io
import posixpath
import re
import zipfile
from dataclasses import dataclass, replace
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

import defusedxml
from defusedxml import ElementTree

from heocr.contract import MAX_SPAN, Block, Cell, Document, Unread
from heocr.docx.reader import DocxError, _Package
from heocr.office_chart import read_chart

TOOL = "heocr.xlsx"
XDR = "{http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing}"
DML = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
CHART = "{http://schemas.openxmlformats.org/drawingml/2006/chart}"
MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
MAX_DRAWING_SHAPES = 2000
MAX_SHEET_CELLS = 2_000_000  # cells with a value kept per sheet, and grid positions per table
MAX_MERGE_POSITIONS = 2_000_000  # grid positions merges may cover per sheet, applied or not
MAX_MERGES = 100_000  # mergeCell entries read per sheet
MAX_COLUMNS = 16_384  # Excel's own limit (XFD)
_STRICT = (
    (b"http://purl.oclc.org/ooxml/spreadsheetml/main", b"http://schemas.openxmlformats.org/spreadsheetml/2006/main"),
    (b"http://purl.oclc.org/ooxml/officeDocument/relationships", b"http://schemas.openxmlformats.org/officeDocument/2006/relationships"),
)
S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
VML = "{urn:schemas-microsoft-com:vml}"
VML_EXCEL = "{urn:schemas-microsoft-com:office:excel}"
VML_SHAPES = {VML + name for name in ("shape", "rect", "roundrect", "line", "polyline", "oval", "arc", "curve", "image")}

_REF = re.compile(r"([A-Z]{1,3})(\d{1,7})")
_HEBREW = re.compile(r"[֐-׿]")

# Built-in number formats (ECMA-376 §18.8.30). 14 and 22 are the locale's short date: day first here.
BUILTIN = {
    0: "General", 1: "0", 2: "0.00", 3: "#,##0", 4: "#,##0.00", 9: "0%", 10: "0.00%", 11: "0.00E+00",
    12: "# ?/?", 13: "# ??/??", 14: "dd/mm/yyyy", 15: "d-mmm-yy", 16: "d-mmm", 17: "mmm-yy",
    18: "h:mm AM/PM", 19: "h:mm:ss AM/PM", 20: "h:mm", 21: "h:mm:ss", 22: "dd/mm/yyyy h:mm",
    37: "#,##0 ;(#,##0)", 38: "#,##0 ;[Red](#,##0)", 39: "#,##0.00;(#,##0.00)", 40: "#,##0.00;[Red](#,##0.00)",
    41: '_(* #,##0_);_(* \\(#,##0\\);_(* "-"_);_(@_)', 43: '_(* #,##0.00_);_(* \\(#,##0.00\\);_(* "-"??_);_(@_)',
    45: "mm:ss", 46: "[h]:mm:ss", 47: "mmss.0", 48: "##0.0E+0", 49: "@",
}
LOCALE_DATES = (14, 22)
_MONTHS = "January February March April May June July August September October November December".split()
_DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
_HE_MONTHS = "ינואר פברואר מרץ אפריל מאי יוני יולי אוגוסט ספטמבר אוקטובר נובמבר דצמבר".split()
_HE_DAYS = "יום שני|יום שלישי|יום רביעי|יום חמישי|יום שישי|שבת|יום ראשון".split("|")


class XlsxError(ValueError):
    pass


def _col(letters: str) -> int:
    n = 0
    for ch in letters:
        n = n * 26 + ord(ch) - 64
    return n - 1


def _ref(ref: str) -> tuple[int, int] | None:
    match = _REF.fullmatch(ref or "")
    if not match:
        return None
    return int(match.group(2)) - 1, _col(match.group(1))


# -- number formats ------------------------------------------------------------------


class _Unknown(Exception):
    pass


def _sections(code: str) -> list[str]:
    out, current, quoted, bracket, escape = [], [], False, False, False
    for ch in code:
        if escape:
            current.append(ch)
            escape = False
            continue
        if ch == "\\" and not quoted:
            escape = True
        elif ch == '"':
            quoted = not quoted
        elif ch == "[" and not quoted:
            bracket = True
        elif ch == "]" and not quoted:
            bracket = False
        elif ch == ";" and not quoted and not bracket:
            out.append("".join(current))
            current = []
            continue
        current.append(ch)
    out.append("".join(current))
    return out


def _tokens(section: str) -> tuple[list[tuple[str, str]], bool]:
    """(tokens, hebrew): ("lit", text) or ("code", text), with brackets and spacing resolved."""
    tokens: list[tuple[str, str]] = []
    hebrew = False
    i = 0
    while i < len(section):
        ch = section[i]
        if ch == '"':
            end = section.find('"', i + 1)
            end = len(section) if end < 0 else end
            tokens.append(("lit", section[i + 1 : end]))
            i = end + 1
        elif ch == "\\" and i + 1 < len(section):
            tokens.append(("lit", section[i + 1]))
            i += 2
        elif ch == "_" and i + 1 < len(section):
            tokens.append(("lit", " "))  # space as wide as the next character
            i += 2
        elif ch == "*" and i + 1 < len(section):
            i += 2  # repeat-to-fill: no text
        elif ch == "[":
            end = section.find("]", i)
            end = len(section) if end < 0 else end
            inner = section[i + 1 : end]
            if inner.startswith("$"):
                symbol, _, locale = inner[1:].partition("-")
                if symbol:
                    tokens.append(("lit", symbol))
                if locale.upper().lstrip("0").endswith("40D") or locale.lower().startswith("he"):
                    hebrew = True
            elif inner.lower() in ("red", "black", "blue", "green", "white", "yellow", "magenta", "cyan") or inner.lower().startswith("color"):
                pass
            else:
                raise _Unknown(inner)  # conditions, elapsed time [h], DBNum...
            i = end + 1
        else:
            tokens.append(("code", ch))
            i += 1
    return tokens, hebrew


_ELAPSED = re.compile(r"\[(h+|m+|s+)\]", re.I)
_ELAPSED_PART = re.compile(r"\[(?:h+|m+|s+)\]|hh?|mm?|ss?", re.I)


def _elapsed(section: str, value: float) -> str:
    """``[h]:mm:ss``: hours, minutes or seconds counted past their usual limit; the rest is time of day."""
    total = round(value * 86_400)
    hours, minutes, seconds = total // 3600, total // 60 % 60, total % 60
    first = _ELAPSED.search(section).group(1).lower()[0]
    big = {"h": hours, "m": total // 60, "s": total}[first]

    def part(match):
        token = match.group().strip("[]").lower()
        if match.group().startswith("["):
            return str(big).zfill(len(token))
        return str({"h": hours, "m": minutes, "s": seconds}[token[0]]).zfill(len(token))

    return "".join(_split_literals(section, part))


def _split_literals(section: str, part):
    """Substitute the time tokens of ``section`` with ``part``, keeping quoted text and escapes as written."""
    i, out = 0, []
    while i < len(section):
        ch = section[i]
        if ch == '"':
            end = section.find('"', i + 1)
            end = len(section) if end < 0 else end
            out.append(section[i + 1 : end])
            i = end + 1
        elif ch == "\\" and i + 1 < len(section):
            out.append(section[i + 1])
            i += 2
        elif ch in "_*" and i + 1 < len(section):
            out.append(" " if ch == "_" else "")
            i += 2
        elif ch == "[" and not _ELAPSED.match(section, i):
            end = section.find("]", i)
            end = len(section) if end < 0 else end
            out.extend(text for _, text in _tokens(section[i : end + 1])[0])  # colour, locale, currency; else _Unknown
            i = end + 1
        else:
            match = _ELAPSED_PART.match(section, i)
            if match:
                out.append(part(match))
                i = match.end()
            else:
                out.append(ch)
                i += 1
    return out


def _is_date(tokens) -> bool:
    text = "".join(t for kind, t in tokens if kind == "code").lower()
    text = text.replace("general", "")
    return bool(re.search(r"[ymdhs]", text)) or "am/pm" in text or "a/p" in text


def _round(value: float, places: int) -> Decimal:
    try:
        return Decimal(repr(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise _Unknown("value") from None


def general(value: float) -> str:
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    text = f"{value:.10g}"
    if "e" in text:  # Excel's General: 1.5E-07
        mantissa, _, exponent = f"{value:.5E}".partition("E")
        mantissa = mantissa.rstrip("0").rstrip(".")
        return f"{mantissa}E{exponent[0]}{int(exponent[1:]):02d}"
    return text


def _number(tokens, value: float) -> str:
    codes = "".join(t for kind, t in tokens if kind == "code")
    if "/" in codes:
        return _fraction(tokens, value)
    if re.search(r"[eE][+-]", codes):
        return _scientific(tokens, value)
    if re.search(r"[eE]", codes):
        raise _Unknown("scientific")
    tokens = [("code", "#") if kind == "code" and t == "?" else (kind, t) for kind, t in tokens]  # "?" pads with a space, which is no text
    codes = codes.replace("?", "#")
    if "@" in codes:
        return "".join(general(value) if t == "@" and kind == "code" else t for kind, t in tokens)
    placeholder = re.compile(r"[0#.,%]")
    first = next((n for n, (kind, t) in enumerate(tokens) if kind == "code" and t in "0#"), None)
    if first is None:
        out = "".join(t for _, t in tokens)
        if "general" in out.lower():
            return re.sub("general", general(value), out, flags=re.I)
        return out
    last = max(n for n, (kind, t) in enumerate(tokens) if kind == "code" and t in "0#.")
    scaled = 0  # a comma after the last digit place divides by a thousand
    while last + 1 < len(tokens) and tokens[last + 1] == ("code", ","):
        scaled += 1
        del tokens[last + 1]
    value = value / 1000**scaled
    while first > 0 and tokens[first - 1][0] == "code" and tokens[first - 1][1] in ".,":
        first -= 1
    pattern = "".join(t for _, t in tokens[first : last + 1])
    if not all(placeholder.fullmatch(ch) for ch in pattern):
        raise _Unknown("mixed pattern")
    percent = codes.count("%")
    value = value * (100**percent)
    integer, _, fraction = pattern.partition(".")
    if integer.endswith(","):
        raise _Unknown("thousands scaling")
    places = sum(1 for ch in fraction if ch in "0#")
    rounded = _round(value, places)
    text = f"{rounded:,.{places}f}" if "," in integer else f"{rounded:.{places}f}"
    if places and "0" not in fraction:  # "#.##": trailing zeros are not shown, the point is (12.)
        text = text.rstrip("0") if "." in text else text
    whole, dot, frac = text.partition(".")
    if "0" not in integer and whole in ("0", "-0"):
        whole = whole[:-1]  # "#.00" shows .50, not 0.50
    minimum = integer.replace(",", "").count("0")
    digits = whole.lstrip("-").replace(",", "")
    if len(digits) < minimum:
        padded = digits.zfill(minimum)
        whole = ("-" if whole.startswith("-") else "") + (f"{int(padded):,}".zfill(len(padded)) if "," in integer else padded)
    return "".join(t for _, t in tokens[:first]) + whole + dot + frac + "".join(t for _, t in tokens[last + 1 :])


def _scientific(tokens, value: float) -> str:
    """``0.00E+00``: one digit before the point, a sign for the exponent ("E+" always, "E-" for negative ones)."""
    codes = "".join(t if kind == "code" else "\x00" for kind, t in tokens)
    match = re.fullmatch(r"(?P<head>\x00*)(?P<int>[0#])(?:\.(?P<frac>[0#]*))?(?P<e>[eE])(?P<sign>[+-])(?P<exp>0+)(?P<tail>\x00*)", codes)
    if match is None:
        raise _Unknown("scientific")
    places = len(match["frac"] or "")
    literals = iter(t for kind, t in tokens if kind == "lit")
    head = "".join(next(literals) for _ in match["head"])
    tail = "".join(next(literals) for _ in match["tail"])
    if value == 0:
        mantissa, exponent = Decimal(0), 0
    else:
        exponent = Decimal(repr(abs(value))).adjusted()
        mantissa = _round(value / 10.0**exponent, places)
        if abs(mantissa) >= 10:
            exponent += 1
            mantissa = _round(value / 10.0**exponent, places)
    text = f"{mantissa:.{places}f}"
    if places and "0" not in (match["frac"] or ""):
        text = text.rstrip("0").rstrip(".")
    sign = "-" if exponent < 0 else "+" if match["sign"] == "+" else ""
    return f"{head}{text}{match['e']}{sign}{abs(exponent):0{len(match['exp'])}d}{tail}"


def _fraction(tokens, value: float) -> str:
    """``# ?/?``, ``# ??/??``, ``?/?`` and ``# ?/8``: the nearest fraction with a denominator of the places' width."""
    from fractions import Fraction

    codes = "".join(t if kind == "code" else "\x00" for kind, t in tokens)
    match = re.fullmatch(r"(?P<head>\x00*)(?:(?P<whole>[#0?]+)[ \x00]+)?(?P<num>[#0?]+)/(?P<den>[#0?]+|\d+)(?P<tail>\x00*)", codes)
    if match is None:
        raise _Unknown("fraction")
    if match["den"].isdigit():  # a fixed denominator is kept as it is: 2/8, not 1/4
        denominator = int(match["den"])
        numerator = int(_round(value * denominator, 0))
    else:
        best = Fraction(value).limit_denominator(10 ** len(match["den"]) - 1)
        numerator, denominator = best.numerator, best.denominator
    literals = [t for kind, t in tokens if kind == "lit"]
    head = "".join(literals[: len(match["head"])])
    tail = "".join(literals[len(match["head"]) :])
    if match["whole"]:
        whole, numerator = divmod(numerator, denominator)
        body = str(whole) if numerator == 0 else (f"{whole} " if whole else "") + f"{numerator}/{denominator}"
    else:
        body = f"{numerator}/{denominator}"
    return head + body + tail


def serial_to_datetime(value: float, date1904: bool) -> dt.datetime:
    if date1904:
        base = dt.datetime(1904, 1, 1)
    else:
        if value < 0 or 60 <= value < 61:
            raise _Unknown("serial 60")  # Excel's 29 February 1900, which never was
        base = dt.datetime(1899, 12, 31) if value < 60 else dt.datetime(1899, 12, 30)
    try:
        return base + dt.timedelta(days=int(value), microseconds=round((value - int(value)) * 86_400_000_000))
    except OverflowError:
        raise _Unknown("date out of range") from None


_DATE_TOKEN = re.compile(r"yyyy|yy|mmmmm|mmmm|mmm|mm|m|dddd|ddd|dd|d|hh|h|ss|s|am/pm|a/p|\.0+", re.I)


def _date(tokens, value: float, date1904: bool, hebrew: bool) -> str:
    moment = serial_to_datetime(value, date1904)
    parts: list[tuple[str, str]] = []  # ("lit", text) or ("tok", token)
    code = ""
    for kind, text in tokens + [("lit", "")]:
        if kind == "code":
            code += text
            continue
        for match_start, piece in _split_date(code):
            parts.append((match_start, piece))
        code = ""
        if text:
            parts.append(("lit", text))
    # Round to the precision the format shows: the fraction's digits, or whole seconds without one.
    fraction = next((len(t) - 1 for kind, t in parts if kind == "tok" and t.startswith(".")), 0)
    if fraction:
        if fraction < 6:
            quantum = 10 ** (6 - fraction)
            moment += dt.timedelta(microseconds=round(moment.microsecond / quantum) * quantum - moment.microsecond)
    else:
        moment += dt.timedelta(microseconds=round(moment.microsecond / 1_000_000) * 1_000_000 - moment.microsecond)
    twelve = any(kind == "tok" and t.lower() in ("am/pm", "a/p") for kind, t in parts)
    if value < 1 and any(kind == "tok" and t.lower()[0] in "yd" for kind, t in parts):
        raise _Unknown("a date before 1 January 1900")  # time-only values have no date to show
    out = []
    for n, (kind, token) in enumerate(parts):
        if kind == "lit":
            out.append(token)
            continue
        low = token.lower()
        if low in ("m", "mm"):
            before = next((t.lower() for k, t in reversed(parts[:n]) if k == "tok"), "")
            after = next((t.lower() for k, t in parts[n + 1 :] if k == "tok"), "")
            minute = before.startswith("h") or after.startswith("s")
            number = moment.minute if minute else moment.month
            out.append(f"{number:02d}" if low == "mm" else str(number))
        elif low == "yyyy":
            out.append(f"{moment.year:04d}")
        elif low == "yy":
            out.append(f"{moment.year % 100:02d}")
        elif low in ("mmm", "mmmm", "mmmmm"):
            name = (_HE_MONTHS if hebrew else _MONTHS)[moment.month - 1]
            out.append(name if low == "mmmm" or hebrew else name[:3] if low == "mmm" else name[0])
        elif low in ("d", "dd"):
            out.append(f"{moment.day:02d}" if low == "dd" else str(moment.day))
        elif low in ("ddd", "dddd"):
            name = (_HE_DAYS if hebrew else _DAYS)[moment.weekday()]
            out.append(name if low == "dddd" or hebrew else name[:3])
        elif low in ("h", "hh"):
            hour = moment.hour % 12 or 12 if twelve else moment.hour
            out.append(f"{hour:02d}" if low == "hh" else str(hour))
        elif low in ("s", "ss"):
            out.append(f"{moment.second:02d}" if low == "ss" else str(moment.second))
        elif low == "am/pm":
            out.append("AM" if moment.hour < 12 else "PM")
        elif low == "a/p":
            out.append("A" if moment.hour < 12 else "P")
        else:  # fractions of a second
            digits = len(token) - 1
            out.append("." + (f"{moment.microsecond:06d}" + "0" * digits)[:digits])
    return "".join(out)


def _split_date(code: str):
    i = 0
    while i < len(code):
        match = _DATE_TOKEN.match(code, i)
        if match:
            yield "tok", match.group()
            i = match.end()
        else:
            if code[i].isalnum() and code[i].lower() not in "e":
                raise _Unknown(code[i])
            yield "lit", code[i]
            i += 1


def format_number(value: float, code: str, date1904: bool = False) -> str:
    """``value`` as the number format ``code`` displays it; raises _Unknown when beyond this renderer."""
    sections = _sections(code)
    negative_section = len(sections) >= 2 and value < 0
    if len(sections) >= 3 and value == 0:
        section = sections[2]
    elif negative_section:
        section, value = sections[1], -value
    else:
        section = sections[0]
    if _ELAPSED.search(section):
        if value < 0:
            raise _Unknown("negative elapsed time")
        return _elapsed(section, value)
    tokens, hebrew = _tokens(section)
    if not [t for k, t in tokens if k == "code"] and not any(t for k, t in tokens):
        return ""
    if "".join(t for k, t in tokens if k == "code").strip().lower() == "general":
        text = general(value)
        prefix = "".join(t for k, t in tokens[: next(n for n, (k, _) in enumerate(tokens) if k == "code")])
        suffix = "".join(t for k, t in tokens[max(n for n, (k, _) in enumerate(tokens) if k == "code") + 1 :])
        return prefix + text + suffix
    if _is_date(tokens):
        if value < 0:
            raise _Unknown("negative date")
        return _date(tokens, value, date1904, hebrew)
    sign = "-" if value < 0 and not negative_section else ""
    text = _number(tokens, abs(value) if sign else value)
    return sign + text if re.search(r"[1-9]", text) or not sign else text


# -- the workbook ------------------------------------------------------------------


def _row_blocks(cells, merges):
    """The cells of a sheet in blocks of rows, split where rows are empty (``xlsx_split_tables``).

    A merge that covers rows on both sides of a gap keeps them together. Each block gets the merges anchored in it."""
    rows = sorted({r for r, _ in cells})
    if not rows:
        return [(cells, merges)]
    cuts = []
    for before, after in zip(rows, rows[1:]):
        if after - before > 1 and not any(r0 <= before and r1 >= after for r0, _, r1, _ in merges):
            cuts.append(after)
    if not cuts:
        return [(cells, merges)]
    starts = [rows[0], *cuts]
    blocks = []
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else None
        inside = lambda r: r >= start and (end is None or r < end)
        blocks.append(({k: v for k, v in cells.items() if inside(k[0])}, [m for m in merges if inside(m[0])]))
    return blocks


def _merge_axes(cells, merges, rows_kept, cols_kept):
    """Keep axes inside declared merges with a value at their top-left."""
    rows, cols = set(rows_kept), set(cols_kept)
    budget = MAX_MERGE_POSITIONS
    for r0, c0, r1, c1 in merges:
        anchor = cells.get((r0, c0))
        if anchor is None or not anchor.text:
            continue
        height, width = r1 - r0 + 1, c1 - c0 + 1
        budget -= height * width
        if budget < 0 or max(height, width) > MAX_SPAN:
            return None
        rows.update(range(r0, r1 + 1))
        cols.update(range(c0, c1 + 1))
        if len(rows) * len(cols) > MAX_SHEET_CELLS:
            return None
    if len(rows) == len(rows_kept) and len(cols) == len(cols_kept):
        return None
    return sorted(rows), sorted(cols)


def _merge_spans(cells, merges, rows_kept, cols_kept):
    row_at = {r: i for i, r in enumerate(rows_kept)}
    col_at = {c: j for j, c in enumerate(cols_kept)}
    # Pay for every position of each merge, even if an overlap prevents applying it.
    spans: dict[tuple[int, int], tuple[int, int]] = {}
    covered: dict[tuple[int, int], tuple[int, int, int]] = {}
    budget, skipped = MAX_MERGE_POSITIONS, 0
    for r0, c0, r1, c1 in merges:
        anchor = (row_at.get(r0), col_at.get(c0))
        if None in anchor or (r0, c0) not in cells:
            continue
        i0, j0 = anchor
        i1 = bisect.bisect_right(rows_kept, r1) - 1
        j1 = bisect.bisect_right(cols_kept, c1) - 1
        area = (i1 - i0 + 1) * (j1 - j0 + 1)
        if area > budget:
            skipped += 1
            budget = 0
            continue
        budget -= area
        positions = [(i, j) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)]
        if any(p in covered or p in spans for p in positions):
            skipped += 1
            continue
        if area == 1:
            continue
        spans[(i0, j0)] = (i1 - i0 + 1, j1 - j0 + 1)
        for position in positions[1:]:
            covered[position] = (i0, j0, j1 - j0 + 1)
    return spans, covered, skipped


@dataclass
class _MergeLayout:
    """Source axes for export only. Keep no second copy of the cells."""

    rows: list[int]
    columns: list[int]
    height: int
    width: int
    spans: dict[tuple[int, int], tuple[int, int]]


def _export_layout(cells, merges, *, split):
    rows = sorted({r for r, _ in cells})
    cols = sorted({c for _, c in cells})
    axes = _merge_axes(cells, merges, rows, cols)
    if axes is None or len(axes[1]) > MAX_COLUMNS:
        return None
    spans, _, skipped = _merge_spans(cells, merges, *axes)
    if skipped:
        return None
    # A gap before a restored heading changes its address too. Keep source
    # coordinates on these tables only. Never extend a distant sparse cell
    # into an unbounded rectangle or pay for gaps across split tables.
    height, width = axes[0][-1] + 1, axes[1][-1] + 1
    if (not split and rows[0] >= 0 and cols[0] >= 0 and height <= 1_048_576 and width <= MAX_COLUMNS
            and height * width <= MAX_SHEET_CELLS and height * width <= 8 * len(axes[0]) * len(axes[1])):
        source_spans = {(axes[0][i], axes[1][j]): span for (i, j), span in spans.items()}
        return _MergeLayout(rows, cols, height, width, source_spans)
    # Keep the bounded full spans even when absolute placement would be unsafe.
    return _MergeLayout([bisect.bisect_left(axes[0], r) for r in rows],
                        [bisect.bisect_left(axes[1], c) for c in cols],
                        len(axes[0]), len(axes[1]), spans)


def for_workbook(block: Block) -> Block:
    """Project the live compact grid onto its retained axes without modifying any copy view."""
    layout = block._xlsx_layout
    if layout is None or not block.cells or len(block.cells) != len(layout.rows):
        return block
    positions = {}
    for r, row in zip(layout.rows, block.cells):
        j = 0
        for cell in row:
            if j >= len(layout.columns):
                return block
            if "merged_above" not in cell.flags and (cell.text or cell.flags or cell.rowspan > 1 or cell.colspan > 1):
                positions[r, layout.columns[j]] = cell
            j += cell.colspan
        if j != len(layout.columns):
            return block

    rows = []
    blank = Cell("")  # The writer only reads these placeholders.
    # Word's shared grid builder supplies vertical continuations for omitted positions.
    until = {}
    for r in range(layout.height):
        row = []
        c = 0
        while c < layout.width:
            if c in until and r < until[c][0]:
                c += until[c][1]
                continue
            height, width = layout.spans.get((r, c), (1, 1))
            cell = positions.get((r, c))
            if cell is None:
                row.append(blank)
            elif (height, width) == (cell.rowspan, cell.colspan):
                row.append(cell)
            else:
                row.append(replace(cell, rowspan=height, colspan=width))
            if height > 1:
                until[c] = r + height, width
            c += width
        rows.append(row)
    return replace(block, cells=rows, _xlsx_layout=None)


class _Book:
    def __init__(self, body: bytes, doc: Document) -> None:
        self.pkg = _Package(body)
        self.doc = doc
        main = next((t for _, typ, t in self.pkg.rels("") if typ.endswith("/officeDocument")), "xl/workbook.xml")
        self.main = main
        self.rels = {rid: (typ, target) for rid, typ, target in self.pkg.rels(main)}
        root = self.xml(main)
        if root is None:
            raise XlsxError("no workbook part")
        pr = root.find(S + "workbookPr")
        self.date1904 = pr is not None and pr.get("date1904", "0").lower() in ("1", "true")
        self.sheets = [(s.get("name", ""), s.get(R + "id", ""), s.get("state", "visible")) for s in root.iter(S + "sheet")]
        self.strings = self._strings()
        self.formats, self.xf_formats, self.xf_directions = self._styles()
        self.locale_dates = 0

    def read(self, name: str) -> bytes | None:
        data = self.pkg.read(name)
        if data is None:
            return None
        for strict, transitional in _STRICT:
            data = data.replace(strict, transitional)
        return data

    def xml(self, name: str):
        data = self.read(name)
        return ElementTree.fromstring(data) if data else None

    def part(self, suffix: str) -> str | None:
        return next((target for typ, target in self.rels.values() if typ.endswith("/" + suffix)), None)

    def _strings(self) -> list[str]:
        name = self.part("sharedStrings")
        root = self.xml(name) if name else None
        return [_rich_text(si) for si in root.findall(S + "si")] if root is not None else []

    def _styles(self) -> tuple[dict[int, str], list[int], list[str | None]]:
        name = self.part("styles")
        root = self.xml(name) if name else None
        formats: dict[int, str] = dict(BUILTIN)
        xfs: list[int] = []
        directions: list[str | None] = []
        if root is not None:
            for fmt in root.iter(S + "numFmt"):
                if (fmt.get("numFmtId") or "").isdigit():
                    formats[int(fmt.get("numFmtId"))] = fmt.get("formatCode", "General")
            cell_xfs = root.find(S + "cellXfs")
            if cell_xfs is not None:
                base = root.find(S + "cellStyleXfs")
                inherited = base.findall(S + "xf") if base is not None else []
                for xf in cell_xfs.findall(S + "xf"):
                    xfs.append(_int(xf.get("numFmtId"), 0))
                    alignment = xf.find(S + "alignment")
                    if alignment is None or xf.get("applyAlignment") in ("0", "false"):
                        index = _int(xf.get("xfId"), -1)
                        alignment = inherited[index].find(S + "alignment") if 0 <= index < len(inherited) else None
                    directions.append({"1": "ltr", "2": "rtl"}.get(alignment.get("readingOrder")) if alignment is not None else None)
        return formats, xfs, directions

    # -- one cell ------------------------------------------------------------------
    def value(self, c) -> tuple[str, list[str]]:
        kind = c.get("t", "n")
        v = c.find(S + "v")
        f = c.find(S + "f")
        raw = v.text if v is not None and v.text is not None else None
        if kind == "inlineStr":
            inline = c.find(S + "is")
            return self._text(c, _rich_text(inline) if inline is not None else "")
        if raw is None:
            return "", (["formula_not_cached"] if f is not None else [])
        if kind == "s":
            try:
                return self._text(c, self.strings[int(raw)])
            except (ValueError, IndexError):
                return "", ["shared_string_missing"]
        if kind == "str":
            return self._text(c, raw)
        if kind == "d":
            return raw, []
        if kind == "b":
            return ("TRUE" if raw.strip() in ("1", "true") else "FALSE"), []
        if kind == "e":
            return raw, ["formula_error"]
        try:
            number = float(raw)
        except ValueError:
            return raw, ["number_not_numeric"]
        style = c.get("s", "0")
        fmt_id = self.xf_formats[int(style)] if style.isdigit() and int(style) < len(self.xf_formats) else 0
        code = self.formats.get(fmt_id, "General")
        try:
            text = format_number(number, code, self.date1904)
        except (_Unknown, ValueError, OverflowError):
            return _raw(raw), ["number_format_unknown"]
        if fmt_id in LOCALE_DATES and fmt_id not in self._custom_ids():
            self.locale_dates += 1
        return text, []

    def _text(self, c, text: str) -> tuple[str, list[str]]:
        """Text as its format shows it: by the fourth section, or a lone section, when that section holds ``@``."""
        style = c.get("s", "0")
        fmt_id = self.xf_formats[int(style)] if style.isdigit() and int(style) < len(self.xf_formats) else 0
        code = self.formats.get(fmt_id, "General")
        sections = _sections(code)
        if len(sections) >= 4:
            section = sections[3]
        elif len(sections) == 1 and "@" in code:
            section = sections[0]
        else:
            return text, []
        try:
            tokens, _ = _tokens(section)
        except _Unknown:
            return text, ["number_format_unknown"]
        if ("code", "@") not in tokens:
            return text, []  # a section without the text itself (";;;" hides it in Excel): the text is kept, never dropped
        return "".join(text if (kind, t) == ("code", "@") else t for kind, t in tokens), []

    def _custom_ids(self) -> set[int]:
        return {i for i in self.formats if i not in BUILTIN or self.formats[i] != BUILTIN[i]}

    # -- one sheet -----------------------------------------------------------------
    def sheet(self, name: str, part: str, state: str) -> list[Block]:
        data = self.read(part)
        if data is None:
            self.doc.unread.append(Unread(scope="block", reason="sheet_missing", detail=f"sheet {name!r}: its part is missing"))
            return []
        cells: dict[tuple[int, int], Cell] = {}
        dropped_cells, first_dropped_row = 0, None
        hidden_rows: set[int] = set()
        hidden_cols: list[tuple[int, int]] = []  # column ranges, 0-based and inclusive
        merges: set[tuple[int, int, int, int]] = set()
        dropped_merges = 0
        rtl = False
        drawings = 0
        drawing_ids = []
        legacy_drawings = []
        header_footer: list[tuple[str, str]] = []
        row_index = -1
        for _, element in ElementTree.iterparse(io.BytesIO(data), events=("end",)):
            tag = element.tag
            if tag == S + "c":
                continue  # read with its row
            if tag == S + "row":
                r = element.get("r")
                row_index = int(r) - 1 if r and r.isdigit() else row_index + 1
                if element.get("hidden", "0").lower() in ("1", "true"):
                    hidden_rows.add(row_index)
                col_index = -1
                for c in element.findall(S + "c"):
                    position = _ref(c.get("r", ""))
                    col_index = position[1] if position else col_index + 1
                    if len(cells) >= MAX_SHEET_CELLS:
                        # The cap holds before anything is kept: the rest is counted, not read.
                        if c.find(S + "v") is not None or c.find(S + "is") is not None:
                            dropped_cells += 1
                            first_dropped_row = row_index if first_dropped_row is None else first_dropped_row
                        continue
                    text, flags = self.value(c)
                    if text or flags:
                        style = _int(c.get("s"), 0)
                        direction = self.xf_directions[style] if 0 <= style < len(self.xf_directions) else None
                        cells[(row_index, col_index)] = Cell(text, flags=flags, direction=direction)
                element.clear()
            elif tag == S + "col":
                if element.get("hidden", "0").lower() in ("1", "true"):
                    lo, hi = _int(element.get("min"), 1), _int(element.get("max"), 1)
                    hidden_cols.append((max(lo, 1) - 1, min(hi, MAX_COLUMNS) - 1))
            elif tag == S + "mergeCell":
                a, _, b = (element.get("ref") or "").partition(":")
                start, end = _ref(a), _ref(b or a)
                if start and end:
                    if len(merges) < MAX_MERGES:
                        merges.add((min(start[0], end[0]), min(start[1], end[1]), max(start[0], end[0]), max(start[1], end[1])))
                    else:
                        dropped_merges += 1
            elif tag == S + "sheetView":
                rtl = element.get("rightToLeft", "0").lower() in ("1", "true")
            elif tag == S + "drawing":
                drawing_ids.append(element.get(R + "id"))
            elif tag in (S + "legacyDrawing", S + "legacyDrawingHF"):
                legacy_drawings.append(element.get(R + "id"))
            elif tag in (S + "oddHeader", S + "oddFooter", S + "evenHeader", S + "evenFooter", S + "firstHeader", S + "firstFooter"):
                if element.text:
                    header_footer.append(("header" if "Header" in tag else "footer", element.text))
        blocks = [Block(kind="heading", text=name, level=2, source="office_xml", tool=TOOL, direction="rtl" if rtl or _HEBREW.search(name) else "ltr", flags=["sheet_name"] + (["hidden_sheet"] if state != "visible" else []))]
        comments = self._comments(part, name)
        if legacy_drawings:
            vml_parts = {rid: target for rid, typ, target in self.pkg.rels(part) if typ.endswith("/vmlDrawing")}
            drawings += sum(not comments or not self._comment_art(vml_parts.get(rid)) for rid in legacy_drawings)
        drawing_parts = {rid: target for rid, typ, target in self.pkg.rels(part) if typ.endswith("/drawing")}
        drawing_blocks: list[Block] = []
        for rid in drawing_ids:
            found, left = self._drawing(drawing_parts.get(rid or ""), rtl)
            drawing_blocks += found
            drawings += left
        if drawings:
            self.doc.unread.append(Unread(scope="block", reason="xlsx_drawing_not_read", detail=f"sheet {name!r}: {drawings} drawings (pictures or shapes without text)"))
        if dropped_cells:
            self.doc.unread.append(Unread(scope="block", reason="sheet_truncated", detail=f"sheet {name!r}: {dropped_cells} cells from row {first_dropped_row + 1} not read (the limit is {MAX_SHEET_CELLS} cells)"))
        if dropped_merges:
            self.doc.unread.append(Unread(scope="block", reason="merges_not_applied", detail=f"sheet {name!r}: {dropped_merges} merged ranges beyond the first {MAX_MERGES} not applied"))
        expand = self.doc._xlsx_merge_spans and not (dropped_cells or dropped_merges)
        parts = _row_blocks(cells, sorted(merges)) if self.doc._xlsx_split_tables else [(cells, sorted(merges))]
        for part_cells, part_merges in parts:
            table = self._grid(name, part_cells, part_merges, hidden_rows, hidden_cols, rtl, expand_merges=expand)
            if table is not None:
                if state != "visible":
                    table.flags.append("hidden_sheet")
                if part_merges and not (expand or dropped_cells or dropped_merges):
                    table._xlsx_layout = _export_layout(part_cells, part_merges, split=len(parts) > 1)
                if len(parts) > 1:
                    table.flags.append("split_at_empty_rows")
                blocks.append(table)
        if state != "visible":
            for block in drawing_blocks:
                block.flags.append("hidden_sheet")
        blocks += drawing_blocks
        blocks += comments
        seen = set()
        for role, text in header_footer:
            clean = _header_footer_text(text)
            if clean and (role, clean) not in seen:
                seen.add((role, clean))
                blocks.append(Block(kind="text", text=clean, role=role, source="office_xml", tool=TOOL, direction="rtl" if _HEBREW.search(clean) else "ltr"))
        return blocks

    def _grid(self, name, cells, merges, hidden_rows, hidden_cols, rtl, *, expand_merges=False) -> Block | None:
        """Keep occupied axes and, on request, axes inside bounded native merges."""
        if not cells:
            return None
        rows_kept = sorted({r for r, _ in cells})
        cols_kept = sorted({c for _, c in cells})
        expanded_spans = None
        if expand_merges and merges:
            axes = _merge_axes(cells, merges, rows_kept, cols_kept)
            if axes is not None:
                spans, covered, skipped = _merge_spans(cells, merges, *axes)
                if skipped == 0:
                    rows_kept, cols_kept = axes
                    expanded_spans = spans, covered, skipped

        flags: list[str] = []
        if rows_kept[-1] - rows_kept[0] + 1 > len(rows_kept):
            flags.append("empty_rows_left_out")
        if cols_kept[-1] - cols_kept[0] + 1 > len(cols_kept):
            flags.append("empty_columns_left_out")
        if len(rows_kept) * len(cols_kept) > MAX_SHEET_CELLS:
            keep = max(1, MAX_SHEET_CELLS // len(cols_kept))
            dropped = sum(1 for (r, _) in cells if r > rows_kept[keep - 1])
            self.doc.unread.append(Unread(scope="block", reason="sheet_truncated", detail=f"sheet {name!r}: {dropped} cells from row {rows_kept[keep] + 1} not read ({len(cols_kept)} columns; the limit is {MAX_SHEET_CELLS} positions)"))
            rows_kept = rows_kept[:keep]
        spans, covered, skipped = expanded_spans or _merge_spans(cells, merges, rows_kept, cols_kept)
        if skipped:
            self.doc.unread.append(Unread(scope="block", reason="merges_not_applied", detail=f"sheet {name!r}: {skipped} merged ranges overlap others or exceed the limit of {MAX_MERGE_POSITIONS} positions; their cells are read unmerged"))

        hidden_col_set = set()
        for lo, hi in hidden_cols:
            for j in range(bisect.bisect_left(cols_kept, lo), bisect.bisect_right(cols_kept, hi)):
                hidden_col_set.add(cols_kept[j])
        rows: list[list[Cell]] = []
        for i, r in enumerate(rows_kept):
            row: list[Cell] = []
            j = 0
            while j < len(cols_kept):
                cover = covered.get((i, j))
                if cover is not None:
                    anchor_row, anchor_col, colspan = cover
                    if anchor_row == i or j != anchor_col:
                        j += 1  # inside a colspan: the anchor, or this row's placeholder, covers it
                        continue
                    under = cells.get((r, cols_kept[j]))
                    row.append(Cell("", colspan=colspan, flags=["merged_above"] + (["merged_cell_has_text"] if under is not None and under.text else [])))
                    j += colspan
                    continue
                c = cols_kept[j]
                cell = cells.get((r, c)) or Cell("")
                cell.rowspan, cell.colspan = spans.get((i, j), (1, 1))
                if r in hidden_rows:
                    cell.flags.append("hidden_row")
                if c in hidden_col_set:
                    cell.flags.append("hidden_column")
                row.append(cell)
                j += cell.colspan
            rows.append(row)
        if hidden_rows & set(rows_kept):
            flags.append("hidden_rows_read")
        if hidden_col_set:
            flags.append("hidden_columns_read")
        return Block(kind="table", cells=rows, source="office_xml", tool=TOOL, direction="rtl" if rtl else "ltr", flags=flags)

    def _comment_art(self, part: str | None) -> bool:
        if part is None:
            return False
        try:
            root = self.xml(part)
        except (DocxError, ElementTree.ParseError, defusedxml.DefusedXmlException):
            return False
        if root is None:
            return False
        shapes = [el for el in root.iter() if el.tag in VML_SHAPES]
        return bool(shapes) and all(
            any(client.get("ObjectType") == "Note" for client in shape.findall(VML_EXCEL + "ClientData"))
            and shape.find(VML + "imagedata") is None
            for shape in shapes
        )

    def chartsheet(self, name: str, part: str, state: str = "visible") -> list[Block]:
        """A sheet that is one chart: its titles, and the chart's own table (there are no cells to hold the data)."""
        hidden = ["hidden_sheet"] if state != "visible" else []
        blocks = [Block(kind="heading", text=name, level=2, source="office_xml", tool=TOOL, direction="rtl" if _HEBREW.search(name) else "ltr", flags=["sheet_name", "chart_sheet"] + hidden)]
        found = 0
        for _, typ, target in self.pkg.rels(part):
            if typ.endswith("/drawing"):
                got, _ = self._drawing(target, False, chart_tables=True)
                for block in got:
                    block.flags += hidden
                blocks += got
                found += len(got)
        if not found:
            self.doc.unread.append(Unread(scope="block", reason="chart_not_read", detail=f"chart sheet {name!r}"))
        return blocks

    def _drawing(self, part: str | None, rtl: bool, *, chart_tables: bool = False) -> tuple[list[Block], int]:
        """The text of a sheet's drawing: shapes and text boxes (by anchor, top to bottom), chart titles.

        Returns the blocks and the number of drawings left unread (pictures and shapes that carry no text)."""
        root = self.xml(part) if part else None
        if root is None:
            return [], 1
        rels = {rid: target for rid, typ, target in self.pkg.rels(part)}
        found: list[tuple[tuple[int, int], int, list[Block]]] = []
        unread = 0
        count = 0

        def text_of(body) -> list[str]:
            paragraphs = []
            for p in body.iter(DML + "p"):
                pieces = []
                for child in p:
                    if child.tag in (DML + "r", DML + "fld"):
                        t = child.find(DML + "t")
                        pieces.append(t.text or "" if t is not None else "")
                    elif child.tag == DML + "br":
                        pieces.append("\n")
                text = "".join(pieces).strip()
                if text:
                    paragraphs.append(text)
            return paragraphs

        def walk(element, position, order):
            nonlocal unread, count
            for child in element:
                count += 1
                if count > MAX_DRAWING_SHAPES:
                    unread += 1
                    return
                tag = child.tag
                if tag == MC + "AlternateContent":
                    choice = child.find(MC + "Choice")
                    walk(choice if choice is not None else child, position, order)
                elif tag == XDR + "grpSp":
                    walk(child, position, order)
                elif tag in (XDR + "sp", XDR + "cxnSp"):
                    body = child.find(XDR + "txBody")
                    paragraphs = text_of(body) if body is not None else []
                    if paragraphs:
                        text = "\n".join(paragraphs)
                        found.append((position, order, [Block(kind="text", text=text, role="textbox", source="office_xml", tool=TOOL, direction="rtl" if _HEBREW.search(text) else "ltr", flags=["from_drawing"])]))
                    else:
                        unread += 1  # a shape without text: a line, a frame, a picture fill
                elif tag == XDR + "graphicFrame":
                    ref = child.find(DML + "graphic/" + DML + "graphicData/" + CHART + "chart")
                    chart_part = rels.get(ref.get(R + "id", "")) if ref is not None else None
                    chart_root = self.xml(chart_part) if chart_part else None
                    data = read_chart(chart_root) if chart_root is not None else None
                    out = [Block(kind="text", text=title, role="body", source="office_xml", tool=TOOL, direction="rtl" if _HEBREW.search(title) else "ltr", flags=["from_chart"]) for title in (data.titles if data else [])]
                    if data and chart_tables and data.series and any(v for _, values in data.series for v in values):
                        rows = [[Cell("")] + [Cell(n) for n, _ in data.series]] if any(n for n, _ in data.series) else []
                        for i in range(max(len(data.categories), *(len(v) for _, v in data.series))):
                            label = data.categories[i] if i < len(data.categories) else ""
                            rows.append([Cell(label)] + [Cell(v[i] if i < len(v) else "") for _, v in data.series])
                        out.append(Block(kind="table", cells=rows, source="office_xml", tool=TOOL, direction="ltr", flags=["from_chart"]))
                    if out:
                        found.append((position, order, out))
                    elif data is None:
                        unread += 1  # a chart part that is missing or not a chart; a chart without titles holds only the sheet's own cells
                elif tag in (XDR + "pic", XDR + "contentPart"):
                    unread += 1

        def anchors(parent):
            for element in parent:
                if element.tag == MC + "AlternateContent":  # Excel wraps whole anchors for newer features (a14, cx1)
                    branch = element.find(MC + "Choice")
                    if branch is None:
                        branch = element.find(MC + "Fallback")
                    if branch is not None:
                        yield from anchors(branch)
                elif element.tag in (XDR + "twoCellAnchor", XDR + "oneCellAnchor", XDR + "absoluteAnchor"):
                    yield element

        for order, anchor in enumerate(anchors(root)):
            start = anchor.find(XDR + "from")
            row = _int(start.findtext(XDR + "row"), 0) if start is not None else 0
            col = _int(start.findtext(XDR + "col"), 0) if start is not None else 0
            walk(anchor, (row, -col if rtl else col), order)
        found.sort(key=lambda item: (item[0], item[1]))
        return [b for _, _, blocks in found for b in blocks], unread

    def _comments(self, sheet_part: str, name: str) -> list[Block]:
        out = []
        for _, typ, target in self.pkg.rels(sheet_part):
            if not typ.endswith("/comments"):
                continue
            root = self.xml(target)
            if root is None:
                continue
            for comment in root.iter(S + "comment"):
                text_el = comment.find(S + "text")
                text = _rich_text(text_el) if text_el is not None else ""
                if text.strip():
                    out.append(Block(kind="text", text=text, role="comment", note_id=f"{name}!{comment.get('ref', '')}", source="office_xml", tool=TOOL, direction="rtl" if _HEBREW.search(text) else "ltr"))
            if any(typ.endswith("/threadedComment") for _, typ, _ in self.pkg.rels(sheet_part)):
                self.doc.flags.append("threaded_comments_read_as_notes")
        return out


def _rich_text(element) -> str:
    """The text of a shared or inline string: ``t`` and rich runs, without phonetic runs."""
    parts = []
    for child in element:
        if child.tag == S + "t":
            parts.append(child.text or "")
        elif child.tag == S + "r":
            t = child.find(S + "t")
            parts.append(t.text or "" if t is not None else "")
    return re.sub(r"_x([0-9A-Fa-f]{4})_", lambda m: chr(int(m.group(1), 16)), "".join(parts))


def _int(value: str | None, default: int) -> int:
    try:
        return int(value) if value is not None else default
    except ValueError:
        return default


def _raw(text: str) -> str:
    try:
        return general(float(text))
    except (_Unknown, ValueError, OverflowError):
        return text


_HF_CODE = re.compile(r'&(?:"[^"]*"|K(?:[0-9A-Fa-f]{6}|\d\d[+-]\d{3})|\d+|[LCRPNDTFAZGSUXYBIEKOH&+\-])')


def _header_footer_text(text: str) -> str:
    """A print header or footer without its codes: sections (&L &C &R) joined by spaces."""
    text = text.replace("&&", "\x00")
    pieces = [p.strip() for p in re.split(r"&[LCR]", text)]
    clean = [_HF_CODE.sub("", p).replace("\x00", "&").strip() for p in pieces]
    return "  ".join(p for p in clean if p)


def read_xlsx(body: bytes, doc: Document) -> None:
    """Fill ``doc`` with the sheets of an XLSX workbook."""
    doc.components["defusedxml"] = defusedxml.__version__
    try:
        book = _Book(body, doc)
        blocks: list[Block] = []
        for name, rid, state in book.sheets:
            typ, target = book.rels.get(rid, ("", ""))
            if typ.endswith("/chartsheet"):
                blocks += book.chartsheet(name, target, state)
                continue
            if not typ.endswith("/worksheet"):
                doc.unread.append(Unread(scope="block", reason="sheet_not_read", detail=f"sheet {name!r} of type {posixpath.basename(typ) or 'unknown'}"))
                continue
            blocks += book.sheet(name, target, state)
    except (zipfile.BadZipFile, DocxError, XlsxError, ElementTree.ParseError, defusedxml.DefusedXmlException) as exc:
        doc.unread.append(Unread(scope="document", reason="xlsx_unreadable", detail=f"{type(exc).__name__}: {exc}"[:300]))
        doc.flags.append("not_read")
        return
    doc.blocks.extend(blocks)
    if book.locale_dates:
        doc.flags.append("date_format_locale_assumed")
    if any("hidden_sheet" in b.flags for b in blocks):
        doc.flags.append("hidden_sheets_read")
    # A sheet's text is in its cells, or in its drawings: text boxes and chart titles.
    if not any(b.kind == "table" or "from_drawing" in b.flags or "from_chart" in b.flags for b in blocks):
        doc.flags.append("no_text")
