"""Excel sheet layout, review flags and workbook-local display formats."""

from __future__ import annotations

import math
import unicodedata
from xml.sax.saxutils import quoteattr

from heocr.docx.writer import _clean

NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REVIEW = frozenset({
    "table_figures_unconfirmed", "table_cell_sign_unconfirmed", "table_cell_figures_differ",
    "table_cell_unconfirmed", "table_cell_garbled", "table_cell_not_a_number",
    "number_disagreement", "numbers_unconfirmed", "number_readers_differ", "number_possibly_missed",
    "number_check_not_run", "digit_groups_suspect", "ocr_empty_with_ink", "layer_empty_with_ink",
    "image_not_read", "formula_not_cached", "formula_error", "number_format_unknown",
})


def _width(text):
    return sum(0 if unicodedata.category(ch) in ("Mn", "Cf") else
               2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def dimensions(grid, merges):
    """Allow for wide glyphs, and set explicit heights for wrapped merged cells."""
    spans = {(i, j): (rs, cs) for i, j, rs, cs in merges}
    widths = [12] * len(grid[0]) if grid else []
    for i, row in enumerate(grid):
        for j, text in enumerate(row):
            if not text:
                continue
            _, cs = spans.get((i, j), (1, 1))
            size = max(map(_width, text.split("\n"))) * 1.25 + 3
            for k in range(j, j + cs):
                widths[k] = max(widths[k], min(60, math.ceil(size / cs)))
    heights = []
    for i, row in enumerate(grid):
        height = 18
        for j, text in enumerate(row):
            if not text:
                continue
            rs, cs = spans.get((i, j), (1, 1))
            capacity = max(1, (sum(widths[j:j + cs]) - 3) / 1.25)
            lines = sum(max(1, math.ceil(_width(line) / capacity)) for line in text.split("\n"))
            if lines > 1:
                height = max(height, math.ceil((lines + 1) * 17 / rs))
        heights.append(min(height, 409))
    return widths, heights


class Styles:
    """Use the same style IDs for the same formats throughout a workbook."""

    def __init__(self):
        self.formats = {}

    def number(self, pattern):
        return self.formats.setdefault(pattern, len(self.formats) + 3)

    def xml(self):
        formats = "".join(f'<numFmt numFmtId="{i + 161}" formatCode={quoteattr(pattern)}/>'
                          for pattern, i in self.formats.items())
        entries = ['<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>']
        for fill in (0, 2):
            entries.append(f'<xf numFmtId="0" fontId="0" fillId="{fill}" borderId="0" xfId="0" '
                           'applyFill="1" applyAlignment="1"><alignment vertical="center" wrapText="1"/></xf>')
        for i in self.formats.values():
            entries.append(f'<xf numFmtId="{i + 161}" fontId="0" fillId="0" borderId="0" xfId="0" '
                           'applyNumberFormat="1" applyAlignment="1"><alignment vertical="center"/></xf>')
        return (f'<styleSheet xmlns="{NS}"><numFmts count="{len(self.formats)}">{formats}</numFmts>'
                '<fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts>'
                '<fills count="3"><fill><patternFill patternType="none"/></fill>'
                '<fill><patternFill patternType="gray125"/></fill>'
                '<fill><patternFill patternType="solid"><fgColor rgb="FFFFCC80"/>'
                '<bgColor indexed="64"/></patternFill></fill></fills>'
                '<borders count="1"><border/></borders>'
                '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
                f'<cellXfs count="{len(entries)}">{"".join(entries)}</cellXfs>'
                '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>')


def source_prompt(name, heading, review, outside, *, has_context=False):
    """A non-restricting input message on the active cell keeps the data grid at A1."""
    parts = []
    if has_context:
        parts.append("See Page text for table pages / טקסט בעמודי הטבלאות בגיליון Page text")
    elif outside:
        parts.append("Tables only / טבלאות בלבד")
    if review:
        parts.append("Check orange cells / בדקו תאים כתומים")
    if heading:
        parts.append(" ".join(_clean(heading).split()))
    if not parts:
        return ""
    # Excel limits a validation input message to 255 UTF-16 code units.
    prompt = "\n".join(parts).encode("utf-16-le")[:510].decode("utf-16-le", "ignore")
    return ('<dataValidations count="1"><dataValidation type="none" showInputMessage="1" '
            f'promptTitle={quoteattr(name)} prompt={quoteattr(prompt)} sqref="A1"/></dataValidations>')
