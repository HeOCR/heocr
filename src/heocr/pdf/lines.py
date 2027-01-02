"""Right-to-left line building from character boxes: our own reading order for PDF text layers.

Ported code (see NOTICE), rewritten without PyMuPDF: row clustering by baseline, column-sized
gaps, the stable two-column gutter test, the direction test, the tight-join spacing rules, the
``selection_safe`` rule, and the RTL line with its LTR sub-runs kept in visual order.

The original worked on words that PyMuPDF had already formed. Here the atoms are characters from
pypdfium2. The inverse bidi pass therefore runs on characters, so mixed words such as
``ב-2026`` come out in logical order.

The visual order of a line does not always determine its logical order. For example,
``סעיף 3.1 ABC`` and ``סעיף ABC 3.1`` display identically. Such lines keep the
convention of the ported code, which is to keep a mixed Latin and number run in visual order, and they are
flagged ``bidi_ambiguous_ltr_run``.
"""

from __future__ import annotations

import statistics
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field

# A gap wider than this share of the loose box height (the font's ascent to descent, about
# 1.1-1.2 em), with no space character in it, is a word break. The reported font size is not used:
# many producers set it to 1 and scale the text matrix instead.
WORD_GAP_EM = 0.15
# Some fonts declare taller boxes (Heebo, Alef, Noto Sans Hebrew: 1.3-1.4 em), with room above and below the letters. For
# gaps along the line, and for the white between columns and rows (``textcolumns``), the letters count, not that room: in a
# box taller than this the type size is taken (``Atom.em``).
TALL_BOX_EM = 1.2
TIGHT_BOX_EM = 0.75
# ... unless the box is so much taller that the type size can't be right, as in many fonts drawn by the page itself.
WRONG_SIZE_EM = 2.5
# Rows cluster within 0.42 of the median height; a column gap is max(24 pt, 2.5 heights).
ROW_TOLERANCE = 0.42
COLUMN_GAP_MIN = 24.0
COLUMN_GAP_HEIGHTS = 2.5
# A punctuation join counts as tight within 0.35 of the smaller height.
TIGHT_JOIN = 0.35
# Tight punctuation hugs the word on one side only when its gap on the other side is wider by more
# than this factor. A mark with equal gaps on both sides stands alone ("2007 . 1123"), not hugging both.
HUG_MARGIN = 1.1
# A vertical gap above this many median line heights starts a new paragraph.
PARAGRAPH_GAP = 0.9
# Where the PDF library saw a word break between two Latin letters or digits, a gap this much wider than the line's letter
# gaps is one: a letter that leans into the space ("f", "J") leaves less than WORD_GAP_EM.
SEEN_WORD_GAP_EM = 0.05
DRAWN_WORD_GAP_EM = 0.02  # the same where the page draws a space glyph there: only a space taken back leaves less
# A word break wider than this share of the loose box height, still under a column gap, between two words that
# hold digits, is a cell gap: table cells set side by side ("QX-418" and "62" in an RTL table). Bidi treats it
# as a segment separator (a tab, UAX #9 L1), so no direction run crosses it and each cell keeps its place in the row.
CELL_GAP_HEIGHTS = 0.8

_OPENING = frozenset("([{")
_CLOSING = frozenset(".,;:!?)]}")
_BRACKETS = frozenset("()[]{}<>")
FRACTIONS = frozenset("¼½¾⅐⅑⅒⅓⅔⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞↉")
# UAX #9 European separators (W4): a single one between two digits joins the number ("2020-2025", "3+4").
_NUMBER_SEPARATORS = frozenset(",.:/-+\u2212")
# Dashes the bidi algorithm treats as neutrals (ON): between two numbers in a right-to-left line they take
# the line's direction (UAX #9 N1, numbers counting as R), so "2020–2025" is drawn "2025–2020".
_NEUTRAL_DASHES = frozenset("\u2010\u2011\u2012\u2013\u2014")
_PUNCT_HUG = _OPENING | _CLOSING

from heocr.pdf.formulas import resolve_formulas
from heocr.raised_numbers import FIGURE, UNCERTAIN, beside_currency, boundary
from heocr.repairs import PDF_SIGN_PAIRS, other_of_pair


@dataclass
class Atom:
    """One character cluster (a base character and its combining marks) with its box.

    The box is in PDF points, with the origin at the top left of the page.
    """

    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    size: float
    index: int
    repaired: str | None = None  # the repair rule that changed this character, if any
    font: str = ""  # the font's name, recorded for private-use codes (font_private_use_by_ocr)
    reflected_number: tuple[int, int] | None = None  # first stream index and length of this numeric object
    pdf_punctuation: str | None = None  # logical mark witnessed by the PDF's visible glyph
    settled: bool = False  # a bracket that its line put right from its place (``_same_name_pair``)
    settled_seen: bool = False  # and its glyph had been seen then (``BuiltLine.settled_seen`` keeps it for the line's text)
    after_space: bool = False  # the PDF library put a word break between the character before it in the stream and this one
    before_space: bool = False  # and between this one and the next
    type_size: float = 0.0  # in points on the page, where it tells the letters' size better than a tall box; else 0
    run: tuple[int, int] = (0, 0)  # the text object the PDF draws it in, and that object's font; zeros where not known
    column_em: float = 0.0  # painted font size when the character box is unusually tight
    # A digit drawn by a font whose text map its own cmap contradicts (pdf.fontdigits), which its glyph did not
    # settle: the glyph ((font key, box)) and the digits that box allows ("" when it allows none or is not known).
    unsure_digit: bool = False
    digit_glyph: tuple | None = None
    digit_options: str = ""
    layer_text: str = ""  # with ``repaired``: the digit the text layer gave (font_digit_glyphs, font_digits_by_ocr)
    actual_text: str | None = None  # logical replacement declared by the marked span
    invisible: bool = False  # text render mode 3

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def em(self) -> float:
        """The size of the letters: the box's height, or the type size where the box is much taller."""
        return self.type_size or self.height

    @property
    def top(self) -> float:
        """The top of the letters: a tall box without the room it has above and below them."""
        return self.cy - self.type_size / 2 if self.type_size else self.y0

    @property
    def bottom(self) -> float:
        return self.cy + self.type_size / 2 if self.type_size else self.y1

    @property
    def is_space(self) -> bool:
        return self.text.isspace()


@dataclass
class BuiltLine:
    text: str
    bbox: list[float]
    direction: str
    atoms: list[Atom]
    flags: list[str] = field(default_factory=list)
    row: int = 0
    slot: int = 0  # component index within the row, in reading order
    settled_seen: bool = False  # its text has a bracket pair put right from its place after the glyphs had been seen


@dataclass
class PageLines:
    lines: list[BuiltLine]
    flags: list[str]
    selection_safe: bool
    has_columns: bool
    clear_two_columns: bool


def _bidi_type(ch: str) -> str:
    bidi = unicodedata.bidirectional(ch)
    if bidi in ("R", "AL"):
        return "R"
    if bidi == "L":
        return "L"
    if bidi in ("EN", "AN"):
        return "EN"
    return "N"


def _unit_type(text: str) -> str:
    for ch in text:
        kind = _bidi_type(ch)
        if kind != "N":
            return kind
    return "N"


def has_hebrew(atoms: list[Atom]) -> bool:
    return any(_bidi_type(ch) == "R" for atom in atoms for ch in atom.text)


def is_rtl(text: str) -> bool:
    """RTL when some token has RTL script and RTL tokens are not outnumbered by Latin ones."""
    tokens = text.split()
    rtl = sum(any(_bidi_type(ch) == "R" for ch in token) for token in tokens)
    latin = sum(any("LATIN" in unicodedata.name(ch, "") for ch in token) for token in tokens)
    return rtl > 0 and rtl >= latin


def _latin_word(text: str) -> bool:
    """A word of Latin text: Latin letters and no digit. A code that mixes them ("TR-905") is not one."""
    return any(_bidi_type(ch) == "L" for ch in text) and not any(ch.isdigit() for ch in text)


def _follows_document(atoms: list[Atom]) -> bool:
    """Whether a band with no Hebrew letters takes the document's direction: amounts, dates and codes
    ("TR-905" among a column of amounts), not an English passage. Fewer than half its words are Latin words."""
    if any(_bidi_type(ch) == "R" for a in atoms for ch in a.text):
        return False
    words = [w for w in visual_words(atoms) if w]
    latin = sum(_latin_word("".join(a.text for a in w)) for w in words)
    return 2 * latin < len(words)


def rows(atoms: list[Atom], median_height: float) -> list[list[Atom]]:
    """Cluster visual baselines, top to bottom, without trusting source line ids."""
    tolerance = max(1.0, median_height * ROW_TOLERANCE)
    ordered = sorted(atoms, key=lambda a: (a.cy, a.x0))
    out: list[list[Atom]] = []
    heights: list[float] = []  # the middles of the last row's atoms
    center = 0.0
    for atom in ordered:
        middle = atom.cy
        if not out or abs(middle - center) > tolerance:
            out.append([atom])
            heights, center = [middle], middle
            continue
        out[-1].append(atom)
        heights.append(middle)
        center = statistics.fmean(heights)
    return out


def components(row: list[Atom], median_height: float, *, column_gap: float | None = None) -> list[list[Atom]]:
    """Split a visual row only at a clearly column-sized gap. Left to right."""
    left_to_right = sorted(row, key=lambda a: (a.cx, a.index))
    ink = [a for a in left_to_right if not a.is_space]
    if not ink:
        return []
    gap_limit = max(COLUMN_GAP_MIN, median_height * COLUMN_GAP_HEIGHTS) if column_gap is None else column_gap
    groups: list[list[Atom]] = [[]]
    previous: Atom | None = None
    for atom in left_to_right:
        if not atom.is_space and previous is not None and atom.x0 - previous.x1 > gap_limit:
            groups.append([])
        groups[-1].append(atom)
        if not atom.is_space:
            previous = atom
    return [_strip_spaces(g) for g in groups if any(not a.is_space for a in g)]


def _strip_spaces(group: list[Atom]) -> list[Atom]:
    start, end = 0, len(group)
    while start < end and group[start].is_space:
        start += 1
    while end > start and group[end - 1].is_space:
        end -= 1
    return group[start:end]


def _overlap(a: Atom, b: Atom) -> float:
    return min(a.x1, b.x1) - max(a.x0, b.x0)


def visual_words(atoms: list[Atom]) -> list[list[Atom]]:
    """Words of a page, each as its atoms in visual (left to right) order, using the line builder's breaks."""
    ink = [a for a in atoms if not a.is_space]
    if not ink:
        return []
    median_height = statistics.median(a.height for a in ink)
    words: list[list[Atom]] = []
    for row in rows(atoms, median_height):
        for component in components(row, median_height):
            current: list[Atom] = []
            for text, atom in _units(component):
                if text == " ":
                    if current:
                        words.append(current)
                    current = []
                elif atom is not None:
                    current.append(atom)
            if current:
                words.append(current)
    return words


def _side_gap(component: list[Atom], index: int, step: int) -> float | None:
    """The gap between ``component[index]`` and its next ink neighbour in direction ``step`` (+1
    to the right, -1 to the left); None when there is none or a space glyph lies between."""
    atom = component[index]
    j = index + step
    while 0 <= j < len(component):
        other = component[j]
        if other.is_space:
            return None
        return other.x0 - atom.x1 if step > 0 else atom.x0 - other.x1
    return None


def _word_gap(ink: list[Atom]) -> float:
    """Infer word gaps on lines with uniform tracking and repeated wider spaces.

    Some producers draw a justified line as individually positioned letters. Added tracking can make
    every letter gap look like a word break. Condensed tracking can make even the word boxes overlap.
    Use the two bands of gaps only when both are visible in the geometry of the line.
    """
    if len(ink) < 10:
        return WORD_GAP_EM
    directions = {_unit_type(atom.text) for atom in ink} - {"N"}
    if directions not in ({"R"}, {"L"}):
        return WORD_GAP_EM
    gaps = [
        (right.x0 - left.x1) / max(left.em, right.em)
        for left, right in zip(ink, ink[1:])
        if left.text[0].isalpha() and right.text[0].isalpha()
        and (left.x0, left.x1) != (right.x0, right.x1)  # e.g. letters of one ligature
        and max(left.height, right.height) > 0
    ]
    if len(gaps) < 9:
        return WORD_GAP_EM
    tracking = statistics.median(gaps)
    tolerance = 0.02
    if sum(abs(gap - tracking) <= tolerance for gap in gaps) < 0.75 * len(gaps):
        return WORD_GAP_EM
    wider = [gap for gap in gaps if gap - tracking > 2 * tolerance]
    # Three short words can supply two repeated word gaps.
    if len(wider) < 2:
        return WORD_GAP_EM
    typical_space = statistics.median(wider)
    if sum(abs(gap - typical_space) <= tolerance for gap in wider) < 0.75 * len(wider):
        return WORD_GAP_EM
    return (tracking + typical_space) / 2


def _letter_gap(ink: list[Atom]) -> float:
    """The usual gap between two Latin letters of a line, in letter heights. Below 0 in a slanted or condensed face."""
    gaps = [
        (right.x0 - left.x1) / max(left.em, right.em)
        for left, right in zip(ink, ink[1:])
        if not right.after_space and _unit_type(left.text) == _unit_type(right.text) == "L" and max(left.height, right.height) > 0
    ]
    return statistics.median(gaps) if gaps else 0.0


def _seen_word_break(previous: Atom, atom: Atom, space: bool, least: float) -> bool:
    """Whether a space (``space``: the stream has one right after ``previous``) stands between two neighbours of a
    sentence read left to right, and the page shows some of it. The second may be the end of a Hebrew phrase."""
    kinds = (_unit_type(previous.text), _unit_type(atom.text))
    return (
        space and kinds[0] in ("L", "EN")
        and (kinds == ("L", "R") or (kinds[1] in ("L", "EN") and previous.index == atom.index - 2))
        and atom.x0 - previous.x1 > least * max(atom.em, previous.em)
    )


SMALLER_TYPE = 0.75  # a letter below this part of its neighbour's type size is set in smaller type


def _pair_em(a: Atom, b: Atom) -> float:
    """The size of two neighbouring letters where the gap between them is measured. One glyph for a letter and its marks
    can have a much lower box than the plain letters of its line, which would make the room between two of them a word
    break: its type size. Not beside smaller type (a verse number), whose space is narrower."""
    sizes = sorted(max(atom.em, atom.column_em) for atom in (a, b))
    if sizes[0] < SMALLER_TYPE * sizes[1]:
        return max(a.em, b.em)
    return max(max(atom.em, atom.column_em) if len(atom.text) > 1 else atom.em for atom in (a, b))


def _raised_marker_before_year(component: list[Atom], index: int, marker: Atom) -> bool:
    """A small raised decimal marker next to a full-size year is a separate number."""
    year = component[index:index + 4]
    if len(year) != 4 or not all(len(atom.text) == 1 and "0" <= atom.text <= "9" for atom in year):
        return False
    if not 1800 <= int("".join(atom.text for atom in year)) <= 2199:
        return False
    if index + 4 < len(component) and component[index + 4].text.isdecimal():
        return False
    first = year[0]
    # The note is raised above a common digit baseline, not a small glyph on that baseline.
    return (marker.run[0] != 0 and first.run[0] != 0 and marker.run[0] != first.run[0]
            and marker.em <= 0.75 * first.em and first.cy - marker.cy >= 0.15 * first.em
            and first.bottom - marker.bottom >= 0.25 * first.em
            and all(abs(atom.cy - first.cy) <= 0.15 * first.em for atom in year[1:]))


def _note_breaks(component, flags):
    """Find the space before inverse bidi, while each digit still has its physical box."""
    breaks = set()
    if not any(a.text.isdecimal() for a in component) or not has_hebrew(component):
        return breaks
    visual = "".join(a.text if len(a.text) == 1 else " " for a in component)
    for match in FIGURE.finditer(visual):
        start, end = match.span()
        if (not 2 <= end - start <= 24 or visual[max(0, start - 1):start] in ("/", "^")
                or visual[end:end + 1] in ("/", "^")):
            continue
        group = component[start:end]
        if any(b.x0 - a.x1 > WORD_GAP_EM * _pair_em(a, b) for a, b in zip(group, group[1:])):
            continue
        found = boundary(match.group(), [(a.top, a.bottom) for a in group],
                         currency=beside_currency(visual, start, end))
        if found:
            index, sure = found
            left, right = group[index - 1], group[index]
            if sure and left.run[0] and right.run[0] and left.run[0] != right.run[0]:
                breaks.add(start + index)
            elif flags is not None and UNCERTAIN not in flags:
                flags.append(UNCERTAIN)
    return breaks


def _units(component: list[Atom], flags: list[str] | None = None) -> list[tuple[str, Atom | None]]:
    """Visual sequence of character units, with word breaks made explicit as spaces.

    Punctuation that may hug a word (``_CLOSING``, ``_OPENING``) is joined to the side it sits
    closer to. In a left-to-right line a comma sits just right of its word; in a right-to-left line,
    just left of it, with the word space on its other side. Joining only by the glyph (no space
    before a comma) dropped that space in RTL text drawn with real glyph widths ("תאגיד,למעט").
    """
    units: list[tuple[str, Atom | None]] = []
    previous: Atom | None = None
    previous_index = -1
    ink = [a for a in component if not a.is_space]
    word_gap = _word_gap(ink) if len(ink) == len(component) else WORD_GAP_EM
    letter_gap = _letter_gap(ink)
    breaks = _note_breaks(component, flags)
    for index, atom in enumerate(component):
        if atom.is_space:
            # A space glyph drawn over a letter (a geresh placed on it, say) is not a visual gap; a letter that
            # leans into the space of its own sentence ("to join") leaves one.
            around = component[index - 1 : index + 2 : 2] if 0 < index < len(component) - 1 else []
            leans = len(around) == 2 and _seen_word_break(*around, around[0].index == atom.index - 1, letter_gap + DRAWN_WORD_GAP_EM)
            if not leans and any(_overlap(atom, other) > 0.5 * min(atom.x1 - atom.x0, other.x1 - other.x0) for other in ink):
                continue
            if units and units[-1][0] != " ":
                units.append((" ", atom))
            continue
        if previous is not None and units and units[-1][0] != " ":
            gap = atom.x0 - previous.x1
            joined = "־" in (previous.text[-1:], atom.text[:1])  # a maqaf joins two words: a little room beside it is no space
            # A year can have an unusually tight final glyph, or follow a hidden
            # field. Its established check uses the common centres of all four digits.
            if index in breaks or (previous.text.isdecimal() and atom.text.isdecimal()
                                   and _raised_marker_before_year(component, index, previous) and has_hebrew(ink)):
                units.append((" ", None))
            elif gap > word_gap * (max(atom.height, previous.height) if joined else _pair_em(atom, previous)):
                tight = gap <= min(atom.height, previous.height) * TIGHT_JOIN
                # No space between hugging punctuation and its word when tight: the punctuation
                # (right of the gap, or left of it) hugs this side when it sits clearly closer to it
                # than to its other one.
                hugs = False
                if tight and atom.text[:1] in _PUNCT_HUG:
                    other = _side_gap(component, index, +1)
                    hugs = other is None or other > gap * HUG_MARGIN
                if tight and not hugs and previous.text[-1:] in _PUNCT_HUG:
                    other = _side_gap(component, previous_index, -1)
                    hugs = other is None or other > gap * HUG_MARGIN
                if not hugs:
                    units.append((" ", None))
            elif _seen_word_break(previous, atom, previous.before_space, max(0.0, letter_gap) + SEEN_WORD_GAP_EM):
                units.append((" ", None))
        units.append((atom.text, atom))
        previous = atom
        previous_index = index
    return units


def line_is_rtl(text: str, page_rtl: bool) -> bool:
    """A line's base direction.

    A PDF does not record paragraph direction. A line with Hebrew letters, or with no letters
    at all (an amount, a date), takes the page's direction. A line with Latin letters and no
    Hebrew is LTR. This departs from a per-line majority vote: in a Hebrew document a
    mostly-English line is still an RTL paragraph.
    """
    has_r = any(_bidi_type(ch) == "R" for ch in text)
    has_l = any(_bidi_type(ch) == "L" for ch in text)
    if has_r:
        return page_rtl or not has_l or is_rtl(text)
    if has_l:
        return False
    return page_rtl


def _latin_around(types: list[str], texts: list[str], i: int, j: int, lead: bool = False) -> bool:
    """Whether the non-Hebrew stretch around units ``i``..``j`` (up to the nearest R unit on each
    side) holds a Latin letter or a section sign. With ``lead``, a stretch that reaches the line's
    right end (an RTL line's logical start) continues the previous line's Latin text."""
    k = i - 1
    while k >= 0 and types[k] not in ("R", "S"):
        if types[k] == "L" or "§" in texts[k]:
            return True
        k -= 1
    k = j
    while k < len(types) and types[k] not in ("R", "S"):
        if types[k] == "L" or "§" in texts[k]:
            return True
        k += 1
    if lead and k == len(types):
        return True
    return any("§" in texts[k] for k in range(i, j))


SUB_LEVEL_UNITS = 3  # a sub-level in brackets after a number ("76(1)", "77(2)(a)", "(iv)") holds at most this many glyphs
_SUB_LEVEL_PAIRS = {"(": ("(", ")"), ")": ("(", ")"), "[": ("[", "]"), "]": ("[", "]")}
_SEPARATE_LATIN_LABEL = re.compile(r" *(?P<label>\([A-Z][A-Z0-9]+\)|\[[A-Z][A-Z0-9]+\]) (?P<word>[A-Za-z]+) *$")
_PAGE_AND_YEAR = re.compile(r"[0-9]+ [()][0-9]{4}[()]")  # as shown, whatever the layer names its brackets
_REFERENCE_NUMBER = re.compile(r"[0-9]+(?:[.,:/-][0-9]+)*")


def _separate_latin_label(units, texts, resolved, i: int, j: int) -> None:
    """A page can draw `Word (ABC)` as distinct runs in right-to-left order."""
    match = _SEPARATE_LATIN_LABEL.fullmatch("".join(texts[i:j]))
    if not match or any(len(text) != 1 for text in texts[i:j]):
        return
    start, end = i + match.start("label"), i + match.end("label") - 1
    word_end = i + match.end("word") - 1
    opening, closing = units[start][1], units[end][1]
    label_start, label_end, word = units[start + 1][1], units[end - 1][1], units[word_end][1]
    if (not all((opening, closing, label_start, label_end, word))
            or len({opening.run, closing.run, label_start.run, word.run}) != 4
            or not all(atom.run[0] for atom in (opening, closing, label_start, label_end, word))
            or label_start.run != label_end.run
            or not word.index < closing.index < label_start.index <= label_end.index < opening.index):
        return
    # Both brackets and the space between the Latin objects take the paragraph's direction.
    texts[start], texts[end] = texts[end], texts[start]
    resolved[start] = resolved[end] = resolved[end + 1] = "R"


def _latin_brackets(units, texts: list[str], types: list[str], resolved: list[str], lead: bool) -> None:
    """Brackets of a Latin reference inside an RTL line ("Article 76(1)", "§75(1)", "(Annual Report)").

    The page shows them as written, but producers map their glyphs either way, sometimes both ways
    in one document: a sub-level after a number may come as ")1(" and a Latin parenthetical as
    "(Annual Report(". Within a stretch of non-Hebrew units that holds a Latin letter or § (or, with
    ``lead``, continues the previous line's):

    - a sub-level attached to a number or letter (``SUB_LEVEL_UNITS`` glyphs at most, between round or
      square brackets) is part of the Latin run, read left to right as it is shown;
    - the brackets hugging the run on both sides, when the layer gives the same character for
      both, are a pair: the right one opens it, as an RTL paragraph shows it.
    """
    n = len(texts)
    i = 0
    while i < n:
        if types[i] in ("R", "S"):
            i += 1
            continue
        j = i
        while j < n and types[j] not in ("R", "S"):
            j += 1
        if any(types[k] == "L" or "§" in texts[k] for k in range(i, j)) or (lead and j == n):
            if (_separate_reference_number(texts, types, resolved, i, j)
                    or _balanced_latin_group(units, texts, types, resolved, i, j)):
                i = j
                continue
            if i > 0 and types[i - 1] == "R":
                _separate_latin_label(units, texts, resolved, i, j)
            attached: set[int] = set()
            k = i + 1
            while k < j:
                pair = _SUB_LEVEL_PAIRS.get(texts[k])
                if pair and (types[k - 1] in ("L", "EN") or (k - 1) in attached):
                    m = k + 1
                    while m < j and m - k - 1 < SUB_LEVEL_UNITS and types[m] in ("L", "EN"):
                        m += 1
                    if k + 1 < m < j and texts[m] in pair:
                        texts[k], texts[m] = pair
                        for x in range(k, m + 1):
                            resolved[x] = "L"
                        attached.update((k, m))
                        k = m + 1
                        continue
                k += 1
            core = [k for k in range(i, j) if types[k] in ("L", "EN") or k in attached]
            if core:
                p, q = core[0] - 1, core[-1] + 1
                if p >= i and q < j and texts[p] in _SUB_LEVEL_PAIRS and texts[p] == texts[q]:
                    opening, closing = _SUB_LEVEL_PAIRS[texts[p]]
                    texts[p], texts[q] = closing, opening
                else:
                    _number_beside_latin_pair(texts, types, resolved, i, j, attached)
        i = j


def _separate_reference_number(texts: list[str], types: list[str], resolved: list[str], start: int, end: int) -> bool:
    """Keep an adjacent numeric reference outside a simple Latin parenthetical in an RTL clause."""
    positions = [k for k in range(start, end) if texts[k] in _SUB_LEVEL_PAIRS]
    if len(positions) != 2:
        return False
    left, right = positions
    pair = _SUB_LEVEL_PAIRS[texts[left]]
    if texts[right] not in pair or not any(types[k] == "L" for k in range(left + 1, right)):
        return False
    before = "".join(texts[start:left]).strip()
    after = "".join(texts[right + 1:end]).strip()
    if end < len(types) and types[end] == "R" and texts[end - 1] == "'":
        # A geresh drawn as ASCII apostrophe can hug the next Hebrew glyph,
        # as in "מס'" before a reference number in logical order.
        after = after.removesuffix("'").rstrip()
    if not ((_REFERENCE_NUMBER.fullmatch(before) and not after.strip(".,;:!?"))
            or (_REFERENCE_NUMBER.fullmatch(after) and not before.strip(".,;:!?"))):
        return False
    # The enclosing marks go with the Hebrew clause. The number and the
    # parenthetical's contents retain their own left-to-right order.
    texts[left], texts[right] = pair[1], pair[0]
    resolved[left:right + 1] = ["R", *(["L"] * (right - left - 1)), "R"]
    for k in (*range(start, left), *range(right + 1, end)):
        if types[k] == "N":
            resolved[k] = "R"
    return True


_LATIN_ABBREVIATION = re.compile(r" (?:Ltd|Inc|Corp|Co|Bros|Jr|Sr|al|etc|ed|eds)$")


def _balanced_latin_group(units, texts: list[str], types: list[str], resolved: list[str], start: int, end: int) -> bool:
    """Keep drawn, balanced Latin brackets with their contents at a Hebrew boundary.

    A quotation mark that closes the stretch on its Hebrew side belongs to the Hebrew clause (it opens the
    quotation there: ``"Gate 12" (Final)`` is drawn ``Gate 12" (Final)"``), so it does not stop the group. Numbers
    inside the brackets follow the Latin letters before them, as UAX #9 W7 settles them (``“Track C” (03:24)``).
    """
    marks = " .,;:!?"
    if end < len(types) and types[end] == "R" and end - start > 1 and texts[end - 1] in "-\u2013\u05be" and texts[end - 2] != " ":
        end -= 1  # the hyphen of a Hebrew prefix: "ב-Model A (2019)" is drawn "Model A (2019)-ב"
    group = "".join(texts[start:end]).strip(marks).rstrip("".join(_QUOTES)).rstrip(marks)
    if not group or group[-1] not in _SUB_LEVEL_PAIRS:
        return False
    content = [k for k in range(start, end) if texts[k] and texts[k] not in marks]
    while content and texts[content[-1]] in _QUOTES:
        content.pop()
    first, final = content[0], content[-1]
    if types[first] != "L" and texts[first] not in _SUB_LEVEL_PAIRS:
        return False
    if types[first] == "L":
        opening = next(k for k in content if texts[k] in _SUB_LEVEL_PAIRS)
        # A bracket snug against an identifier belongs to its own reading rule.
        if texts[opening - 1] != " ":
            return False
    if not all(atom is not None and atom.run[0] for _, atom in (units[first], units[final])):
        return False
    outer = _SUB_LEVEL_PAIRS.get(texts[first])
    # A nested literal pair identifies the visual inside. The outer pair may
    # use mirrored text-map names (including the same one on both sides).
    normalize = (outer is not None and texts[final] in outer and (texts[first], texts[final]) != outer
                 and any(text in _SUB_LEVEL_PAIRS for text in texts[first + 1:final]))
    # Some producers name both brackets of a lone pair by the same character ("(Final(" for "(Final)"), or by the
    # mirrored ones (")03:24(") in a line they mirror: the pair that the group's last bracket ends is as drawn.
    drawn = [k for k in range(first, final + 1) if texts[k] in _SUB_LEVEL_PAIRS]
    same_name = (len(drawn) == 2 and drawn[1] == final and not normalize
                 and _SUB_LEVEL_PAIRS[texts[drawn[0]]] == _SUB_LEVEL_PAIRS[texts[final]]
                 and (texts[drawn[0]] == texts[final] or (texts[drawn[0]] in (")", "]") and texts[final] in ("(", "["))))
    closers: list[str] = []
    found_latin = False
    latin_before = False
    last = first
    for index in range(first, final + 1):
        text = texts[index]
        if normalize and index in (first, final):
            text = outer[index == final]
        elif same_name and index in drawn:
            text = _SUB_LEVEL_PAIRS[text][index == final]
        if text in ("(", "["):
            closers.append(_SUB_LEVEL_PAIRS[text][1])
        elif text in (")", "]"):
            if not closers or closers.pop() != text:
                return False
            last = index
        elif closers and (types[index] == "L" or (types[index] == "EN" and latin_before)):
            found_latin = True
        latin_before = latin_before or types[index] == "L"
    if closers or not found_latin or any(types[k] != "N" for k in range(last + 1, end)):
        return False
    if drawn == [first, final] and last == final:
        inside = "".join(texts[first + 1:final])
        end = len(inside) - len(inside.lstrip("+"))
        if (end and types[first + 1 + end] == "L") or (inside[:1] == "." and _LATIN_ABBREVIATION.search(inside)):
            # The words end with a mark that the page shows at their left end: "(C++)" is drawn "(++C)", and
            # "(Oak Ltd.)" is drawn "(.Oak Ltd)". The brackets and the mark take the line's direction (UAX #9 N0, N1).
            end = end or 1
            texts[first], texts[final] = _SUB_LEVEL_PAIRS[texts[final]][::-1]
            resolved[first:final + 1] = ["R"] * (end + 1) + ["L"] * (final - first - end - 1) + ["R"]
            return True
    if normalize:
        texts[first], texts[final] = outer
    elif same_name:
        texts[drawn[0]], texts[final] = _SUB_LEVEL_PAIRS[texts[final]]
    resolved[first:last + 1] = ["L"] * (last - first + 1)
    return True


def _number_beside_latin_pair(texts: list[str], types: list[str], resolved: list[str], i: int, j: int, attached: set[int]) -> None:
    """A number set beside a Latin parenthetical, outside its brackets: "משנת 2018 (Assigning
    responsibilities), ..." in an RTL line. The page shows the number, then the parenthetical, right
    to left. The brackets take the paragraph's direction (UAX #9 N0: the number before them counts as
    R), so the number is a run of its own; read as one left-to-right run with the Latin text, it came
    out after it, with a bracket each side ("Assigning responsibilities) 2018)"). The pair is the
    brackets hugging the Latin letters only, when the rest of the stretch outside them is numbers and
    neutrals. Whatever characters the layer gives them (the same one twice, as LibreOffice writes
    them, or each glyph's own), the right one opens the pair, as an RTL paragraph shows it."""
    latin = [k for k in range(i, j) if types[k] == "L" or k in attached]
    if not latin:
        return
    p, q = latin[0] - 1, latin[-1] + 1
    # Numbers and spaces inside the brackets, past the last Latin letter ("[Step 4]"), still belong to them.
    while q < j and texts[q] not in _SUB_LEVEL_PAIRS and (types[q] == "EN" or texts[q] in " .,:/-"):
        q += 1
    if not (p >= i and q < j and texts[p] in ("(", ")", "[", "]") and texts[q] in ("(", ")", "[", "]")
            and _SUB_LEVEL_PAIRS[texts[p]] == _SUB_LEVEL_PAIRS[texts[q]]):
        return
    if any(texts[k] in _BRACKETS for k in range(p + 1, q) if k not in attached):
        return  # another bracket inside: not one parenthetical
    outside = [k for k in range(i, j) if not p <= k <= q]
    if not any(types[k] == "EN" for k in outside) or any(types[k] == "L" for k in outside):
        return
    texts[p], texts[q] = _SUB_LEVEL_PAIRS[texts[p]][::-1]
    resolved[p] = resolved[q] = "R"
    # The neutrals between a bracket and the number take the paragraph's direction too.
    for k in outside:
        if types[k] != "N":
            continue
        # A hyphen between adjacent digits stays in its numeric run. So does a dash between the digits of a range that
        # stands left of the pair, after the Latin text in reading order: UAX #9 W7 makes those digits Latin ones.
        if (i < k < j - 1 and types[k - 1] == types[k + 1] == "EN"
                and (texts[k] == "-" or (texts[k] in _NEUTRAL_DASHES and k < p))):
            continue
        resolved[k] = "R"


def _cell_gaps(units: list[tuple[str, Atom | None]]) -> list[str]:
    """The units' texts, with each cell gap made a tab.

    A cell gap is a word break wider than ``CELL_GAP_HEIGHTS`` between two words of amounts, dates or codes
    ("QX-418", "62"): each holds a digit and no Hebrew letter. Not inside Latin text: a stretch of words
    without Hebrew that holds a Latin word ("Ps 29, 1") keeps one run, whatever its spacing (an OCR layer's
    word boxes can be set far apart)."""
    texts = [u for u, _ in units]
    words: list[tuple[int, int, str]] = []  # [start, end) of each word's units, and its text
    k = 0
    while k < len(units):
        if units[k][0] == " ":
            k += 1
            continue
        j = k
        while j < len(units) and units[j][0] != " ":
            j += 1
        words.append((k, j, "".join(texts[k:j])))
        k = j
    # Letters only: a direction mark (RLM) is not a Hebrew word.
    hebrew = [any(_bidi_type(ch) == "R" and unicodedata.category(ch).startswith("L") for ch in w) for _, _, w in words]
    # Words in a stretch (between Hebrew words) that holds a Latin word.
    in_latin = [False] * len(words)
    i = 0
    while i < len(words):
        if hebrew[i]:
            i += 1
            continue
        j = i
        while j < len(words) and not hebrew[j]:
            j += 1
        if any(_latin_word(words[x][2]) for x in range(i, j)):
            for x in range(i, j):
                in_latin[x] = True
        i = j
    for x in range(len(words) - 1):
        (a0, a1, left_text), (b0, b1, right_text) = words[x], words[x + 1]
        if hebrew[x] or hebrew[x + 1] or in_latin[x]:
            continue
        if not (any(ch.isdigit() for ch in left_text) and any(ch.isdigit() for ch in right_text)):
            continue
        left = [atom for _, atom in units[a0:a1] if atom is not None]
        right = [atom for _, atom in units[b0:b1] if atom is not None]
        if not left or not right:
            continue
        last, first = max(left, key=lambda a: a.x1), min(right, key=lambda a: a.x0)
        if first.x0 - last.x1 > CELL_GAP_HEIGHTS * max(first.height, last.height):
            texts[a1] = "\t"
    return texts


def _cells_follow_page(texts: list[str], types: list[str]) -> bool:
    """Whether a piece of a row split by cell gaps, with no Hebrew, is laid out in the page's direction.

    A table row of codes and amounts ("QX-418", "62", "14.03.2022") in an RTL table has a few Latin
    letters and no Hebrew, which alone would make it an LTR line. Its cells are set in the table's
    direction. It stays LTR when half its cells or more are Latin words (an English table's row).
    """
    if "\t" not in texts or "R" in types:
        return False
    cells = "".join(texts).split("\t")
    latin = sum(any(_latin_word(word) for word in cell.split()) for cell in cells)
    return 2 * latin < len(cells)


def _unreflect_numbers(units: list[tuple[str, Atom | None]], texts: list[str]) -> None:
    # Restore only complete tokens. Keep the actual boxes for geometry and coverage.
    positions: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, (_, atom) in enumerate(units):
        if atom is not None and atom.reflected_number is not None:
            positions[atom.reflected_number].append(index)
    for (_, length), slots in positions.items():
        first, last = slots[0], slots[-1]
        if len(slots) == length == last - first + 1:
            texts[first:last + 1] = reversed(texts[first:last + 1])


def _is_mark(text: str) -> bool:
    return text in (".", ",", ";", ":", "!", "?")


_QUOTES = frozenset("\"'“”‘’«»‹›")


def _hebrew_in_ltr(texts: list[str], types: list[str], resolved: list[str]) -> None:
    """Numbers and brackets beside the Hebrew of a left-to-right line.

    - A number between Hebrew words, or just left of one ("5 לקדה" on the page), belongs to the Hebrew
      phrase and is read after the word on its right: "הדקל 5". Left of the Hebrew, "5 הדקל" looks the same;
      an RTL line already reads the Hebrew first. A list label ("1.") is not such a number.
    - Brackets are shown as they are read. A PDF library may give mirrored characters in a line with
      Hebrew, so their side tells which they are: the one that touches the text on its right opens. A pair
      with only Hebrew in it is part of the phrase when a Hebrew word stands on its right (UAX #9 N0).
    """
    n = len(texts)
    k = n - 1
    while k >= 0:
        if types[k] != "EN":
            k -= 1
            continue
        start = k
        while start > 0 and (types[start - 1] == "EN" or (texts[start - 1] == "-" and start > 1 and types[start - 2] == "EN")):
            start -= 1
        right = k + 1
        while right < n and texts[right] == " ":
            right += 1
        if right < n and resolved[right] == "R" and types[right] in ("R", "EN") and (start == 0 or texts[start - 1] in (" ", "(", ")", "[", "]") or types[start - 1] == "R"):
            for x in range(start, right):
                resolved[x] = "R"
            x = start - 1
            while x >= 0 and types[x] == "N":
                x -= 1
            if x >= 0 and types[x] == "R":
                for y in range(x + 1, start):
                    resolved[y] = "R"
        k = start - 1

    opened: list[int] = []
    for k in range(n):
        if texts[k] not in "()[]{}":
            continue
        after = k + 1
        while after < n and texts[after] in _QUOTES:
            after += 1  # a quote that closes after the bracket is no text for it to open
        right_ink = after < n and texts[after] != " " and not _is_mark(texts[after])
        left_ink = k > 0 and texts[k - 1] != " " and not (right_ink and _is_mark(texts[k - 1]))
        if left_ink == right_ink:
            continue
        pair = next(p for p in ("()", "[]", "{}") if texts[k] in p)
        if right_ink:
            texts[k] = pair[0]
            opened.append(k)
            continue
        texts[k] = pair[1]
        if not opened:
            continue
        first = opened.pop()
        inside = {resolved[x] for x in range(first + 1, k) if types[x] != "N"}
        if texts[first] != pair[0] or inside != {"R"}:
            continue
        after = k + 1
        while after < n and texts[after] == " ":
            after += 1
        if after < n and types[after] == "R":
            resolved[first] = resolved[k] = "R"
        else:
            resolved[first] = resolved[k] = "L"
            x = first - 1
            while x >= 0 and types[x] == "N":
                resolved[x] = "L"
                x -= 1
    for k in range(n):
        if resolved[k] == "R" and texts[k] in "()[]{}":
            pair = next(p for p in ("()", "[]", "{}") if texts[k] in p)
            texts[k] = pair[1 - pair.index(texts[k])]  # the phrase is read from its right end


_INLINE_CALL = re.compile(
    r"[A-Za-z][A-Za-z0-9_.-]*(?:\([A-Za-z0-9][A-Za-z0-9 .,:;/%_+\-]*\)"
    r"|\[[A-Za-z0-9][A-Za-z0-9 .,:;/%_+\-]*\])"
)


def _inline_latin_brackets(units, types, texts, resolved) -> bool:
    """Keep one witnessed Latin identifier and its brackets together visually."""
    changed = False
    i = 0
    while i < len(units):
        if types[i] in ("R", "S"):
            i += 1
            continue
        j = i + 1
        while j < len(units) and types[j] not in ("R", "S"):
            j += 1
        if (i > 0 and j < len(units) and types[i - 1] == types[j] == "R"
                and units[i][0] == units[j - 1][0] == " "):
            visible = _witnessed_latin_call(units[i + 1:j - 1])
            if visible is not None:
                texts[i + 1:j - 1] = visible
                resolved[i + 1:j - 1] = ["L"] * len(visible)
                changed = True
        i = j
    return changed


def _witnessed_latin_call(units):
    run = units[0][1].run if units and units[0][1] is not None else (0, 0)
    if not run[0]:
        return None
    chars = []
    for text, atom in units:
        if atom is None or atom.run != run or len(text) != 1:
            return None
        if text in "()[]":
            if atom.pdf_punctuation not in _SUB_LEVEL_PAIRS[text]:
                return None
            text = other_of_pair(atom.pdf_punctuation)
        chars.append(text)
    return chars if _INLINE_CALL.fullmatch("".join(chars)) else None


def _hebrew_segments(texts: list[str], types: list[str]) -> list[bool]:
    """For each unit, whether the piece of the line it is in (between cell gaps) holds a Hebrew letter."""
    out = [False] * len(texts)
    start = 0
    for end in [k for k, t in enumerate(types) if t == "S"] + [len(texts)]:
        has = any(types[k] == "R" and any(unicodedata.category(ch).startswith("L") for ch in texts[k]) for k in range(start, end))
        for k in range(start, end):
            out[k] = has
        start = end + 1
    return out


def _between_references(texts: list[str], types: list[str], k: int) -> bool:
    """Whether the space and the comma or semicolon at ``k`` part two Latin references of a right-to-left list: "Elm v.
    Oak; Ash v. Fir" is shown as "Ash v. Fir ;Elm v. Oak", the mark touching the reference on its right with its space
    on the left. Not in a formula (its letters are spaced otherwise), nor inside a bracket pair ("(Paper 109 ,2019)"), nor
    after a bracket opened in the Hebrew text ("Elm) ;Ash :להלן)"): a right-to-left list has it on the other side of "Elm"."""
    n = len(texts)
    if not (0 < k < n - 2 and texts[k] == " " and texts[k + 1] in (",", ";") and texts[k + 2] != " "):
        return False
    start, end = k, k + 2
    while start > 0 and types[start - 1] not in ("R", "S"):
        start -= 1
    while end < n and types[end] not in ("R", "S"):
        end += 1
    left, right = "".join(texts[start:k]), "".join(texts[k + 2:end])
    if not (re.search(r"\w", left) and re.search(r"\w", right)) or re.search("[\U0001d400-\U0001d7ff]", left + right):
        return False
    if left[-1] in "()[]":
        pair = "()" if left[-1] in "()" else "[]"
        if sum(ch in pair for ch in left) % 2:
            return False
    if right[0] in _BRACKETS:
        return True
    return not any(_open_at_end(left, *pair) and _open_at_end(right[::-1], *pair[::-1]) for pair in ("()", "[]"))


def _open_at_end(text: str, opening: str, closing: str) -> bool:
    """Whether a bracket of ``text`` is still open where it ends."""
    depth = 0
    for ch in reversed(text):
        depth += (ch == opening) - (ch == closing)
        if depth > 0:
            return True
    return False


def _wraps_line(texts: list[str], types: list[str], start: int, end: int) -> bool:
    """Whether the mark at the left end of a Latin run is the Hebrew text's: the quotes round all of the run, or a
    bracket with no partner in it ("(להלן: Elm); Ash" is shown as "Ash ;(Elm :להלן)")."""
    mark, rest = texts[start], texts[start + 1:end]
    if mark in _QUOTES:
        last = max(x for x in range(start, end) if types[x] in ("L", "EN"))
        return any(text in _QUOTES for text in texts[last + 1:end]) and not any(text in _QUOTES for text in texts[start + 1:last])
    pair = next((pair for pair in ("()", "[]") if mark in pair), None)
    return pair is not None and not any(text in pair for text in rest)


# A range of numbers and then a capital letter, or a range of them, as shown (``repairs.ocr_range_order`` on scans).
_RANGE_AND_LETTER = re.compile(r"(?P<high>[0-9]{1,4})[-\u2010-\u2014](?P<low>[0-9]{1,4}) +[A-Z](?:[-\u2010-\u2014][A-Z])?")


def _code_from_right(texts: list[str]) -> list[int] | None:
    """The units of a code that a right-to-left column shows from its right end, in the order they are read, or None. "A 11–14"
    is shown as "14–11 A" with no Hebrew beside it. The numbers tell: a range shown left to right starts with the lower one.
    Numbers of different lengths may be one number with a suffix ("1234-5 B"), and stay."""
    if any(len(text) != 1 for text in texts):
        return None
    match = _RANGE_AND_LETTER.fullmatch("".join(texts))
    if match is None or len(match["high"]) != len(match["low"]) or int(match["high"]) <= int(match["low"]):
        return None
    dash, gap = match.end("high"), match.end("low")
    letter = next(k for k in range(gap, len(texts)) if texts[k] != " ")
    return [*range(letter, len(texts)), *range(gap, letter), *range(dash + 1, gap), dash, *range(dash)]


def _references_in_order(texts: list[str], types: list[str]) -> list[int]:
    """The units of a line with no Hebrew in the order they are read, when it is a right-to-left list of references
    (``_between_references``). Each reference is read as it is shown; only their order changes."""
    n = len(texts)
    order: list[int] = []
    end = n
    for k in range(n - 3, 0, -1):
        if "L" in types and not {"R", "S"} & set(types) and _between_references(texts, types, k):
            # "Elm);" that ends a bracket opened in the line before is shown as ";(Elm".
            closed = texts[k + 2] in "()[]" and _wraps_line(texts, types, k + 2, end)
            order += [*range(k + 2 + closed, end), *range(k + 2, k + 2 + closed), k + 1, k]
            end = k
    if not order:
        return list(range(n))
    # The full stop or semicolon at the left end is the list's last mark.
    first = 1 if texts[0] in (".", ";", ",") and n > 1 and texts[1] != " " else 0
    return order + [*range(first, end), *range(first)]


def _split_at_commas(texts: list[str], types: list[str], lead: bool) -> set[int]:
    """Part what comes before a comma in a right-to-left line from what comes after it: "14:30, USB-C" is shown as
    "USB-C ,14:30", the comma touching the number on its right with its space on the left. No left-to-right text is
    spaced so. The space and the comma become units of the line's direction in ``types``, so the number and the words
    are two runs, with the brackets of each its own. Returns where the marks start that belong to the left run: those
    between it and the comma ("Why Now? ;12": the words go on in the next line), and a bracket after it ("[2020] QB 5").
    ``lead``: the line goes on with a Latin reference from the line before it, which then ends at such a comma."""
    n = len(texts)
    marks: set[int] = set()
    references = {k for k in range(1, n - 2) if _between_references(texts, types, k)}
    parted: list[tuple[int, int, int, int, bool]] = []
    for k in range(n - 3, 0, -1):  # from the line's start, so that a run ends where the next one begins
        if not (texts[k] == " " and texts[k + 1] in (",", ";") and types[k + 1] == "N"):
            continue
        a, b = k - 1, k + 2
        while a >= 0 and types[a] == "N":
            a -= 1
        while b < n and types[b] == "N" and (texts[b] in _BRACKETS or texts[b] in _QUOTES or unicodedata.category(texts[b][:1]) == "Sc"
                                             or (texts[b] == " " and b > k + 2)):
            b += 1
        if a < 0 or b == n or types[a] in ("R", "S") or not (types[b] == "EN" or texts[b] == "§" or (types[b] == "L" and k in references)):
            continue
        end = b
        while end < n and types[end] not in ("R", "S"):
            end += 1
        # A page and its year at the line's start ("975 (1933)") end a Latin reference too.
        latin = "L" in types[b:end] or (end == n and (lead or bool(_PAGE_AND_YEAR.fullmatch("".join(texts[b:n]).strip()))))
        between = texts[a + 1:k]
        if types[a] == "EN" and types[b] != "L" and (
                latin or ("".join(texts[a - 1:a] + between[:1]) in ("()", ")(") and types[a - 2:a - 1] == ["EN"])):
            continue  # "Family, 1(2) ,259": one reference with a space out of its place
        if texts[b] == "§":
            types[b] = "L"  # "§ 951" is read as it is shown
        types[k] = types[k + 1] = "R"
        parted.append((k, a, b, end, latin))
    for k, a, b, end, latin in reversed(parted):
        between = texts[a + 1:k]
        start = a
        while start >= 0 and types[start] not in ("R", "S"):
            start -= 1
        if "L" in types[start + 1:a + 1]:
            # Not the right one of two marks round the words ('"ArtLab" ,(2006)'): that pair is the line's.
            first = next(x for x in range(start + 1, a + 1) if types[x] in ("L", "EN"))
            if not (between and any(texts[k - 1] in kind and any(text in kind for text in texts[start + 1:first])
                                    and not any(text in kind for text in texts[first:k - 1])
                                    for kind in (_QUOTES, "()", "[]"))):
                marks.add(a + 1)
        elif between == ["-"]:
            marks.add(a + 1)  # a range that goes on in the next line ("29-")
        if latin and end == n:
            # The end of a Latin reference from the line before ("410 U.S. 113 (1973)"): all of it is read as shown.
            pair = [x for x in range(k + 2, n) if texts[x] in _SUB_LEVEL_PAIRS]
            if len(pair) == 2 and _SUB_LEVEL_PAIRS[texts[pair[0]]] == _SUB_LEVEL_PAIRS[texts[pair[1]]]:
                texts[pair[0]], texts[pair[1]] = _SUB_LEVEL_PAIRS[texts[pair[0]]]
            types[k + 2:n] = ["L" if kind == "N" else kind for kind in types[k + 2:n]]
        elif latin and not _wraps_line(texts, types, k + 2, end):
            marks.add(k + 2)
        elif not latin:
            for dash in range(b + 1, end - 1):
                if texts[dash] in _NEUTRAL_DASHES and types[dash - 1] == types[dash + 1] == "EN":
                    first = re.search(r"\d+$", "".join(texts[b:dash]))
                    last = re.match(r"\d+", "".join(texts[dash + 1:end]))
                    if first and last and int(first.group()) < int(last.group()):
                        types[dash] = "EN"  # a range whose lower number stands left was set left to right
    return marks


def logical_text(component: list[Atom], page_rtl: bool = True, latin_lead: bool = False,
                 *, punctuation: dict[int, str] | None = None, brackets: dict[int, str] | None = None,
                 ltr: bool = False, inline_brackets: bool = False) -> tuple[str, str, list[str]]:
    """Inverse bidi for one visual line segment: (text, direction, flags). ``latin_lead``: the line
    continues a Latin reference from the line before it in its paragraph or cell. ``ltr``: the line is
    known to run left to right (``_english_lines``)."""
    flags: list[str] = []
    units = _units(component, flags)
    texts = _cell_gaps(units)
    # Tesseract's invisible reflected number objects have logical text but RTL coordinates.
    # Present those tokens in the usual LTR visual order before applying inverse bidi.
    if any(atom.reflected_number is not None for atom in component):
        _unreflect_numbers(units, texts)
    # A cell gap is a segment separator: it and its neighbours take the line's direction (UAX #9 L1).
    types = ["S" if u == "\t" else _unit_type(u) for u in texts]
    n = len(texts)
    # W4: a single , . : / - + between digits joins the number. W5: % ₪ next to digits.
    for i in range(n):
        if types[i] == "N" and 0 < i < n - 1 and texts[i] in _NUMBER_SEPARATORS and types[i - 1] == "EN" and types[i + 1] == "EN":
            types[i] = "EN"
    for i in range(n):
        if types[i] == "N" and all(unicodedata.bidirectional(ch) == "ET" for ch in texts[i]):
            if (i > 0 and types[i - 1] == "EN") or (i + 1 < n and types[i + 1] == "EN"):
                types[i] = "EN"
    rtl = not ltr and line_is_rtl("".join(texts), page_rtl)
    if not rtl and not ltr and page_rtl and _cells_follow_page(texts, types):
        rtl = True
    base = "R" if rtl else "L"
    if rtl:
        # "2½" is shown as "½2" (a fraction is a neutral, and turns with the line) or, by some programs, as "2½". It is the
        # number and then its fraction either way.
        for i, text in enumerate(texts):
            if text in FRACTIONS and types[i] == "N":
                around = [next((types[k] for k in way if types[k] in ("L", "R", "EN")), "R") for way in (range(i - 1, -1, -1), range(i + 1, n))]
                if i > 0 and types[i - 1] == "EN":
                    types[i] = "EN"
                elif around != ["L", "L"]:
                    types[i] = "R"
    hebrew = _hebrew_segments(texts, types)
    latin_marks = _split_at_commas(texts, types, latin_lead) if rtl else set()
    # Neutrals between two LTR units (Latin or number) join them; otherwise base.
    ltr_like = [("L" if t in ("L", "EN") else t) for t in types]
    resolved = list(ltr_like)
    i = 0
    while i < n:
        if ltr_like[i] != "N":
            i += 1
            continue
        j = i
        while j < n and ltr_like[j] == "N":
            j += 1
        left = ltr_like[i - 1] if i > 0 else base
        # A line that continues a Latin reference starts (at its right end) inside that Latin run.
        right = ltr_like[j] if j < n else ("L" if rtl and latin_lead else base)
        side = left if left == right else base
        if i in latin_marks:
            side = "L"
        elif rtl and i > 0 and j < n and types[i - 1] == "EN" and types[j] == "EN" and texts[i] == " ":
            # Two numbers apart in an RTL line, the space on the left of what lies between them: the
            # layout of an RTL paragraph ("1, 2" is shown as "2 ,1"; a section number and a note mark,
            # "1.2. 1", as "1 .1.2"). Numbers act as R on neutrals (UAX #9 N1), so they are two runs.
            # Punctuation that touches the left number ("1, 2" drawn left to right) keeps one run.
            side = base
        elif (rtl and i > 0 and j < n and types[i - 1] == "EN" and types[j] == "EN" and any(texts[k] in _BRACKETS for k in range(i, j))
              and not _latin_around(types, texts, i, j, latin_lead)):
            # A bracket between two numbers in an RTL line: "11(5)" is shown as "(5)11". A bracket pair
            # takes the paragraph's direction when it holds a number (UAX #9 N0, numbers counting as R),
            # so the brackets are not part of either number's run. Not inside a Latin run ("Article
            # 76(1)", "§75(1)"): there the numbers belong to the Latin text's own left-to-right order.
            side = base
        elif (rtl and j == i + 1 and i > 0 and j < n and types[i - 1] == "EN" and types[j] == "EN" and texts[i] in _NEUTRAL_DASHES
              and hebrew[i] and not _latin_around(types, texts, i, j, latin_lead)):
            # A dash between two numbers in a Hebrew line ("2020–2025" is shown as "2025–2020"): the dash takes the
            # line's direction (UAX #9 N1, numbers counting as R), so the numbers are two runs, read right to left.
            side = base
        for k in range(i, j):
            resolved[k] = side
        i = j
    if rtl:
        runs = [atom.run if atom is not None else (0, 0) for _, atom in units]
        resolve_formulas(texts, types, resolved, runs)
        _latin_brackets(units, texts, types, resolved, latin_lead)
        resolve_formulas(texts, types, resolved, runs)  # they are settled, whatever stands beside them
    elif "R" in types and "L" in types:
        _hebrew_in_ltr(texts, types, resolved)
    if rtl and inline_brackets and _inline_latin_brackets(units, types, texts, resolved):
        flags.append("pdf_inline_brackets_witnessed")
    order = list(range(n))
    if page_rtl and not rtl and not ltr:
        order = _code_from_right(texts) or _references_in_order(texts, types)
    run_type = "L" if rtl else "R"
    if rtl:
        order.reverse()
        resolved_in_order = [resolved[k] for k in order]
    else:
        resolved_in_order = list(resolved)
    out: list[int] = []
    k = 0
    while k < n:
        if resolved_in_order[k] != run_type:
            out.append(order[k])
            k += 1
            continue
        m = k
        while m < n and resolved_in_order[m] == run_type:
            m += 1
        run = order[k:m][::-1]
        if rtl:
            run_types = {types[x] for x in run}
            has_gap = any(texts[x] == " " for x in run)
            if "L" in run_types and "EN" in run_types and has_gap:
                flags.append("bidi_ambiguous_ltr_run")
        else:
            # A number inside a Hebrew phrase keeps its own left-to-right order.
            a = 0
            while a < len(run):
                b = a
                while b < len(run) and (types[run[b]] == "EN" or (texts[run[b]] == "-" and 0 < b < len(run) - 1 and types[run[b - 1]] == types[run[b + 1]] == "EN")):
                    b += 1
                run[a:b] = run[a:b][::-1]
                a = max(b, a + 1)
        out.extend(run)
        k = m
    for atom in component:
        atom.settled_seen = False  # of an earlier reading, perhaps in another line
    settled = _same_name_pair(out, texts, units) if rtl else ()
    joined = "".join(texts[x] for x in out).replace("\t", " ")
    text = joined.strip()
    if punctuation is not None:
        position = len(joined.lstrip()) - len(joined)
        pure_rtl = rtl and not latin_lead and not set(types) & {"L", "EN", "S"}
        for x in out:
            atom = units[x][1]
            if x in settled and 0 <= position < len(text):
                punctuation[position] = texts[x]  # right as it is: a repair of the document's brackets does not turn it again
            elif atom is not None and atom.pdf_punctuation is not None and len(texts[x]) == 1 and 0 <= position < len(text):
                # The witness is the mark of a right-to-left run; in a left-to-right one it is as shown.
                mark = atom.pdf_punctuation if resolved[x] != "L" and (rtl or "R" in types) else other_of_pair(atom.pdf_punctuation)
                if not rtl and (atom.text in PDF_SIGN_PAIRS or "R" in types):
                    # Also with no Hebrew beside it: a font that a right-to-left line used first can call "<" by the name of ">".
                    if atom.text in PDF_SIGN_PAIRS:  # a mixed line's brackets are settled in _hebrew_in_ltr
                        punctuation[position] = mark
                elif rtl and (atom.text in PDF_SIGN_PAIRS or pure_rtl or atom.text in "“”"):
                    punctuation[position] = atom.pdf_punctuation if atom.text in "“”" else mark
                elif brackets is not None and atom.text in "()[]":
                    # Its run's direction is less sure beside numbers and Latin letters: for the line as a whole to confirm.
                    brackets[position] = mark
            position += len(texts[x])
    if rtl and any(ch in _BRACKETS for ch in text):
        # Whether the layer maps mirrored bracket glyphs to the logical character is producer-specific.
        flags.append("rtl_brackets_unverified")
    return text, ("rtl" if rtl else "ltr"), flags


def _same_name_pair(out: list[int], texts: list[str], units: list[tuple[str, Atom | None]]) -> tuple[int, ...]:
    """The two brackets of a right-to-left line that a producer names by one character ("]לוח Bridge A-2]" for
    "[לוח Bridge A-2]"): the first in reading order opens and the last closes. The only two in the line, no glyph
    evidence for either (seen after the line was first built, it must agree), the first with a space or the line's start before it and text straight after it, the last
    with text straight before it and a space, a mark or the line's end after it, and words between them: a pair of
    list labels ("א) ... ב)") hugs its text on its left side only. Changes ``texts`` and returns the units it settled."""
    slots = [k for k, x in enumerate(out) if len(texts[x]) == 1 and texts[x] in "()[]"]
    if len(slots) != 2 or texts[out[slots[0]]] != texts[out[slots[1]]]:
        return ()
    pair = [units[out[k]][1] for k in slots]
    if any(atom is None or atom.pdf_punctuation and not atom.settled for atom in pair):
        return ()
    a, b = slots
    around = [texts[x] for x in out]
    before = around[a - 1] if a else " "
    after = around[b + 1] if b + 1 < len(out) else " "
    inside = "".join(around[a + 1:b])
    if not (b - a > 2 and before in (" ", "\t") and around[a + 1] not in (" ", "\t") and around[b - 1] not in (" ", "\t")
            and (after in " .,;:!?\t") and any(ch.isalnum() for ch in inside)):
        return ()
    opener, closer = _SUB_LEVEL_PAIRS[texts[out[a]]]
    if any(atom.pdf_punctuation not in (None, mark) for atom, mark in zip(pair, (opener, closer))):
        return ()
    texts[out[a]], texts[out[b]] = opener, closer
    for atom in pair:
        atom.settled, atom.settled_seen = True, atom.pdf_punctuation is not None
    return out[a], out[b]


def short_paired_rows(rows: list[list[BuiltLine]]) -> bool:
    """A producer can draw pairs of short fields one row at a time."""
    if len(rows) < 4 or any(len(row) != 2 or any(len(line.text.split()) > 4 for line in row) for row in rows):
        return False
    extents = []
    for row in rows:
        indices = [a.index for line in row for a in line.atoms if not a.is_space]
        extents.append((min(indices), max(indices)))
    return all(upper[1] < lower[0] for upper, lower in zip(extents, extents[1:]))


def clear_two_column_gutter(rendered_rows: list[list[BuiltLine]], median_height: float) -> bool:
    """A stable full-page two-column grid (still unverified)."""
    if len(rendered_rows) < 2 or any(len(row) != 2 for row in rendered_rows):
        return False
    tolerance = max(COLUMN_GAP_MIN, median_height * COLUMN_GAP_HEIGHTS)
    for slot in range(2):
        centers = [(row[slot].bbox[0] + row[slot].bbox[2]) / 2 for row in rendered_rows]
        if max(centers) - min(centers) > tolerance:
            return False
    # A stable gap also occurs in short fields. Let the row reader handle them.
    return not short_paired_rows(rendered_rows)


def _number_follows_latin(types: list[str], texts: list[str], index: int) -> bool:
    """Whether the number word that holds ``index`` comes straight after Latin letters, with only spaces
    and neutral marks between (a running number of a Latin clause, not a list label at the line's end)."""
    k = index
    while k > 0 and types[k - 1] in ("EN", "N") and texts[k - 1] != " ":
        k -= 1
    k -= 1
    while k >= 0 and (types[k] == "N" or texts[k] == " "):
        k -= 1
    return k >= 0 and types[k] == "L"


def _side_marks(component: list[Atom]) -> list[str]:
    """What the marks of a line that mixes scripts say of its direction: "L" (left to right), "R" (right to left).

    A full stop or comma between the two scripts, or at the line's end, stands at the side where the text
    before it ends: right of it in a left-to-right line ("group, לחנה תניג, sent"), left of it in a
    right-to-left one. Inside one script's text it says nothing: it goes with that text's own order. "r" is
    the weaker "R" of a Hebrew phrase that reaches the line's right end, which a line break can cut at its
    comma; the same for Latin text at the left end of a Hebrew line is no evidence. A mark that stands apart from
    both its neighbours, as in a justified line, does not say "L". One at the line's right end says it twice.
    """
    units = _units(component)
    texts = [text for text, _ in units]
    types = [_unit_type(text) for text in texts]
    n = len(texts)

    def strong(index: int, step: int, word: bool) -> int | None:
        while 0 <= index < n and not (word and texts[index] == " "):
            if types[index] != "N":
                return index
            index += step
        return None

    found: list[str] = []
    for k in range(n):
        if not _is_mark(texts[k]):
            continue
        left_ink, right_ink = k > 0 and texts[k - 1] != " ", k + 1 < n and texts[k + 1] != " "
        if left_ink == right_ink or (left_ink and _is_mark(texts[k - 1])) or (right_ink and _is_mark(texts[k + 1])):
            continue
        step = -1 if left_ink else 1
        near, far = strong(k + step, step, True), strong(k - step, -step, False)
        if near is None and left_ink and k > 1 and texts[k - 2] == " " and unicodedata.category(texts[k - 1]) == "Sc":
            # "84.90 ₪." : a currency sign between the number and the full stop at the line's right end.
            near = strong(k - 2, -1, False)
            if near is not None and types[near] == "EN" and far is None and _number_follows_latin(types, texts, near):
                found += ["L", "L"]
            continue
        if near is None:
            continue
        beside, beyond = types[near], types[far] if far is not None else ""
        if left_ink:
            mark, word = units[k][1], units[k - 1][1]
            if mark is None or word is None or mark.x0 - word.x1 > TOUCHING * max(mark.height, word.height):
                continue
            if not beyond:
                # Not a list label at a line's right end ("1.", "A.").
                if beside == "R" or (beside == "L" and near > 0 and types[near - 1] == "L"):
                    found += ["L", "L"]
                elif beside == "EN" and _number_follows_latin(types, texts, near):
                    # "... at 10:26." ends at the right: the number belongs to the Latin text before it.
                    found += ["L", "L"]
            elif (beside, beyond) == ("R", "L") or ((beside, beyond) == ("L", "R") and "R" in types[:near]):
                found.append("L")
        elif not beyond or (beside, beyond) == ("L", "R"):
            found.append("R")
        elif beside == "R" and beyond in ("L", "EN"):
            found.append("R" if texts[k] == ":" or "L" in types[near:] else "r")
    return found


TOUCHING = 0.1  # letter heights: a mark this close to a letter belongs to its word


def _ends_at_right(component: list[Atom]) -> bool:
    """Whether a line with Latin text has its last mark at its right end."""
    texts = [text for text, _ in _units(component)]
    while texts and texts[-1] in ("\"", "'", ")", "”", "’"):
        texts.pop()
    return len(texts) > 2 and texts[-1] in (".", "!", "?", ":") and texts[-2] not in (" ", ".") and any(_unit_type(t) == "L" for t in texts)


SAME_SIZE = 1.15  # two lines of one paragraph differ at most by this factor in height
RAGGED = 1.5  # line heights: the edge where lines end this far apart is the one they end at
ALIGNED = 0.4  # line heights: the edge where they start


def _english_lines(lines: list[BuiltLine], ltr_document: bool) -> list[BuiltLine]:
    """The lines with both scripts that were taken as right to left and run left to right.

    A page with a Hebrew letter makes every line with Hebrew letters an RTL one, which is right in a Hebrew
    document: an English name there does not turn a line. It is wrong for an English sentence with a Hebrew
    name in it. The line stays RTL unless something says otherwise. Evidence for RTL wins, then evidence for LTR:

    1. a mark that stands where an RTL line has it (``_side_marks``): RTL;
    2. the paragraph's lines start at the right and end unevenly at the left: RTL, but for an English document's line
       whose marks say LTR;
    3. its marks say LTR: LTR. With a Hebrew line in the paragraph of a Hebrew document, one mark inside the line is not enough;
    4. the paragraph's lines start at the left, end unevenly at the right, and its last full stop is at the right: LTR;
    5. a Hebrew line in its paragraph: RTL;
    6. the document is an English one (``ltr_document``) and so is the page: LTR. Else RTL.

    The line must also be mostly English: twice the Latin letters of the Hebrew ones in a Hebrew document, as many in an
    English document or beside a line of English text. Beside such a line, marks that say left to right are enough.
    """
    if not any(line.direction == "rtl" for line in lines):
        return []
    letters = []
    for line in lines:
        kinds = [_bidi_type(ch) for atom in line.atoms for ch in atom.text[:1]]
        letters.append((kinds.count("R"), kinds.count("L")))
    candidates = [i for i, (hebrew, latin) in enumerate(letters) if hebrew and latin and lines[i].direction == "rtl"]
    if not candidates:
        return []
    if sum(hebrew for hebrew, _ in letters) > sum(latin for _, latin in letters):
        ltr_document = False  # a Hebrew page in it
    median = statistics.median(line.bbox[3] - line.bbox[1] for line in lines)
    left_margin, right_margin = min(line.bbox[0] for line in lines), max(line.bbox[2] for line in lines)

    def neighbour(i: int, step: int) -> int | None:
        line, best, best_gap = lines[i], None, PARAGRAPH_GAP * median
        height = line.bbox[3] - line.bbox[1]
        for j, other in enumerate(lines):
            if j == i or other.row == line.row or (other.row > line.row) != (step > 0):
                continue
            gap = other.bbox[1] - line.bbox[3] if step > 0 else line.bbox[1] - other.bbox[3]
            other_height = other.bbox[3] - other.bbox[1]
            if (-0.5 * median <= gap <= best_gap and min(line.bbox[2], other.bbox[2]) > max(line.bbox[0], other.bbox[0])
                    and max(height, other_height) <= SAME_SIZE * min(height, other_height)):
                best, best_gap = j, gap
        return best

    marks: dict[int, list[str]] = {}

    def marks_of(i: int) -> list[str]:
        if i not in marks:
            marks[i] = _side_marks(lines[i].atoms)
        return marks[i]

    def hebrew_line(i: int) -> bool:
        hebrew, latin = letters[i]
        return hebrew > latin and not (latin and "L" in marks_of(i))

    out = []
    for i in candidates:
        hebrew, latin = letters[i]
        paragraph, beside_hebrew, english_beside = [i], False, 0
        for step in (-1, 1):
            j = neighbour(i, step)
            if j is not None and letters[j][1] >= max(4, 4 * letters[j][0]):
                english_beside += 1
            while j is not None and j not in paragraph:
                if hebrew_line(j):
                    beside_hebrew = True
                    break
                paragraph.append(j)
                j = neighbour(j, step)
        paragraph.sort(key=lambda j: lines[j].row)
        lefts, rights = [lines[j].bbox[0] for j in paragraph], [lines[j].bbox[2] for j in paragraph]
        starts_left = starts_right = ends_left = False
        if len(paragraph) > 1:
            # The first line may be indented.
            rest = slice(1, None) if len(paragraph) > 2 else slice(None)
            starts_left = max(lefts[rest]) - min(lefts[rest]) <= ALIGNED * median and max(rights) - min(rights) > RAGGED * median
            starts_right = max(rights[rest]) - min(rights[rest]) <= ALIGNED * median and max(lefts) - min(lefts) > RAGGED * median
            starts_left, starts_right = starts_left and not starts_right, starts_right and not starts_left
            # A full stop at the left end of one of its lines is the end of an RTL sentence, wherever the paragraph is set.
            ends_left = any("R" in marks_of(j) for j in paragraph)
            # An RTL paragraph can be set at the left margin: the paragraph's last full stop must be on the right.
            starts_left = starts_left and _ends_at_right(lines[paragraph[-1]].atoms)
        elif len(lines) > 1:
            starts_right = right_margin - rights[0] <= ALIGNED * median and lefts[0] - left_margin > RAGGED * median
        said = marks_of(i)
        mostly = latin >= hebrew if ltr_document or english_beside or (said.count("L") >= 2 and "R" not in said) else latin >= 2 * hebrew
        if not mostly and not (english_beside and "L" in said):
            continue
        if "R" in said or ("r" in said and not (ltr_document and english_beside)):
            continue
        if starts_right and not (ltr_document and "L" in said):  # an English letter may be set at the right margin
            continue
        if beside_hebrew and not starts_left and not ltr_document and said.count("L") < 2:
            continue
        if "L" not in said:
            if ends_left or (beside_hebrew and not starts_left):
                continue
            if not (starts_left and english_beside) and not ltr_document:
                continue
        out.append(lines[i])
    return out


def build_lines(atoms: list[Atom], rtl: bool | None = None, default_rtl: bool | None = None,
                *, column_gap: float | None = None, ltr_document: bool = False) -> PageLines:
    """Lines in reading order, with the page's reading-order flags.

    ``selection_safe`` says when a geometric reading order may be used without review: every atom has
    valid geometry and no unresolved column structure was seen.
    """
    valid = [a for a in atoms if a.x1 >= a.x0 and a.y1 >= a.y0 and a.height > 0]
    invalid = len(atoms) - len(valid)
    ink = [a for a in valid if not a.is_space]
    if not ink:
        return PageLines([], ["reading_order_no_usable_characters"] if atoms else [], False, False, False)
    median_height = statistics.median(a.height for a in ink)
    # ``rtl`` gives the base direction when the caller knows it (a table cell takes the document's).
    # ``default_rtl`` is the document's direction, for a band with no Hebrew letter whose words are mostly
    # amounts, dates and codes: it is laid out in the document's direction (an RTL table's all-number
    # rows came out with their cells in reverse order, and one Latin code among them flipped the band).
    if rtl is not None:
        page_rtl = rtl
    elif default_rtl is not None and _follows_document(ink):
        page_rtl = default_rtl
    else:
        page_rtl = is_rtl("".join(a.text for a in ink))
    built_rows: list[list[BuiltLine]] = []
    for row_index, row in enumerate(rows(valid, median_height)):
        comps = components(row, median_height, column_gap=column_gap)
        # Column direction follows the page script.
        comps.sort(key=lambda c: max(a.x1 for a in c), reverse=page_rtl)
        rendered: list[BuiltLine] = []
        for slot, comp in enumerate(comps):
            text, direction, flags = logical_text(comp, page_rtl)
            ink_atoms = [a for a in comp if not a.is_space]
            bbox = [
                min(a.x0 for a in ink_atoms),
                min(a.y0 for a in ink_atoms),
                max(a.x1 for a in ink_atoms),
                max(a.y1 for a in ink_atoms),
            ]
            rendered.append(BuiltLine(text, bbox, direction, comp, flags, row_index, slot, any(a.settled_seen for a in comp)))
        if rendered:
            built_rows.append(rendered)
    for line in _english_lines([line for row in built_rows for line in row], ltr_document or rtl is False or default_rtl is False):
        line.text, line.direction, line.flags = logical_text(line.atoms, page_rtl, ltr=True)
    if page_rtl:
        _end_left_to_right_paragraphs(built_rows)
    has_columns = any(len(row) > 1 for row in built_rows)
    clear_two = has_columns and clear_two_column_gutter(built_rows, median_height)
    if clear_two:
        lines = [row[slot] for slot in range(2) for row in built_rows]
    else:
        lines = [line for row in built_rows for line in row]
    flags: list[str] = []
    if invalid:
        flags.append("reading_order_invalid_geometry")
    if has_columns:
        flags.append("reading_order_column_major_unverified" if clear_two else "reading_order_unresolved_columns")
    return PageLines(lines, flags, invalid == 0 and not has_columns, has_columns, clear_two)


PARAGRAPH_WORDS = 3


def _end_left_to_right_paragraphs(built_rows: list[list[BuiltLine]]) -> None:
    """A line with no letters ("1995.") takes the page's direction. Under a line of left-to-right text, short and at its
    left edge, it ends that paragraph: a right-to-left one would end at the right."""
    for (above, *more), (line, *others) in zip(built_rows, built_rows[1:]):
        height = line.bbox[3] - line.bbox[1]
        if (more or others or above.direction != "ltr" or line.direction != "rtl" or any(ch.isalpha() for ch in line.text)
                or len(above.text.split()) < PARAGRAPH_WORDS or line.bbox[1] - above.bbox[3] > 1.5 * height
                or abs(line.bbox[0] - above.bbox[0]) > 0.5 * height or above.bbox[2] - line.bbox[2] < 3 * height):
            continue
        line.text, line.direction, line.flags = logical_text(line.atoms, False)


def carry_latin_context(lines: list[BuiltLine]) -> None:
    """Re-read an RTL line that continues a Latin reference from the line before it (a paragraph's or
    a table cell's): "(Art. 76(2))" wrapped in a narrow cell leaves "76(2))" alone on a line with no
    Latin letter, where the bracket rules for Hebrew text would apply."""
    from heocr.repairs import continues_latin

    for previous, line in zip(lines, lines[1:]):
        if line.direction == "rtl" and continues_latin(previous.text):
            text, _, flags = logical_text(line.atoms, True, latin_lead=True)
            line.settled_seen = any(a.settled_seen for a in line.atoms)
            if text != line.text:
                line.text, line.flags = text, flags


def paragraphs(page: PageLines) -> list[list[BuiltLine]]:
    """Group consecutive lines into paragraphs by vertical gap, column slot and direction."""
    if not page.lines:
        return []
    heights = [line.bbox[3] - line.bbox[1] for line in page.lines]
    median = statistics.median(heights) if heights else 0.0
    groups: list[list[BuiltLine]] = [[page.lines[0]]]
    for line in page.lines[1:]:
        previous = groups[-1][-1]
        gap = line.bbox[1] - previous.bbox[3]
        overlap = min(line.bbox[2], previous.bbox[2]) - max(line.bbox[0], previous.bbox[0])
        same_flow = (
            page.has_columns is False or page.clear_two_columns
        ) and line.slot == previous.slot
        if (
            not same_flow
            or gap < -0.5 * median
            or gap > PARAGRAPH_GAP * median
            or overlap <= 0
            or line.direction != previous.direction
        ):
            groups.append([line])
        else:
            groups[-1].append(line)
    groups = [part for group in groups for part in _split_at_indents(group, median)]
    for group in groups:
        carry_latin_context(group)
    return groups


# A first line set in from its column's start edge by this many median line heights starts a paragraph (an indent of
# an em or more, short of a centred line).
INDENT_MIN, INDENT_MAX = 0.8, 5.0
EDGE_SLACK = 0.3  # a line within this many line heights of an edge reaches it
SHORT_OF_EDGE = 1.0  # a paragraph's last line stops at least this many line heights short of the far edge
_SENTENCE_END = re.compile(r"[.:!?;\u05c3][\"'\u05f4\u201d)\]]*$")


def _split_at_indents(group: list[BuiltLine], median: float) -> list[list[BuiltLine]]:
    """Split a gap-grouped run of lines where a paragraph starts with a first-line indent and no wider gap.

    Line i starts a paragraph only when everything says so: it is set in from the column's start edge by an indent,
    it runs to the far edge (it is not a short or centred line), the next line starts back at the start edge (it is not
    a quote or a list item's run-over lines), and the line before it ends a sentence short of the far edge."""
    if len(group) < 3 or median <= 0 or len({line.direction for line in group}) != 1:
        return [group]
    rtl = group[0].direction == "rtl"
    starts = [line.bbox[2] if rtl else line.bbox[0] for line in group]
    ends = [line.bbox[0] if rtl else line.bbox[2] for line in group]
    start_edge, far_edge = statistics.median(starts), statistics.median(ends)
    sign = 1.0 if rtl else -1.0  # how far a start lies inside the edge, in reading direction
    inset = [sign * (start_edge - start) for start in starts]
    short = [sign * (end - far_edge) for end in ends]
    out: list[list[BuiltLine]] = [[group[0]]]
    for i in range(1, len(group)):
        if (i + 1 < len(group)
                and INDENT_MIN * median <= inset[i] <= INDENT_MAX * median
                and short[i] <= EDGE_SLACK * median
                and abs(inset[i + 1]) <= EDGE_SLACK * median
                and short[i - 1] >= SHORT_OF_EDGE * median
                and _SENTENCE_END.search(group[i - 1].text.strip())):
            out.append([group[i]])
        else:
            out[-1].append(group[i])
    return out
