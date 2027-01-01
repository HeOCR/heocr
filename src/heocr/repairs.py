"""Repairs: a closed list of rules that restore characters the source meant.

A repair is not normalization (heocr-engine decision 0002). Each rule:

- restores a character that the source's font or producer broke;
- fires only on evidence in the content, never on file names;
- is logged in ``block.repairs`` with the code points and counts it changed.

With repairs off (``extract(..., repairs=False)``, ``heocr --no-repairs``), no rule runs, and the
output is the extracted text, byte for byte.

Rules are added here, with a reason, an example and the formats they apply to, and nowhere
else. The plan ``planning/milestones/d2-routes.md`` lists the planned ones.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING

from heocr.textflags import is_private_use

if TYPE_CHECKING:
    from heocr.contract import Document


@dataclass(frozen=True)
class Rule:
    rule_id: str
    reason: str
    example: tuple[str, str]  # (as extracted, as repaired)
    formats: tuple[str, ...]
    evidence: str


SYMBOL_FONT_BULLET = Rule(
    rule_id="symbol_font_bullet",
    reason="Symbol and Wingdings bullets are private-use codes with no meaning outside their font.",
    example=(" סעיף", "• סעיף"),
    formats=("pdf", "docx", "pptx"),
    evidence="a private-use code at the start of a line, cell or list label, followed by a space or nothing; in PPTX also a letter or mark set as a Wingdings or Webdings bullet",
)

PDF_SYMBOL_SHAPE = Rule(
    rule_id="pdf_symbol_shape",
    reason="A symbol font can draw a mark without giving it a Unicode value.",
    example=("� Item", "▪ Item"),
    formats=("pdf",),
    evidence="the rendered ink in an unmapped symbol's own box is an isolated solid square or diamond",
)

DIRECTION_MARKS = Rule(
    rule_id="direction_marks",
    reason="Word inserts invisible RLM, LRM and ALM marks around numbers and Latin runs; they split tokens such as a section number from its word.",
    example=("בסעיף \u200f2.2", "בסעיף 2.2"),
    formats=("docx", "html", "pptx"),
    evidence="U+200E, U+200F or U+061C in office XML (DOCX, PPTX) or HTML text",
)

LATIN1_ETH_NUN = Rule(
    rule_id="latin1_eth_nun",
    reason="In cp1255 byte 0xF0 is נ; a font whose map was built as Latin-1 yields ð instead.",
    example=("ðספח", "נספח"),
    formats=("pdf",),
    evidence="ð next to a Hebrew letter, in a font that has no נ anywhere in the document (decided per font, not per file)",
)

RTL_BRACKET_ORDER = Rule(
    rule_id="rtl_bracket_order",
    reason="Producers draw a bracket in RTL text with its mirrored glyph, and map the glyph, not the logical character.",
    example=(")באופן השוואתי(", "(באופן השוואתי)"),
    formats=("pdf",),
    evidence=(
        "in the document's RTL text-layer lines, mirroring every bracket (but a Latin text's own) makes the "
        "bracket order valid in at least 3 lines that are not valid as read, and in more than 3 times as many as "
        "reading them as they are does the other way round (decided per document; a line valid both ways does not "
        "vote); "
        "a paragraph balanced as read and broken when mirrored is left as read; a complete reversed inline "
        "span with surrounding text can establish the orientation of an invalid line on its own; individual "
        "glyph observations and balanced Latin sub-levels are preserved for their own decisions"
    ),
)

TURNED_BRACKET_PAIR = Rule(
    rule_id="turned_bracket_pair",
    reason="A PDF can name the brackets of one font as they are shown and those of another as they are read, so no one reading of the document's brackets fits all of them.",
    example=("סך הכל )מספרים(", "סך הכל (מספרים)"),
    formats=("pdf",),
    evidence="After the document's bracket order is settled, a round bracket still closes before the text it hugs and its "
             "partner opens after it, with white space or the text's edge outside the first, and white space, the edge or a "
             "closing mark outside the second; no other round bracket stands between them.",
)

PDF_BIDI_PUNCTUATION = Rule(
    rule_id="pdf_bidi_punctuation",
    reason="A visible glyph in the embedded font resolves punctuation changed by PDF text decoding.",
    example=('שלישי ”הערה“', 'שלישי “הערה”'),
    formats=("pdf",),
    evidence="Visible RTL line punctuation uniquely matches one of two glyphs in the same embedded font. "
             "Round and square brackets require a line without Latin or numeric direction runs, or one in which the "
             "witnessed brackets leave fewer without a partner. Comparison signs, "
             "angle quotes and set signs are read by the side their glyph points to: turned round in a right-to-left "
             "run, as shown in a left-to-right one.",
)
PDF_INLINE_BRACKETS = Rule(
    rule_id="pdf_inline_brackets",
    reason="PDF inverse bidi can separate a closing bracket from its Latin identifier.",
    example=("לפני כן (QA)BOX-7, LAB אחר כך", "לפני כן QA(BOX-7, LAB) אחר כך"),
    formats=("pdf",),
    evidence="In a Hebrew line, an isolated native Latin text object draws an identifier and a balanced pair, "
             "with both bracket glyphs independently witnessed.",
)
PDF_PUNCTUATION_PAIRS = {char: pair for pair in ("()", "[]", "“”") for char in pair}
# Signs that a right-to-left line shows turned round. They change a statement's meaning ("משקל < 50"), and are settled wherever
# their line's direction is, beside numbers and Latin letters too. Arrows are not turned, and are no part of this.
PDF_SIGN_PAIRS = {char: pair for pair in ("<>", "≤≥", "⩽⩾", "≪≫", "«»", "‹›", "∈∋", "⊂⊃", "⊆⊇") for char in pair}
PDF_PUNCTUATION_PAIRS.update(PDF_SIGN_PAIRS)


def other_of_pair(char: str) -> str:
    pair = PDF_PUNCTUATION_PAIRS[char]
    return pair[pair.index(char) ^ 1]


PDF_CELL_DATE_ORDER = Rule(
    rule_id="pdf_cell_date_order",
    reason="Inverse bidi can reverse the fields of a spaced date in a native table cell.",
    example=("26 / 02 / 2032", "2032 / 02 / 26"),
    formats=("pdf",),
    evidence="One native text object draws a whole calendar date in year-first order, with the same fields as the cell reading.",
)


LATIN_WRAP_BRACKETS = Rule(
    rule_id="latin_wrap_brackets",
    reason=(
        "A Latin parenthetical inside Hebrew text that wraps onto the next line leaves one bracket on each "
        "line; neither line holds its partner, so either may come out with its mirrored glyph."
    ),
    example=("ההסכם נחתם במסגרת )framework agreements,\nSection 12) ולכן", "ההסכם נחתם במסגרת (framework agreements,\nSection 12) ולכן"),
    formats=("pdf",),
    evidence=(
        "two consecutive lines of one paragraph or table cell, both with Hebrew letters: the first ends in a "
        "stretch with no Hebrew letter holding exactly one round bracket, with no letter or digit between "
        "the last Hebrew letter and it; the next starts with such a stretch holding exactly one, with no "
        "letter or digit between it and the first Hebrew letter; a Latin letter or § lies between the two; "
        "the rest of each line holds an even number of round brackets; and the two do not read as a pair. "
        "Across separately grouped, aligned lines, a leading slash misplaced by inverse bidi can also "
        "be returned to the end of the first uppercase identifier when a second one completes the pair."
    ),
)

HEBREW_COMMA_SPACING = Rule(
    rule_id="hebrew_comma_spacing",
    reason="Logical Hebrew punctuation attaches a comma to the preceding text.",
    example=("הפנס כבה ,והחדר החשיך", "הפנס כבה, והחדר החשיך"),
    formats=("pdf", "ocr"),
    evidence=(
        "horizontal whitespace before a comma attached to the next token or at line end, "
        "with Hebrew as the nearest letter on at least one side; or horizontal whitespace on both "
        "sides, with a Hebrew letter or closing bracket before it and a Hebrew letter after it. "
        "A comma between digits stays as read"
    ),
)

OCR_DATE_BRACKET_ORDER = Rule(
    rule_id="ocr_date_bracket_order",
    reason="OCR can attach a Hebrew date's parentheses to the inner edges of its left-to-right day and year.",
    example=("המופע נדחה ליום 9) במרץ (2028.", "המופע נדחה ליום (9 במרץ 2028)."),
    formats=("ocr",),
    evidence=(
        "an RTL OCR line's only two bracket glyphs are inside a valid Gregorian day, Hebrew month and "
        "four-digit year; moving them outside the date balances the OCR block"
    ),
)

OCR_MARK_SHAPE = Rule(
    rule_id="ocr_mark_shape",
    reason="The Hebrew OCR models write brackets and comparison signs turned round inside left-to-right runs, which turns a statement into its opposite.",
    example=("נמצא הבדל מובהק .)p>0.05(", "נמצא הבדל מובהק (p<0.05)."),
    formats=("ocr",),
    evidence=(
        "the ink in the mark's own box opens clearly to one side, and its neighbours in the text agree on the way the text runs there; "
        "a level bar under the sign makes it \"≤\" or \"≥\" (heocr.ocr.signs)"
    ),
)

OCR_BOUNDARY_PUNCTUATION = Rule(
    rule_id="ocr_boundary_punctuation",
    reason="OCR can omit or mistake a small punctuation mark between words.",
    example=("בדיקה AX-17", "בדיקה, AX-17"),
    formats=("ocr",),
    evidence="Detached ink supports one mark at an unambiguous logical word boundary; a second reading of the identical "
             "crop confirms the mark and both adjacent words at the same locations.",
)

OCR_ADMIN_MARKS = Rule(
    rule_id="ocr_admin_marks",
    reason="Line recognition can misread small marks, dates or email domain case on a scan.",
    example=("נדרש טופס", "4. נדרש טופס"),
    formats=("ocr",),
    evidence="A localized crop confirms page OCR or both crop readers agree on a partially read clause marker. "
             "The words used to locate the edit agree with the line reading. A detached number or a "
             "disputed final comma needs a visible low dot and a matching crop to restore a period. "
             "Email domain capitals require matching page and crop readings of the complete address "
             "with identical spelling and local part.",
)

OCR_BULLET_COLON = Rule(
    rule_id="ocr_bullet_colon",
    reason="A colon introducing a Hebrew bullet list can be read as a full stop.",
    example=(".", ":"),
    formats=("ocr",),
    evidence="The word reader gives the same final word with a colon and the scan shows two aligned dots.",
)

OCR_UNDERLINED_COMMA = Rule(
    rule_id="ocr_underlined_comma",
    reason="A comma above an underline can be read as a period.",
    example=(".", ","),
    formats=("ocr",),
    evidence="The low printed stroke matches the dimensions and underline of a separate comma "
             "on the same Hebrew line.",
)

OCR_CONTACT_FIELDS = Rule(
    rule_id="ocr_contact_fields",
    reason="Mixed-direction contact fields can be read in visual order or split at the at sign.",
    example=("דואר lab( example.org", "דואר lab@example.org"),
    formats=("ocr",),
    evidence="Positioned page words confirm a narrow vertical divider between matching email and web "
             "fields or an at sign between the local part and host.",
)

OCR_CONTACT_SEPARATORS = Rule(
    rule_id="ocr_contact_separators",
    reason="A Hebrew contact line can lose a web address dot or mistake a vertical divider for a letter.",
    example=("www example.org\u200f", "www.example.org ."),
    formats=("ocr",),
    evidence="Positioned words and ink confirm a second vertical divider, or a single-word reread "
             "confirms both dots and the exact host on an RTL line.",
)

OCR_DETACHED_HEH = Rule(
    rule_id="ocr_detached_heh",
    reason="A small gap above the left leg can make printed ה look like ח or ת.",
    example=("צבע חחול", "צבע החול"),
    formats=("ocr",),
    evidence="Two thresholds show a detached leg. Page OCR supports ה against ח, or two nearby copies support ה against initial ת.",
)

OCR_LATIN_PARENTHESES = Rule(
    rule_id="ocr_latin_parentheses",
    reason="A Latin phrase in Hebrew prose can lose a sentence stop or pick up a mirrored bracket at a line break.",
    example=("( Blue\n(Lake\u200f", "(Blue\nLake)"),
    formats=("ocr",),
    evidence="Positioned words and printed bracket shapes confirm the wrap or a low dot outside both parentheses.",
)

OCR_SLANTED_QUOTES = Rule(
    rule_id="ocr_slanted_quotes",
    reason="OCR can read slanted Hebrew geresh or gershayim as straight quotes.",
    example=('תנ"ך', 'תנ״ך'),
    formats=("ocr",),
    evidence="A missed single stroke slopes down to the left at two thresholds, or paired strokes match nearby Hebrew print.",
)

OCR_PAIRED_QUOTES = Rule(
    rule_id="ocr_paired_quotes",
    reason="The line reader can lose a closing quote just inside a parenthesis.",
    example=('("משחקי קופסה)', '("משחקי קופסה")'),
    formats=("ocr",),
    evidence="Matching pairs of raised strokes appear inside both parentheses of the same Hebrew phrase.",
)

OCR_STAMP_BORDER = Rule(
    rule_id="ocr_stamp_border",
    reason="Removing pale ink can split a stamp border into fragments that resemble a digit.",
    example=("1", ""),
    formats=("ocr",),
    evidence="The original scan shows a continuous frame edge across a stack of otherwise empty lines. "
             "The same stroke is broken in the cleaned image.",
)

OCR_HEADER_GRAPHIC = Rule(
    rule_id="ocr_header_graphic",
    reason="A decorative mark can be read as a number beside a two-line heading.",
    example=("88 ", ""),
    formats=("ocr",),
    evidence="The isolated mark spans both lines and has a dense core and at least five large enclosed spaces.",
)

OCR_CELL_FINAL_NUN = Rule(
    rule_id="ocr_cell_final_nun",
    reason="The lower edge of a table cell can clip a final nun, leaving what looks like a second vav.",
    example=("חלוו", "חלון"),
    formats=("ocr",),
    evidence="Two narrow stems start together. Only the last extends below the other letters to the crop edge.",
)

OCR_SMALL_HEADING = Rule(
    rule_id="ocr_small_heading",
    reason="A tiny stretched heading can break into weak fragments in page OCR.",
    example=("מועד, סד נה יצ ירה", "מועד, סדנה יצירה"),
    formats=("ocr",),
    evidence="Two independently scaled crops yield the same confident reading. Its words fit the "
             "printed gaps and retain the opening fragment.",
)

OCR_HEADING_LETTERS = Rule(
    rule_id="ocr_heading_letters",
    reason="A small Hebrew heading may lose the overhanging stroke of a resh or kaf.",
    example=("דבו", "דבר"),
    formats=("ocr",),
    evidence="Both readers agree on a larger copy of the phrase. The disputed letters have wide arms "
             "and are broader than unchanged vav or nun letters in the heading.",
)

OCR_REPEATED_HEADING = Rule(
    rule_id="ocr_repeated_heading",
    reason="A weak heading can split one Hebrew word into two uncertain fragments.",
    example=("המשח קים", "המשחקים"),
    formats=("ocr",),
    evidence="The same opening words and intact completion agree in both readers on two separate lines.",
)

OCR_SCAN_WORD_BOUNDARIES = Rule(
    rule_id="ocr_scan_word_boundaries",
    reason="The scan line reader can join separate words or split one printed word.",
    example=("מסמךחדש", "מסמך חדש"),
    formats=("ocr",),
    evidence="The page and line readers agree on the letters, and the positioned words and ink agree on the word boundary.",
)

OCR_RTL_NUMBER_COMMAS = Rule(
    rule_id="ocr_rtl_number_commas",
    reason="OCR can join adjacent numbers at a comma and change their order in an RTL list.",
    example=("51,47, 62, 78", "47, 51, 62, 78"),
    formats=("ocr",),
    evidence="The word and line readings agree on the digit strings and number of commas. Each printed comma is isolated "
             "on the left of its number, and all commas are accounted for by their ink.",
)

OCR_FALLING_LIST_NUMBERS = Rule(
    rule_id="ocr_falling_list_numbers",
    reason="The line reader can miss the narrow space between two numbers of a Hebrew list, which then come out as one, in the wrong order.",
    example=("5, 6, 8,7, 9", "5, 6, 7, 8, 9"),
    formats=("ocr",),
    evidence="The line lists numbers. The joined ones fall, as numbers read from right to left do, and can't be the digits of one amount.",
)

OCR_PRINTED_DOT_LEADERS = Rule(
    rule_id="ocr_printed_dot_leaders",
    reason="Page OCR can shorten or omit a printed row of evenly spaced dots.",
    example=("מפתח ... 24", "מפתח ............ 24"),
    formats=("ocr",),
    evidence="Separate round marks on the same baseline and at the same pitch, between the same two located words.",
)

OCR_NUMERIC_ALTERNATIVES = Rule(
    rule_id="ocr_numeric_alternatives",
    reason="A Hebrew scan line can transpose neighboring numeric values or mistake a digit.",
    example=("דוגמה 72–4", "דוגמה 4–72"),
    formats=("ocr",),
    evidence="The OCR of the page and a reread of the same line crop agree on the numeric slots and lexical anchors. "
             "Signed values keep their sign, unit, and separators. An unsigned pair keeps its two values and marker roles.",
)

OCR_SIGN_ORDER = Rule(
    rule_id="ocr_sign_order",
    reason="An OCR engine can emit a signed number in visual instead of logical order.",
    example=("ערך 2.25+", "ערך +2.25"),
    formats=("pdf", "image"),
    evidence="an isolated decimal or unit-bearing amount in an RTL OCR line, with one sign attached after the number",
)

OCR_RAISED_NUMBER = Rule(
    rule_id="ocr_raised_number",
    reason="A raised note beside a figure was read as part of the number.",
    example=("915%", "15% 9"),
    formats=("ocr",),
    evidence="The separated ink of one or two smaller digits stands above the other digits' baseline.",
)

OCR_PERCENTAGE_RANGE_STOP = Rule(
    rule_id="ocr_percentage_range_stop",
    reason="A standalone percentage range can carry the closing period at its start.",
    example=(".35%-42%", "35%-42%."),
    formats=("ocr",),
    evidence="A low dot closes a range below a Hebrew introduction or an aligned, punctuated range.",
)

OCR_RANGE_ORDER = Rule(
    rule_id="ocr_range_order",
    reason="OCR can emit a letter code and its range as they look from the left, with the range backwards.",
    example=("14-11 A", "A 11–14"),
    formats=("pdf", "image"),
    evidence="a table cell of an RTL table that holds only a capital letter (or two, A-C) and two numbers of the same length, the larger "
             "one first, as a range drawn from the right looks. The mark between them is a dash: a hyphen does not turn numbers around",
)

PDF_CELL_SIGN_ORDER = Rule(
    rule_id="pdf_cell_sign_order",
    reason="Inverse bidi moves a sign around an isolated amount in a PDF table cell.",
    example=("31.64+", "+31.64"),
    formats=("pdf",),
    evidence="A single native cell line has the exact same magnitude and unit in glyph order. "
             "Its one sign is drawn tight to the opposite end from the inverse-bidi reading.",
)

PDF_CELL_AMOUNT_ORDER = Rule(
    rule_id="pdf_cell_amount_order",
    reason="Inverse bidi can put a currency or percent mark on the wrong side of a native amount.",
    example=("36.18 $", "$ 36.18"),
    formats=("pdf",),
    evidence="One native text object draws a whole amount with the same digits, separators and marks as the cell reading.",
)


OCR_HEBREW_ELLIPSIS = Rule(
    rule_id="ocr_hebrew_ellipsis",
    reason="OCR transcribes the ellipsis glyph as three full stops.",
    example=("הפעמון צלצל... הדלת נפתחה", "הפעמון צלצל… הדלת נפתחה"),
    formats=("ocr",),
    evidence=(
        "exactly three full stops attached to a Hebrew letter at the end of a physical line or before "
        "a space and another Hebrew letter; isolated dot leaders, numbers and Latin runs keep their reading"
    ),
)


FONT_PRIVATE_USE_BY_OCR = Rule(
    rule_id="font_private_use_by_ocr",
    reason="Some fonts map Hebrew letters to private-use codes and name no glyphs; the page itself shows the letter.",
    example=("השרי\uf01a", "השרים"),
    formats=("pdf",),
    evidence=(
        "word-level OCR of the words holding the code agrees letter for letter at every known position, in at "
        "least 3 words with at least 90% agreement; the letter is absent from the font in regular form; "
        "final letters sit at word ends; no two codes share a letter (learned per font, per document; "
        "heocr.pdf.fontmap)"
    ),
)

REVERSED_DIGIT_GROUPS = Rule(
    rule_id="reversed_digit_groups",
    reason="Conversions and some producers reverse an amount's digit groups (000,005,8 for 8,500,000).",
    example=("000,005,8", "8,500,000"),
    formats=("pdf",),
    evidence=(
        "a digit_groups_suspect token whose line, read again by OCR of its own image, gives exactly one of "
        "its two readings (all characters reversed, or the group order reversed) and not the token itself"
    ),
)

CP1255_SHIFTED_FONT = Rule(
    rule_id="cp1255_shifted_font",
    reason=(
        "Some fonts carry Hebrew as its cp1255 byte moved into the "
        "private-use area at U+F000 + the byte, as symbol fonts do. No Hebrew letter is left on the page."
    ),
    example=("\uf0f9\uf0ec\uf0e5\uf0ed", "שלום"),
    formats=("pdf",),
    evidence=(
        "decided per font, over the document: the font has no Hebrew letter; at least "
        "SHIFTED_MIN_WORDS words consist only of codes in U+F0E0-U+F0FA, and they are "
        "at least SHIFTED_WORD_SHARE of the font's words; and the codes of the five final letters (ך ם ן ף ץ) "
        "stand at a word's edge at least SHIFTED_FINAL_EDGE of the time, consistently at one edge"
    ),
)

LEGACY_HEBREW = Rule(
    rule_id="legacy_hebrew_by_ocr",
    reason="A Western character map gives accented letters or symbols for printed Hebrew.",
    example=("˘ÏÂÌ", "שלום"),
    formats=("pdf",),
    evidence=(
        "An individual PDF font uses a Hebrew byte alphabet in place of Latin words. Common words and "
        "final letters agree in printed order, and OCR independently confirms distinct word crops."
    ),
)

FONT_DIGIT_GLYPHS = Rule(
    rule_id="font_digit_glyphs",
    reason=(
        "Some producers (Word 2007/2010 Save as PDF) write a text map that sends digit glyphs to other digits "
        "(the glyph drawn as 2 decodes as 0). The page shows the digit; the font's own cmap says which glyph it is."
    ),
    example=("0510", "2012"),
    formats=("pdf",),
    evidence=(
        "the embedded TrueType font's own cmap gives the glyph the text map reaches for a digit to another "
        "digit (heocr.pdf.fontdigits), and the box of the glyph drawn is the box of exactly one of the font's "
        "digit glyphs, to 0.003 em, or, fitting none, of exactly one other glyph in its cmap (a slash "
        "decoded as a digit)"
    ),
)

OCR_LAYER_FIGURES = Rule(
    rule_id="ocr_layer_figures",
    reason="OCR can split or misread figures when replacing a PDF layer that maps printed Hebrew to spaces.",
    example=("486", "485"),
    formats=("pdf",),
    evidence="a unique matching OCR position and settled layer digits, with independent agreement for a change in digit count",
)


FONT_DIGITS_BY_OCR = Rule(
    rule_id="font_digits_by_ocr",
    reason=(
        "The same broken text maps as font_digit_glyphs, where the glyph's box does not tell the digit (two "
        "digit glyphs of one size): the digit is read from the page's image."
    ),
    example=("0510", "2012"),
    formats=("pdf",),
    evidence=(
        "OCR of the number's own image (eng) gives exactly its number of digits, keeps its settled digits and "
        "gives each unsure one a digit its glyph's box allows, and is confident or agrees with a second "
        "reading; or the document learned the glyph from three such readings that agree, and none that "
        "disagrees"
    ),
)


def cp1255_shifted_font(text: str) -> tuple[str, Counter]:
    """Every Latin-1 or private-use cp1255 code → its Hebrew letter. The per-font evidence is checked
    by the reader (``shifted_fonts_of``); this applies the change to text it chose."""
    changes: Counter = Counter()
    out = []
    for ch in text:
        letter = cp1255_letter(ord(ch))
        if letter is not None:
            changes[(f"U+{ord(ch):04X}", letter)] += 1
            out.append(letter)
        else:
            out.append(ch)
    return "".join(out), changes


def cp1255_letter(code: int) -> str | None:
    """The Hebrew letter whose cp1255 byte is ``code`` (or ``code`` - 0xF000), else None."""
    byte = code - 0xF000 if code >= 0xF000 else code
    if 0xE0 <= byte <= 0xFA:
        return bytes([byte]).decode("cp1255")
    return None


RULES: dict[str, Rule] = {
    rule.rule_id: rule
    for rule in (SYMBOL_FONT_BULLET, PDF_SYMBOL_SHAPE, DIRECTION_MARKS, LATIN1_ETH_NUN, RTL_BRACKET_ORDER, TURNED_BRACKET_PAIR, PDF_BIDI_PUNCTUATION, PDF_INLINE_BRACKETS, PDF_CELL_DATE_ORDER,
                 LATIN_WRAP_BRACKETS, HEBREW_COMMA_SPACING, OCR_DATE_BRACKET_ORDER, OCR_MARK_SHAPE, OCR_BOUNDARY_PUNCTUATION, OCR_HEBREW_ELLIPSIS,
                 OCR_ADMIN_MARKS, OCR_BULLET_COLON, OCR_UNDERLINED_COMMA, OCR_SLANTED_QUOTES, OCR_CONTACT_FIELDS, OCR_CONTACT_SEPARATORS,
                 OCR_DETACHED_HEH, OCR_LATIN_PARENTHESES, OCR_PAIRED_QUOTES, OCR_REPEATED_HEADING, OCR_HEADING_LETTERS,
                 OCR_HEADER_GRAPHIC, OCR_STAMP_BORDER, OCR_SMALL_HEADING, OCR_CELL_FINAL_NUN,
                 OCR_SCAN_WORD_BOUNDARIES, OCR_RTL_NUMBER_COMMAS, OCR_FALLING_LIST_NUMBERS, OCR_NUMERIC_ALTERNATIVES, OCR_PRINTED_DOT_LEADERS, OCR_SIGN_ORDER, OCR_RAISED_NUMBER, OCR_PERCENTAGE_RANGE_STOP, OCR_RANGE_ORDER, PDF_CELL_SIGN_ORDER, FONT_PRIVATE_USE_BY_OCR,
                 PDF_CELL_AMOUNT_ORDER, REVERSED_DIGIT_GROUPS, CP1255_SHIFTED_FONT, LEGACY_HEBREW, FONT_DIGIT_GLYPHS, FONT_DIGITS_BY_OCR, OCR_LAYER_FIGURES)
}


def record(rule: Rule, changes: Counter) -> list[dict]:
    """Log entries for one rule: one per changed code point, with its count."""
    return [
        {"rule": rule.rule_id, "from": source, "to": target, "count": count}
        for (source, target), count in sorted(changes.items())
    ]


def pdf_bidi_punctuation(text: str, evidence: dict[int, str] | None = None) -> tuple[str, Counter]:
    """Restore marks at evidenced positions, leaving uninvolved codepoints byte-exact."""
    changes: Counter = Counter()
    if not evidence:
        return text, changes
    chars = list(text)
    for index, expected in evidence.items():
        pair = PDF_PUNCTUATION_PAIRS.get(expected)
        if pair and 0 <= index < len(chars) and chars[index] != expected and chars[index] in pair:
            changes[(chars[index], expected)] += 1
            chars[index] = expected
    return "".join(chars), changes


_LINE_ENDS = "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"
# A Hebrew letter as it ends: the letter, or its last point or cantillation mark (pointed text, marks after the letter).
# Maqaf, paseq, sof pasuq and nun hafukha are characters, not marks.
_MARKS = "\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7"  # points and cantillation marks
_HEBREW_END = "א-ת" + _MARKS
_COMMA_SPACE = re.compile(rf"[^\S\r\n]+,(?=\S|$)|(?<=[{_HEBREW_END})\]])[ \t]+,(?=[ \t]+[א-ת])")


def _nearest_letter_is_hebrew(chars) -> bool:
    return "א" <= next((ch for ch in chars if ch.isalpha()), "") <= "ת"


def hebrew_comma_spacing(text: str) -> tuple[str, Counter]:
    """Repair a misplaced space next to a Hebrew comma within each physical line."""
    changes: Counter = Counter()
    if "," not in text:
        return text, changes
    parts = []
    for line in text.splitlines(keepends=True):
        content = line.rstrip(_LINE_ENDS)

        def replace(match: re.Match) -> str:
            left, right = content[:match.start()], content[match.end():]
            if left[-1:].isdigit() and right[:1].isdigit():
                return match.group()
            if not (_nearest_letter_is_hebrew(reversed(left)) or _nearest_letter_is_hebrew(right)):
                return match.group()
            value = ", " if right and not right[0].isspace() else ","
            changes[match.group(), value] += 1
            return value

        parts.append(_COMMA_SPACE.sub(replace, content) + line[len(content):])
    return "".join(parts), changes


def repair_hebrew_commas(doc: Document) -> None:
    """Post-process routed text, keeping physical lines and block text in sync."""
    for block in doc.blocks:
        if block.source not in ("ocr", "text_layer"):
            continue
        block.text, changes = hebrew_comma_spacing(block.text)
        for line in block.lines or []:
            line.text, _ = hebrew_comma_spacing(line.text)
        for row in block.cells or []:
            for cell in row:
                cell.text, edited = hebrew_comma_spacing(cell.text)
                changes.update(edited)
        block.repairs += record(HEBREW_COMMA_SPACING, changes)


_HEBREW_MONTHS = {
    name: month for month, name in enumerate(
        "ינואר פברואר מרץ אפריל מאי יוני יולי אוגוסט ספטמבר אוקטובר נובמבר דצמבר".split(), 1
    )
}
_HEBREW_MONTHS["מרס"] = 3


def _with_marks(word: str) -> str:
    """The word as a pattern whose letters may carry marks: a pointed page's lines have them before the repairs run."""
    return "".join(f"{ch}[{_MARKS}]*" for ch in word)


_OCR_DATE_INNER_BRACKETS = re.compile(
    r"(?<!\S)([0-9]{1,2})\)([ \t]+)(" + _with_marks("ב") + "(?:" + "|".join(map(_with_marks, _HEBREW_MONTHS))
    + r"))([ \t]+)\(([1-9][0-9]{3})(?=$|[ \t,.;:!?])(?![.,:][0-9])"
)


def ocr_date_bracket_order(text: str) -> tuple[str, Counter]:
    """Move the lone misplaced bracket pair to the outer edges of a physical date line."""
    if [ch for ch in text if ch in "()[]{}"] != [")", "("]:
        return text, Counter()
    match = _OCR_DATE_INNER_BRACKETS.search(text)
    if not match:
        return text, Counter()
    day, left_space, written, right_space, year = match.groups()
    month = re.sub(f"[{_MARKS}]", "", written)[1:]  # without "ב" and the marks
    try:
        date(int(year), _HEBREW_MONTHS[month], int(day))
    except ValueError:
        return text, Counter()
    parenthetical = f"({day}{left_space}{written}{right_space}{year})"
    repaired = text[:match.start()] + parenthetical + text[match.end():]
    return repaired, Counter({("U+0029 U+0028", "U+0028 U+0029"): 1})


def repair_ocr_date_brackets(doc: Document) -> None:
    """Repair OCR date brackets only if the entire block is then balanced."""
    for block in doc.blocks:
        if block.source != "ocr" or block.direction != "rtl" or not block.lines:
            continue
        if ")" not in block.text or "(" not in block.text or bracket_order_valid(block.text):
            continue
        if block.text != "\n".join(line.text for line in block.lines):
            continue
        lines = []
        changes: Counter = Counter()
        for line in block.lines:
            updated, edits = ocr_date_bracket_order(line.text)
            lines.append(updated)
            changes.update(edits)
        text = "\n".join(lines)
        if changes and bracket_order_valid(text):
            for line, updated in zip(block.lines, lines):
                line.text = updated
            block.text = text
            block.repairs += record(OCR_DATE_BRACKET_ORDER, changes)


_HEBREW_ELLIPSIS = re.compile(rf"(?<=[{_HEBREW_END}])\.\.\.(?=[ \t]+[א-ת]|[ \t]*$)")


def ocr_hebrew_ellipsis(text: str) -> tuple[str, Counter]:
    if "..." not in text:
        return text, Counter()
    lines = []
    count = 0
    for line in text.splitlines(keepends=True):
        content = line.rstrip(_LINE_ENDS)
        updated, replaced = _HEBREW_ELLIPSIS.subn("…", content)
        lines.append(updated + line[len(content):])
        count += replaced
    return "".join(lines), Counter({("...", "…"): count}) if count else Counter()


def repair_ocr_ellipses(doc: Document) -> None:
    for block in doc.blocks:
        if block.source != "ocr":
            continue
        block.text, changes = ocr_hebrew_ellipsis(block.text)
        for line in block.lines or []:
            line.text, _ = ocr_hebrew_ellipsis(line.text)
        for row in block.cells or []:
            for cell in row:
                cell.text, edits = ocr_hebrew_ellipsis(cell.text)
                changes.update(edits)
        block.repairs += record(OCR_HEBREW_ELLIPSIS, changes)


def ocr_sign_order(text: str) -> tuple[str, Counter]:
    from heocr.ocr.plusminus import logical_order

    updated = logical_order(text, rtl=True)
    pairs = zip(text.split(), updated.split(), strict=True) if updated != text else ()
    return updated, Counter((old, new) for old, new in pairs if old != new)


def repair_ocr_sign_order(doc: Document) -> None:
    from heocr.ocr.plusminus import number_value

    for block in doc.blocks:
        if block.source != "ocr":
            continue
        rtl = block.direction == "rtl"
        changes: Counter = Counter()

        def repair(text: str, boxes=None, *, log: bool = True) -> str:
            if not rtl:
                return text
            updated, edits = ocr_sign_order(text)
            if edits:
                if log:
                    changes.update(edits)
                for box in boxes or ():
                    if text[box["start"]:box["end"]] == box["text"]:
                        box["text"] = updated[box["start"]:box["end"]]
            return updated

        block.text = repair(block.text)
        for line in block.lines or ():
            # The paragraph already logs the changes to its physical lines.
            line.text = repair(line.text, line.number_boxes, log=not block.text)
        for row in block.cells or ():
            for cell in row:
                raw = cell.text
                cell.text = repair(raw, cell.number_boxes)
                value = number_value(cell.text)
                if value is not None and value["sign"] and cell.text.lstrip().startswith(("+", "-", "−")):
                    cell.normalized_number = value
                    if not cell.readings:
                        model = "crnn" if "crnn_cell_read" in cell.flags else (block.ocr or {}).get("lang", "ocr")
                        cell.readings = [{"model": model, "text": raw, "confidence": None}]
        block.repairs += record(OCR_SIGN_ORDER, changes)


_CODE = "[A-Z](?:[-–—][A-Z])?"
_CODE_AND_RANGE = re.compile(rf"(?:(?P<code>{_CODE}) +(?P<high>\d{{1,4}})-(?P<low>\d{{1,4}})|(?P<high2>\d{{1,4}})[-–—](?P<low2>\d{{1,4}}) +(?P<code2>{_CODE}))")


def ocr_range_order(text: str) -> tuple[str, Counter]:
    """``14–11 A``, ``14-11 A`` and ``A 14-11`` as ``A 11–14``. Numbers of different lengths may be one number with a suffix
    (``1234-5 B``), and stay."""
    found = _CODE_AND_RANGE.fullmatch(re.sub("[\u200e\u200f]", "", text).strip())
    if not found:
        return text, Counter()
    code, high, low = (found[name] or found[name + "2"] for name in ("code", "high", "low"))
    if len(high) != len(low) or int(high) <= int(low):
        return text, Counter()
    updated = f"{code} {low}–{high}"
    return updated, Counter({(text, updated): 1})


def repair_ocr_range_order(doc: Document) -> None:
    for block in doc.blocks:
        if block.source != "ocr" or block.direction != "rtl":
            continue
        changes: Counter = Counter()
        for cell in (cell for row in block.cells or () for cell in row):
            raw = cell.text
            cell.text, edits = ocr_range_order(raw)
            if not edits:
                continue
            changes.update(edits)
            for box in cell.number_boxes or ():
                if raw[box["start"]:box["end"]] == box["text"]:
                    if len(numbers := re.findall(r"\d+", box["text"])) == 2:  # the whole range is one figure
                        box["text"] = f"{numbers[1]}–{numbers[0]}"
                    box["start"] = cell.text.index(box["text"])
                    box["end"] = box["start"] + len(box["text"])
            if cell.number_boxes:
                cell.number_boxes.sort(key=lambda box: box["start"])
        block.repairs += record(OCR_RANGE_ORDER, changes)


def symbol_font_bullet(text: str) -> tuple[str, Counter]:
    """Map a leading symbol-font bullet to •. Returns the text and the changes made."""
    changes: Counter = Counter()
    if text and is_private_use(text[0]) and (len(text) == 1 or text[1].isspace()):
        changes[(f"U+{ord(text[0]):04X}", "•")] += 1
        text = "•" + text[1:]
    return text, changes


_DIRECTION_MARKS = {"\u200e": "U+200E", "\u200f": "U+200F", "\u061c": "U+061C"}


def direction_marks(text: str) -> tuple[str, Counter]:
    """Remove RLM, LRM and ALM. Returns the text and the changes made."""
    changes: Counter = Counter()
    for mark, code in _DIRECTION_MARKS.items():
        count = text.count(mark)
        if count:
            changes[(code, "")] += count
            text = text.replace(mark, "")
    return text, changes


def latin1_eth_nun(text: str) -> tuple[str, Counter]:
    """ð → נ. The per-font evidence is checked by the reader; this applies the change to text it chose."""
    changes: Counter = Counter()
    count = text.count("ð")
    if count:
        changes[("U+00F0", "נ")] += count
        text = text.replace("ð", "נ")
    return text, changes


MIRROR = _MIRROR = str.maketrans("()[]{}", ")(][}{")
_PAIRS = {")": "(", "]": "[", "}": "{"}


def bracket_order_valid(text: str) -> bool | None:
    """Whether the brackets in a text are balanced and in order; None when it has none."""
    if not any(ch in "()[]{}" for ch in text):
        return None
    stack = []
    for ch in text:
        if ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            if not stack or stack.pop() != _PAIRS[ch]:
                return False
    return not stack


_LABEL_PAIR = re.compile(r"\([\u05d0-\u05ea0-9]{1,3}\)")


def bracket_labels(text: str) -> int:
    """Section labels in brackets, "(א)" "(1)" "(ב1)": short pairs that Hebrew legal text is full of.
    Counted as read and mirrored, they tell a paragraph's bracket order better than balance does: a
    parenthesis closed from the paragraph before and one opened into the next pair up falsely."""
    return len(_LABEL_PAIR.findall(text))


# Brackets of Latin text inside an RTL line ("Article 76(1)", "(Annual Report)", "§75(1)"): line building
# reads them as shown (lines._latin_brackets), whatever the producer mapped; a pair it left balanced is
# the Latin text's own.
_FOREIGN_LETTER = re.compile("[A-Za-z§\u0391-\u03c9\U0001d400-\U0001d7cb]")  # Greek and the italic letters of formulas too
_SET = re.compile(r"[∈∋∉⊂⊃⊆⊇]\s?(\{)[^{}]*\}")
_LATIN_STRETCH = re.compile(r"[^\u05d0-\u05ea]+")
_LATIN_END = re.compile(r"[^\u05d0-\u05ea]*$")


def latin_sub_levels(text: str, lead: bool = False) -> set[int]:
    """Positions of the brackets that are a Latin text's own in a logical RTL line: pairs balanced as
    read within a stretch with no Hebrew letter that holds a Latin letter or §; with ``lead``, every
    bracket of the stretch that starts the line, the end of a reference continued from the line before.
    They are never mirrored."""
    keep: set[int] = set()
    for stretch in _LATIN_STRETCH.finditer(text):
        body, at = stretch.group(), stretch.start()
        if lead and at == 0:
            keep.update(i for i, ch in enumerate(body) if ch in "()")
            continue
        if not _FOREIGN_LETTER.search(body):
            continue
        opened: dict[str, list[int]] = {"(": [], "[": []}
        for i, ch in enumerate(body):
            if ch in opened:
                opened[ch].append(i)
            elif ch in ")]" and (matches := opened[ch.translate(_MIRROR)]):
                keep.update((at + matches.pop(), at + i))
        for found in _SET.finditer(body):
            keep.update((at + found.start(1), at + found.end() - 1))
    return keep


def unpaired_brackets(text: str) -> int:
    """How many brackets of a text have no partner in the right order."""
    opened: list[str] = []
    alone = 0
    for ch in text:
        if ch in "([{":
            opened.append(ch)
        elif ch in ")]}":
            if opened and opened[-1] == ch.translate(_MIRROR):
                opened.pop()
            else:
                alone += 1
    return alone + len(opened)


def pdf_bidi_brackets(text: str, witnessed: dict[int, str]) -> tuple[str, Counter]:
    """Use mixed-direction bracket witnesses when they leave fewer unpaired brackets."""
    revised, changes = pdf_bidi_punctuation(text, witnessed)
    if changes and unpaired_brackets(revised) < unpaired_brackets(text):
        return revised, changes
    return text, Counter()


def mirror_brackets(text: str, lead: bool = False) -> str:
    """Every bracket mirrored, except a Latin reference's sub-levels (``latin_sub_levels``)."""
    keep = latin_sub_levels(text, lead)
    return "".join(ch if i in keep else ch.translate(_MIRROR) for i, ch in enumerate(text))


def rtl_bracket_order(text: str, lead: bool = False, *, witnessed: dict[int, str] | None = None) -> tuple[str, Counter]:
    """Mirror the brackets that have no Latin-run or direct glyph evidence."""
    keep = latin_sub_levels(text, lead) | (witnessed or {}).keys()
    result = []
    changes: Counter = Counter()
    for i, ch in enumerate(text):
        out = ch if i in keep else ch.translate(_MIRROR)
        if out != ch:
            changes[(f"U+{ord(ch):04X}", out)] += 1
        result.append(out)
    return "".join(result), changes


# White space outside and none inside tell which way a pair stands: "סוף) מילה (התחלה" is a bracket closed and another opened.
# So are two with the end of a sentence between them.
_TURNED_PAIR = re.compile(r"""(?<!\S)\)(?=[\w"'״׳“„§])(?![^()]*[.?!]\s+[א-ת])([^()]{0,200}[^()\s])\((?=$|[\s.,;:!?"״”\]])""")


def turned_bracket_pair(text: str, seen: Collection[int] = ()) -> tuple[str, Counter]:
    """Turn ")words(" to "(words)" (``TURNED_BRACKET_PAIR``), unless the glyph of one of the two was ``seen`` to be drawn so."""
    pairs = 0

    def turn(pair: re.Match) -> str:
        nonlocal pairs
        if pair.start() in seen or pair.end() - 1 in seen:
            return pair[0]
        pairs += 1
        return f"({pair[1]})"

    text = _TURNED_PAIR.sub(turn, text)
    return text, Counter({("U+0028", ")"): pairs, ("U+0029", "("): pairs} if pairs else {})


def inline_brackets_mirrored(text: str, lead: bool = False) -> bool:
    """Recognize a reversed bracket span surrounded by text on a single line.

    Leave line boundaries to the paragraph and document checks. Both ends and
    the enclosed content must be present before a line can vote on its own.
    """
    slots = [i for i, ch in enumerate(text) if ch in "()[]{}"]
    if len(slots) < 2:
        return False
    first, last = slots[0], slots[-1]
    return (
        text[first] in ")]}" and text[last] in "([{"
        and all(any(ch.isalnum() for ch in part) for part in (text[:first], text[first + 1:last], text[last + 1:]))
        and not bracket_order_valid(text)
        and bool(bracket_order_valid(mirror_brackets(text, lead)))
    )


def continues_latin(previous: str) -> bool:
    """Whether a line ends inside a Latin reference the next line continues: its last stretch with no
    Hebrew letter holds a Latin letter or § and an odd number of round brackets ("(Art." wrapped)."""
    tail = _LATIN_END.search(previous).group()
    return bool(re.search(r"[A-Za-z§]", tail)) and (tail.count("(") + tail.count(")")) % 2 == 1


_ROUND = re.compile(r"[()]")
_HEBREW_LETTER = re.compile(r"[\u05d0-\u05ea]")
_HEAD = re.compile(r"^[^\u05d0-\u05ea]*")
_SLASH_WRAP_END = re.compile(r"[\u05d0-\u05ea] (?P<bracket>[()])/(?P<identifier>[A-Z]{2,8})$")
_SLASH_WRAP_START = re.compile(r"[A-Z]{2,8}(?P<bracket>[()]) [\u05d0-\u05ea]")


def latin_wrap_brackets(text: str) -> tuple[str, Counter]:
    """Pair the two brackets of a Latin parenthetical split by a line wrap ("(framework agreements," /
    "Section 12)") in a paragraph's or cell's lines, joined by newlines: the first opens, the second
    closes. The conditions are ``LATIN_WRAP_BRACKETS.evidence``; whether the document mirrored its
    brackets does not matter, since a lone bracket has no partner to check it against."""
    lines = text.split("\n")
    changes: Counter = Counter()
    for k in range(len(lines) - 1):
        first, second = lines[k], lines[k + 1]
        if not (_HEBREW_LETTER.search(first) and _HEBREW_LETTER.search(second)):
            continue
        tail_at, head_end = _LATIN_END.search(first).start(), _HEAD.match(second).end()
        tail, head = first[tail_at:], second[:head_end]
        opens = [m.start() for m in _ROUND.finditer(tail)]
        closes = [m.start() for m in _ROUND.finditer(head)]
        if len(opens) != 1 or len(closes) != 1:
            continue
        o, c = opens[0], closes[0]
        if re.search(r"\w", tail[:o]) or re.search(r"\w", head[c + 1 :]):
            continue  # a bracket hugs the Latin run on its Hebrew side, or it is not this reference's
        if len(_ROUND.findall(first[:tail_at])) % 2 or len(_ROUND.findall(second[head_end:])) % 2:
            continue  # it may pair with a bracket elsewhere on its line
        if not re.search(r"[A-Za-z§]", tail[o + 1 :] + head[:c]):
            continue
        if tail[o] == "(" and head[c] == ")":
            continue
        for ch, want in ((tail[o], "("), (head[c], ")")):
            if ch != want:
                changes[(f"U+{ord(ch):04X}", want)] += 1
        lines[k] = first[: tail_at + o] + "(" + first[tail_at + o + 1 :]
        lines[k + 1] = second[:c] + ")" + second[c + 1 :]
    return "\n".join(lines), changes


def latin_slash_wrap(first: str, second: str) -> tuple[tuple[str, Counter], tuple[str, Counter]]:
    """Read a slash-delimited pair of Latin identifiers split between aligned Hebrew lines."""
    end = _SLASH_WRAP_END.search(first)
    start = _SLASH_WRAP_START.match(second)
    if not (end and start and not unpaired_brackets(first[:end.start()])
            and not unpaired_brackets(second[start.end():])):
        return (first, Counter()), (second, Counter())

    first_changes = Counter({("slash before Latin identifier", "slash after Latin identifier"): 1})
    second_changes: Counter = Counter()
    if end["bracket"] == ")":
        first_changes[("U+0029", "(")] += 1
    if start["bracket"] == "(":
        second_changes[("U+0028", ")")] += 1
    first = first[:end.start("bracket")] + "(" + end["identifier"] + "/"
    at = start.start("bracket")
    second = second[:at] + ")" + second[at + 1:]
    return (first, first_changes), (second, second_changes)


def brackets_mirrored_in(units: list[str]) -> bool:
    """The rtl_bracket_order evidence over a document's RTL lines. Only a line valid one way and not the
    other votes: a line whose brackets are all a Latin reference's own ("(Annual Report)") reads valid
    both ways, since mirroring keeps them, and says nothing about the Hebrew text's brackets."""
    as_read = mirrored = 0
    for text in units:
        valid, valid_mirrored = bool(bracket_order_valid(text)), bool(bracket_order_valid(mirror_brackets(text)))
        as_read += valid and not valid_mirrored
        mirrored += valid_mirrored and not valid
    return mirrored >= 3 and mirrored > 3 * as_read


def font_private_use_by_ocr(text: str, mapping: dict[str, str] | None = None) -> tuple[str, Counter]:
    """Apply a learned code -> letter map (the learning is ``heocr.pdf.fontmap``)."""
    mapping = mapping if mapping is not None else {"\uf01a": "ם"}
    changes: Counter = Counter()
    for code, letter in mapping.items():
        count = text.count(code)
        if count:
            changes[(f"U+{ord(code):04X}", letter)] += count
            text = text.replace(code, letter)
    return text, changes


def reversed_digit_groups(text: str) -> tuple[str, Counter]:
    """The repair's text change; the confirming OCR reading is checked in ``heocr.pdf.numbers``."""
    changes: Counter = Counter()
    if text.startswith("000,"):
        fixed = text[::-1]
        changes[(text, fixed)] += 1
        return fixed, changes
    return text, changes


def font_digit_glyphs(text: str, shown: str | None = None) -> tuple[str, Counter]:
    """The repair's text change: the token's digits replaced, in order, by the digits shown (separators
    kept). The contradicted font and each glyph's digit are found by ``heocr.pdf.fontdigits``; the default
    ``shown`` is the rule's example."""
    shown = shown if shown is not None else "2012"
    digits = iter(shown)
    changes: Counter = Counter()
    out = []
    for ch in text:
        if ch.isdigit():
            new = next(digits, ch)
            if new != ch:
                changes[(ch, new)] += 1
            out.append(new)
        else:
            out.append(ch)
    return "".join(out), changes


def font_digits_by_ocr(text: str, reading: str | None = None) -> tuple[str, Counter]:
    """The same text change as ``font_digit_glyphs``, with the digits OCR read (checked by
    ``heocr.pdf.reader._settle_unsure_digits``)."""
    return font_digit_glyphs(text, reading)
