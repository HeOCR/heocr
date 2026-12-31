"""CPU recognition for already segmented Hebrew print lines."""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from functools import partial
from pathlib import Path
from typing import NamedTuple

from PIL import Image

from heocr.models import pin_sha256
from heocr.ocr.bidi import logical_left_to_right, logical_with_order, logical_with_plain_quotes
from heocr.ocr.convention import CONVENTIONS, CantillationRouter, infer_convention
from heocr.ocr.settle import SURE, digits_gone, latin_line, maqaf_as_seen, mostly_latin, pointed_words, quotes_as_seen, round_letters, scan_punctuation, settle, signed, values
from heocr.ocr.strokes import high_hyphens
from heocr.progress import counted

SCHEMA = "heocr.crnn.line.v1"
HEIGHT = 32          # the default and the first models' input height
HEIGHTS = (32, 48)   # input heights a model may declare (its ONNX input shape)
RESAMPLES = ("bilinear", "lanczos")   # filters a model may declare for scaling a crop to its height (metadata ``heocr.crnn.resample``)
STRIDE = 4
MAX_WIDTH = 2048
CROP_MARGIN_X = 0.15  # of the line's height, added at both ends of Tesseract's tight box (it can clip end glyphs)
CROP_MARGIN_Y = 0.05  # and above and below it (less: neighbouring lines' ascenders and descenders)
BATCH_LINES = 16      # lines read in one run by a model with a dynamic batch axis
ALTERNATIVE_MARGIN = 94  # try a second word when its weakest frame margin is below this many points
BATCH_SPREAD = 1.15   # the widest line of a run is at most this many times the narrowest (padding stays small)


_HEBREW_MARKS = re.compile(r"[א-ת]([\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7]{2,})")


def _canonical_mark_order(text: str, order: list[int]) -> tuple[str, list[int]]:
    """Sort Hebrew combining marks on each letter, with their CTC indices."""
    indices = list(range(len(text)))
    for match in _HEBREW_MARKS.finditer(text):
        start, end = match.span(1)
        indices[start:end] = sorted(range(start, end), key=lambda i: unicodedata.combining(text[i]))
    return "".join(text[i] for i in indices), [order[i] for i in indices]


def line_box(image, bbox, scale: float, margin_x: float = 0.0, margin_y: float = 0.0) -> tuple[int, int, int, int]:
    """Convert a working-raster box from points to clipped pixel bounds, grown by shares of its height."""
    x0, y0, x1, y1 = bbox
    full = x1 > x0 and y1 > y0   # an empty box stays empty
    grow_x, grow_y = (margin_x * (y1 - y0), margin_y * (y1 - y0)) if full else (0.0, 0.0)
    return (
        max(0, math.floor((x0 - grow_x) * scale)),
        max(0, math.floor((y0 - grow_y) * scale)),
        min(image.width, math.ceil((x1 + grow_x) * scale)),
        min(image.height, math.ceil((y1 + grow_y) * scale)),
    )


def input_width(width: int, height: int, target: int = HEIGHT) -> int:
    proportional = (width * target + height - 1) // height
    return min(MAX_WIDTH, max(STRIDE, ((proportional + STRIDE - 1) // STRIDE) * STRIDE))


_ZERO_IN_WORD = re.compile(r"(?<=[א-ת])0(?=[א-ת])")
# Two quote marks where print has one: inside a Hebrew word (a gershayim read as "", "' or '"), or doubled at a Hebrew word's edge.
_DOUBLED_IN_WORD = re.compile(r"(?<=[א-ת])(?:\"\"|\"'|'\"|״״|״׳|׳״)(?=[א-ת])")
_DOUBLED_AT_EDGE = re.compile(r"(?:(?<!\S)(\"\"|״״)(?=[א-ת])|(?<=[א-ת])(\"\"|״״)(?!\S))")
_FIGURE = re.compile(r"\d(?:[\d.,:/]*\d)?")
_CONTROLS = "\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
NUMBER_FLAG = "number_readers_differ"
WIDE_GAP = 4 / 3  # line heights from one character to the next: two fields stand there, with a space between them
_COMPARISON = re.compile(r"[<>≤≥]\s*[-−+]?[.\d]|\d%?\s*[<>≤≥]")
_LOOK_ALIKE = str.maketrans({"I": "1", "l": "1", "|": "1", "O": "0", "o": "0"})
_HEBREW_WORD = re.compile(r"[א-ת]{2,}")
UNSURE_LETTER = 0.90  # a word whose least sure letter is under this may give way to Tesseract's
SURE_WORD = 70.0  # Tesseract's confidence from which its word is taken there
_LATIN_WORD = re.compile(r"[0-9A-Za-z][0-9A-Za-z.,:/\-]*")
EMPTY_LINE_SURE = 60.0  # Tesseract's confidence in a line the model saw nothing in: of 777 such words on open scans 20 were printed
END_MARK_SURE = 80.0  # ... in a full stop or question mark the model left out at the end of a table cell's line
NIQQUD_LINE = 3  # marks in Tesseract's line: fewer are specks, and the line counts as printed without niqqud


def samekh_in_words(text: str) -> str:
    """A zero between two Hebrew letters is a samekh: no Hebrew word holds one, and in small print the two look alike.
    Two quote marks inside a Hebrew word, or doubled at its edge, are one: no Hebrew word holds two (a gershayim was read as
    two marks), and an opening or closing quote is printed once. A geresh before a closing quote ("עמ'") is left alone."""
    text = _DOUBLED_IN_WORD.sub(lambda m: "״" if "״" in m[0] or "׳" in m[0] else '"', text)
    text = _DOUBLED_AT_EDGE.sub(lambda m: (m[1] or m[2])[0], text)
    return _ZERO_IN_WORD.sub("ס", text)


def settle_look_alikes(text: str, first: str) -> str:
    """The model's line with "0" for its "o" and "I" for its "l" where ``first``, Tesseract's line, has the same word but for such
    look-alikes. In fonts such as Alef the model read "Item-01" as "ltem-o1", and "2009" as "2oo9". Nothing else is taken over:
    in other pairs the model is as often right."""
    known = {}
    for word in _LATIN_WORD.findall(first):
        known.setdefault(word.translate(_LOOK_ALIKE), word)

    def settle(match):
        word = match.group()
        other = known.get(word.translate(_LOOK_ALIKE))
        if other is None or other == word:
            return word
        number = {i for part in re.finditer(r"[0-9oO]+", word) if not re.search("[A-Za-z]", word[:part.start()][-1:] + word[part.end():][:1])
                  for i in range(part.start(), part.end())}  # parts of digits and o alone: not "co" in an address
        return "".join("0" if i in number and a in "oO" and b == "0" else "I" if a == "l" and b == "I" and word[i + 1:i + 2].islower() else a
                       for i, (a, b) in enumerate(zip(word, other)))

    return _LATIN_WORD.sub(settle, text)


def _letters_apart(one: str, two: str) -> int:
    """How many letters must be changed, added or taken out to get from one word to the other."""
    row = list(range(len(two) + 1))
    for i, a in enumerate(one, 1):
        before, row[0] = row[0], i
        for j, b in enumerate(two, 1):
            before, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, before + (a != b))
    return row[-1]


def settle_unsure_words(text: str, unsure, words) -> str:
    """The model's line with Tesseract's word in the place of a Hebrew word the model is ``unsure`` of. ``words`` are Tesseract's,
    with confidences. On faint print and bad copies the model mixes up letters that look alike, where Tesseract, which knows
    words, often has the right one. Only words that stand in the same place and differ in one or two letters, and only in a line
    without niqqud, where a word is one run of letters."""
    if not unsure or any(unicodedata.category(c) == "Mn" for c in text):
        return text
    other = [(match.group(), confidence) for word, confidence in words for match in _HEBREW_WORD.finditer(word)]
    own = list(_HEBREW_WORD.finditer(text))
    swaps = []
    for kind, a0, a1, b0, b1 in SequenceMatcher(None, [word for word, _ in other], [match.group() for match in own], autojunk=False).get_opcodes():
        if kind == "replace" and a1 - a0 == b1 - b0:
            for (word, confidence), match in zip(other[a0:a1], own[b0:b1]):
                if match.group() in unsure and confidence >= SURE_WORD and _letters_apart(word, match.group()) <= 2:
                    swaps.append((match.span(), word))
    for (start, end), word in reversed(swaps):
        text = text[:start] + word + text[end:]
    return text


def unwritable(text: str, alphabet) -> bool:
    """Whether a line holds print the model has no character for: niqqud, or a letter outside its alphabet."""
    missing = [c for c in text if c not in alphabet and not c.isspace() and c not in _CONTROLS]
    marks = sum(unicodedata.category(c) == "Mn" for c in missing)
    return marks >= NIQQUD_LINE or any(c.isalpha() for c in missing)


def _unwritable_for(reader, text: str, keep_points: bool = False) -> bool:
    if keep_points and _POINT.search(text):  # a reader can have the points in its alphabet and still leave them out
        return True
    if getattr(reader, "convention_aware", False) is True and any(
        ("\u0591" <= char <= "\u05af" or char == "\u05bd") and char not in reader.alphabet
        for char in text
    ):
        return True
    return unwritable(text, reader.alphabet)


def comparison_lost(first: str, second: str) -> bool:
    """Whether Tesseract read a comparison sign beside a number and the model's line has other signs than its. A model that saw few
    such signs in training drops them or writes a letter or a digit instead: "T<49.1" became "T449.1"."""
    return bool(_COMPARISON.search(first)) and sorted(c for c in first if c in "<>≤≥") != sorted(c for c in second if c in "<>≤≥")


def _left_to_tesseract(first: str, reading: "LineReading") -> "LineReading | None":
    """The entry for a line that is mostly Latin and so keeps Tesseract's text but for codes, mail addresses and temperatures (``latin_line``): that text, and in
    ``signs`` the figures the two read differently. None for any other line."""
    if not mostly_latin(first, reading.text):
        return None
    text = latin_line(first, reading.text)
    one, two = Counter(figures(text)), Counter(figures(reading.text))
    signs = tuple(" ".join(filter(None, [*(a - b).elements(), sign])) for a, b, sign in ((one, two, reading.signs[0]), (two, one, reading.signs[1])))
    return LineReading(text, signs=signs, confidence=None if text == first else reading.confidence)


def figures_differ(first: str, second: str) -> bool:
    """Whether two readings of a line hold different figures, in whatever order."""
    return Counter(_FIGURE.findall(first)) != Counter(_FIGURE.findall(second))


class LineReading(NamedTuple):
    """One line as the model reads it: its text, and each figure in it with the confidence of its least sure character.

    The model sees glyphs from left to right. ``text`` puts them in order as a line of a Hebrew page, ``left`` as a line of a
    left-to-right one; the two differ only where a line holds both directions or figures beside Latin letters."""

    text: str
    figures: tuple[tuple[str, float], ...] = ()
    left: str | None = None
    confidence: float | None = None  # 0-1, the mean over the frames that hold a character
    words: list[dict] | None = None  # with scores, when asked for: of ``scored``, the model's own text before any repair
    scored: str | None = None
    unsure: frozenset[str] = frozenset()  # its Hebrew words with a letter under ``UNSURE_LETTER``
    signs: tuple[str, str] = ("", "")  # Tesseract's numbers and the model's where only a sign or a separator differs
    high: frozenset[str] = frozenset()  # its hyphens that stand in the picture as high as a maqaf (``strokes.high_hyphens``)
    quoted: str | None = None  # ``text`` in its other order, where a gershayim or geresh beside Latin letters may be a quotation mark


def _slash_between_words(text: str, first: str, words) -> str:
    """Keep a confident slash where both readers agree on the two neighboring words."""
    for match in re.finditer(r"(?<![א-ת])([א-ת]{2,})([ \t]*/[ \t]*)([א-ת]{2,})(?![א-ת])", first):
        left, separator, right = match.groups()
        source = next(word for word in match[0].split() if "/" in word)
        if not any(word == source and confidence >= SURE for word, confidence in words):
            continue
        mistaken = re.compile(rf"(?<![א-ת]){left}[ \t]*ן[ \t]*{right}(?![א-ת])")
        if len(mistaken.findall(text)) == 1:
            text = mistaken.sub(lambda _: left + separator + right, text)
    return text


def _with_end_mark(text: str, first: str, words) -> str:
    """The line with the full stop or question mark Tesseract is sure of at its end, where the model read that last Hebrew word
    letter for letter and no mark after it."""
    seen, now = first.split(), text.split()
    if not seen or not now or seen[-1] != now[-1] + seen[-1][-1] or not re.search("[א-ת].*[^.?!…][.?]$", seen[-1] if len(seen[-1]) > 2 else ""):
        return text
    sure = next((confidence for word, confidence in reversed(words) if word == seen[-1]), None)
    return text + seen[-1][-1] if sure is not None and sure >= END_MARK_SURE else text


def _lone_quote(text: str) -> bool:
    """Does a quotation mark (a gershayim or a geresh too, but none of an abbreviation) stand without its partner?"""
    opened = False
    for match in re.finditer("[\"'“”„‟‘’‚‛״׳]", text):
        before, after = text[:match.start()][-1:], text[match.end():][:1]
        if before.isalnum() and after.isalnum() or not opened and match[0] in "'׳" and "א" <= before <= "ת":  # צה״ל, עמ׳
            continue
        opens = (not before or before.isspace() or before in "([{") and bool(after.strip())
        if opens == opened:
            return True
        opened = opens
    return opened


_NUMBER_LIST = re.compile(r"[\d,;. ]+")


def _right_to_left_list(seen: str, first: str) -> bool:
    """Whether a line of numbers, as it looks from the left, is a list that starts at the right: each comma of ``1 ,5 ,12`` stands
    against the number at its right. Tesseract reads such a line from the left, so its order says nothing. One comma that
    Tesseract has inside an amount (``12,500``) is no list."""
    commas = len(re.findall(r"\d +[,;](?=\d)", seen))
    if not commas or not _NUMBER_LIST.fullmatch(seen) or re.search(r"\d[,;] +\d", seen):
        return False
    return commas > 1 or not re.search(r"\d,\d{3}(?!\d)", first)


def _goes_on_from_english(k: int, texts, boxes, cells=None) -> bool:
    """Whether line ``k`` stands right under an English line, or under numbers that do: a list of numbers there goes on from the
    left, however its commas stand. ``cells`` says which cell each line is in; only lines of one cell count."""
    while True:
        x0, y0, x1, y1 = boxes[k]
        above = [j for j, (left, top, right, bottom) in enumerate(boxes)
                 if j != k and (cells is None or cells[j] == cells[k]) and texts[j].strip() and top < y0
                 and bottom <= (y0 + y1) / 2 and y0 - bottom < y1 - y0 and left < x1 and x0 < right]
        if not above:
            return False
        k = max(above, key=lambda j: boxes[j][3])
        if not _NUMBER_LIST.fullmatch(texts[k]):
            return bool(re.search("[A-Za-z]{2}", texts[k])) and not re.search("[א-ת]", texts[k])


def ordered_as(reading: LineReading, first: str, words=(), *, restore_slashes: bool = True, english_above=None) -> LineReading:
    """The reading with its words in the order nearer to ``first``, Tesseract's text of the line, which knows its direction, and
    with its look-alikes settled by it. ``english_above`` is called to ask whether the line goes on from an English one."""
    if not first.strip():
        return reading
    reading = reading._replace(text=settle_look_alikes(reading.text, first), left=reading.left and settle_look_alikes(reading.left, first))

    def near(text):
        return SequenceMatcher(None, first, text, autojunk=False).ratio()

    if reading.quoted and _lone_quote(reading.text) and near(quoted := settle_look_alikes(reading.quoted, first)) > near(reading.text):
        reading = reading._replace(text=quoted)
    if reading.left is not None and reading.left != reading.text:
        english = re.search("[A-Za-z]{2}", reading.left) and not re.search("[א-ת]", reading.left + first)
        if english or near(reading.left) > near(reading.text) and not (
                _right_to_left_list(reading.left, first) and not (english_above and english_above())):
            reading = reading._replace(text=reading.left)
    signs = signed(first), signed(reading.text)
    if sorted(signs[0]) == sorted(signs[1]):
        signs = [], []
    text = settle(reading.text, first, words)
    if restore_slashes:
        text = _slash_between_words(text, first, words)
    seen, now = Counter(values(reading.text)), Counter(values(text))
    gone, new = list((seen - now).elements()), list((now - seen).elements())
    if sorted(re.sub(r"\D", "", number) for number in gone) == sorted(re.sub(r"\D", "", number) for number in new):  # "15.00" for the model's "1500"
        signs = signs[0] + new, signs[1] + gone
    gone, instead = digits_gone(reading.text, text)
    if gone and not (signs[0] or signs[1]):  # "A+" for the model's "A4", which is a size of paper too: nothing else would tell
        signs = instead, gone
    return reading._replace(text=text, signs=tuple(map(" ".join, signs)))


LISTED = 3  # numbers with a comma and a space after them, at least, in a line that lists numbers
_LISTED_NUMBER = re.compile(r"(?<![\d.])(?<!\d,)\d+(?=,\s+\d|\s+,\d)")
_COMMA_BETWEEN = re.compile(r"\d\s*,\s*(?=\d)")
_JOINED_NUMBERS = re.compile(r"(?<![\d./:-])(?<!\d,)\d+(?:,\d+)+(?![\d/:-]|[.,]\d)")


def may_join_numbers(text: str) -> bool:
    """Whether the line lists numbers and has two or more of them without a space between. An amount, "12,345", is no list."""
    return len(_COMMA_BETWEEN.findall(text)) >= LISTED and _JOINED_NUMBERS.search(text) is not None


def numbers_apart(text: str, other: str) -> str:
    """The model's line with the numbers of a list apart. It can miss the narrow space after a comma. "11, 12" of a Hebrew line,
    where 11 stands at the right, then comes out as one number, "12,11". Where ``other``, the table cells' model on the same
    line, has the same numbers apart, they are written as there."""
    if len(_LISTED_NUMBER.findall(other)) < LISTED:
        return text

    def apart(match):
        numbers = match[0].split(",")
        if re.search(rf"(?<![\d,]){match[0]}(?![\d,]*\d)", other):  # one number there too
            return match[0]
        found = []
        for order in (numbers[::-1], numbers):
            commas = [re.findall(rf"(?<!\d){left}(\s*,\s*){right}(?!\d)", other) for left, right in zip(order, order[1:])]
            if all(commas) and all(comma.strip() != comma for pair in commas for comma in pair):
                found.append(order[0] + "".join(pair[0] + number for pair, number in zip(commas, order[1:])))
        return found[0] if len(found) == 1 else match[0]

    return _JOINED_NUMBERS.sub(apart, text)


_DECIMAL = re.compile(r"(?:\d+|\d{1,3}(?:,\d{3})+)\.\d+")


def with_point(first: str, unsure: str) -> str | None:
    """Tesseract's text of a table cell with the decimal point that the model saw in its number, "79" for "7.9"; None where the
    two differ in anything else. ``unsure``: a reading that the model isn't sure enough of to be taken whole. Tesseract often
    misses the point, and the model is less sure of a number that has one."""
    ours, theirs = figures(unsure), figures(first)
    if len(ours) != 1 or len(theirs) != 1 or not _DECIMAL.fullmatch(ours[0]) or ours[0][-4:-3] == ".":  # "1.234" may be "1,234"
        return None
    whole = ours[0].replace(".", "")
    return first.replace(theirs[0], ours[0]) if theirs[0] in (whole, whole.replace(",", "")) else None


def _points_seen(reader, image, lines, boxes, refused, observed=None) -> dict[int, LineReading]:
    """The ``refused`` cells whose number has a decimal point by the model (``with_point``), by their place in ``lines``."""
    asked = [k for k in refused if len(found := figures(lines[k].text)) == 1 and "." not in found[0] and len(found[0]) > 1
             and not any(word.inserted for word in lines[k].words)]
    if not asked or not isinstance(reader, CrnnReader):
        return {}
    unsure = list(zip(asked, reader.read_many([image.crop(boxes[k]) for k in asked], gated=False)))
    if observed is not None:
        observed.update((k, r.text) for k, r in unsure if r is not None)
    return {k: LineReading(text, reading.figures, confidence=reading.confidence)
            for k, reading in unsure if reading and (text := with_point(lines[k].text, reading.text))}


def _settles_words(reader) -> bool:
    """Whether the model is the reader of modern scans (or the caller's own), for which ``settle_unsure_words`` was chosen."""
    return getattr(reader, "settles_words", True)


def _settled_by(reader, reading: LineReading, words) -> str:
    """The line with the maqafs Tesseract saw and the picture bears out, and with its words where the line's reader is unsure, or for older print with
    Tesseract's niqqud on single words and its form of geresh and gershayim."""
    if _settles_words(reader):
        text = settle_unsure_words(reading.text, reading.unsure, words)
    else:
        text = quotes_as_seen(pointed_words(reading.text, words), words)
    return maqaf_as_seen(text, words, reading.high)


def _sureness(line) -> float:
    """Tesseract's average confidence in a line's words."""
    return sum(confidence for _, confidence in line._words) / len(line._words) if line._words else 0.0


def figures(text: str) -> list[str]:
    return _FIGURE.findall(text)


def tesseract_figures(words) -> list[tuple[str, float]]:
    """The figures of Tesseract's words, ``(text, confidence)`` each, with the confidence of the word that holds each."""
    return [(figure, confidence) for text, confidence in words for figure in figures(text)]


def _share(values) -> float | None:
    return round(100 * min(values), 1) if values else None


def number_reading(words, text: str, reading: LineReading, bbox) -> dict:
    """The entry of ``checks.number_readings`` for a line whose two readings hold different figures. Only the figures that
    differ are in it; a side with none has the empty string and no confidence. Confidences are 0-100, as Tesseract's are."""
    first, second = Counter(figures(text)), Counter(figures(reading.text))
    only_first, only_second = first - second, second - first
    if not only_first and not only_second:  # the digits are the same, and a plus or a minus isn't
        return {"first": reading.signs[0], "second": reading.signs[1], "first_confidence": None, "second_confidence": None,
                "second_model": "crnn", "bbox": [round(v, 2) for v in bbox], "used": False}
    sure_first = [confidence for figure, confidence in tesseract_figures(words) if figure in only_first]
    named = [" ".join(filter(None, [*((only - Counter(sign.lstrip("+-±") for sign in signs.split())).elements()), signs]))  # "-17", and not "17 -17"
             for only, signs in zip((only_first, only_second), reading.signs)]
    return {"first": named[0], "second": named[1],
            "first_confidence": round(min(sure_first), 1) if sure_first else None,
            "second_confidence": _share([confidence for figure, confidence in reading.figures if figure in only_second]),
            "second_model": "crnn", "bbox": [round(v, 2) for v in bbox], "used": True}


def ctc_characters(tokens, alphabet: tuple[str, ...], sure=None, wide: float = math.inf) -> tuple[str, list[float]]:
    """Collapse adjacent repeats before removing CTC's blank (class zero). Returns the characters and, from the frames'
    probabilities ``sure``, each one's most certain frame. Characters ``wide`` frames apart or more get a space between
    them where the model wrote none: one trained on running text joins two fields of a form."""
    letters, certain = [], []
    previous, last = 0, None
    for frame, token in enumerate(tokens):
        probability = 1.0 if sure is None else float(sure[frame])
        if token and token != previous:
            letter = alphabet[token - 1].replace("\u05ba", "\u05b9")  # the holam of a vav has a code of its own that nobody writes
            if last is not None and frame - last >= wide and letter != " " and letters[-1] != " ":
                letters.append(" ")
                certain.append(1.0)
            letters.append(letter)
            certain.append(probability)
        elif token:
            certain[-1] = max(certain[-1], probability)
        if token:
            last = frame
        previous = token
    return "".join(letters), certain


def _second_word(probabilities, choices, alphabet, visual, left, right, text, start, end, logical=logical_with_order):
    """Find a distinct word with a small top-two Viterbi beam in its frame span."""
    paths = {((), 0): 0.0}
    for frame, candidates in zip(probabilities, choices, strict=True):
        following = {}
        for (prefix, previous), score in paths.items():
            for token in candidates:
                token = int(token)
                if not frame[token]:
                    continue
                emitted = prefix + (token,) if token and token != previous else prefix
                key = emitted, token
                candidate = score + math.log(frame[token])
                following[key] = max(following.get(key, -math.inf), candidate)
        paths = dict(sorted(following.items(), key=lambda item: -item[1])[:4])
    for prefix, _ in paths:
        candidate = "".join(alphabet[token - 1] for token in prefix)
        alternate, _ = logical(visual[:left] + candidate + visual[right:])
        suffix = len(text) - end
        word = alternate[start:len(alternate) - suffix]
        if (alternate.startswith(text[:start]) and alternate.endswith(text[end:])
                and len(alternate) >= start + suffix and word and not any(ch.isspace() for ch in word)
                and word != text[start:end]):
            return word
    return None


class CrnnReader:
    """A local SHA-256-pinned CRNN model with a dynamic-width, batch-one interface."""

    canonical_marks = False
    convention_aware = False
    pointing_prior = None
    resample = RESAMPLES[0]

    def __init__(
        self, model, sha256: str, *, canonical_marks: bool = False, convention: str | None = None,
        pointing_prior=None,
    ):
        expected = pin_sha256(sha256)
        if expected is None:
            raise ValueError("CRNN needs a 64-character model SHA-256")
        data = Path(model).read_bytes()
        self.sha256 = hashlib.sha256(data).hexdigest()
        if self.sha256 != expected:
            raise ValueError("CRNN model SHA-256 mismatch")
        try:
            import numpy as np
            from heocr._onnx import runtime

            ort = runtime()
        except ImportError as exc:
            raise ValueError("CRNN needs the optional heocr[crnn] dependencies") from exc

        options = ort.SessionOptions()
        options.log_severity_level = 3  # errors only: its warnings are about the model file, not the document
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        try:
            self._session = ort.InferenceSession(data, sess_options=options, providers=["CPUExecutionProvider"])
        except Exception as exc:
            # ORT exposes different exception classes for invalid model formats and graphs.
            raise ValueError("Cannot load the supplied CRNN ONNX model") from exc
        metadata = self._session.get_modelmeta().custom_metadata_map
        alphabet = json.loads(metadata.get("heocr.crnn.alphabet", "null"))
        if (metadata.get("heocr.crnn.schema") != SCHEMA or not isinstance(alphabet, list)
                or not alphabet or any(not isinstance(char, str) or len(char) != 1 for char in alphabet)
                or len(set(alphabet)) != len(alphabet)):
            raise ValueError("CRNN ONNX model has invalid line-reader metadata")
        inputs, outputs = self._session.get_inputs(), self._session.get_outputs()
        conventions = metadata.get("heocr.crnn.conventions")
        self.convention_aware = conventions is not None
        if len(inputs) != 1 + self.convention_aware or len(outputs) != 1:
            raise ValueError("CRNN ONNX model has unexpected inputs or outputs")
        image, logits = inputs[0], outputs[0]
        if self.convention_aware:
            tag = inputs[1]
            if (json.loads(conventions) != list(CONVENTIONS) or tag.name != "convention"
                    or tag.type != "tensor(int64)" or tag.shape != image.shape[:1]):
                raise ValueError("CRNN ONNX model has invalid convention input or metadata")
        if convention is not None and (not self.convention_aware or convention not in CONVENTIONS):
            raise ValueError("CRNN convention requires a convention-aware model and a known convention")
        self.convention = convention
        if pointing_prior is not None and not self.convention_aware:
            raise ValueError("a pointing prior requires a convention-aware CRNN model")
        self.pointing_prior = pointing_prior
        router = metadata.get("heocr.crnn.cantillation_router")
        if router is not None and not self.convention_aware:
            raise ValueError("a CRNN cantillation router requires a convention input")
        self._cantillation_router = CantillationRouter(router) if router is not None else None
        # The batch axis is either fixed to 1 or dynamic on both the image and the logits (a model that declares
        # it can read many lines of a page in one run; ``recognize_many`` uses that, ``recognize`` never needs it).
        batch_in, batch_out = image.shape[0] if len(image.shape) == 4 else None, logits.shape[0] if len(logits.shape) == 3 else None
        fixed, dynamic = (batch_in == 1 and batch_out == 1), (not isinstance(batch_in, int) and not isinstance(batch_out, int))
        if (image.type != "tensor(float)" or logits.type != "tensor(float)"
                or len(image.shape) != 4 or not (fixed or dynamic) or image.shape[1] != 1 or image.shape[2] not in HEIGHTS
                or isinstance(image.shape[3], int) or len(logits.shape) != 3
                or isinstance(logits.shape[1], int)
                or logits.shape[2] != len(alphabet) + 1):
            raise ValueError("CRNN ONNX model has incompatible image or logits dimensions")
        declared = metadata.get("heocr.crnn.height")
        if declared is not None and declared != str(image.shape[2]):
            raise ValueError("CRNN ONNX model metadata height differs from its input height")
        self.height = image.shape[2]
        # The filter the model's training lines were scaled with. Without the metadata it is the first models' BILINEAR.
        self.resample = metadata.get("heocr.crnn.resample", RESAMPLES[0])
        if self.resample not in RESAMPLES:
            raise ValueError("CRNN ONNX model has an unknown resample filter in its metadata")
        self.batchable = dynamic
        # A model may declare the lowest mean confidence at which it trusts a line: the optional metadata
        # ``heocr.crnn.min_confidence``, a number in (0, 1]. Without it nothing is gated.
        gate = metadata.get("heocr.crnn.min_confidence")
        self.min_confidence = None
        if gate is not None:
            try:
                self.min_confidence = float(gate)
            except ValueError:
                pass
            if self.min_confidence is None or not 0 < self.min_confidence <= 1:
                raise ValueError("CRNN ONNX model has an invalid minimum-confidence metadata value")
        self.alphabet = tuple(alphabet)
        self.canonical_marks = canonical_marks or self.convention_aware
        self._input, self._output = image.name, logits.name
        self._np = np
        self.version = f"onnxruntime {ort.__version__}"

    def recognize(self, crop) -> str | None:
        """The line's text in logical order, or None when the model declares a minimum confidence and
        the line falls below it (a CRNN writes text for rules and specks; the caller keeps Tesseract's)."""
        return self.recognize_many([crop])[0]

    def _tensor(self, crop):
        from PIL import Image

        width = input_width(*crop.size, self.height)
        image = crop.convert("L").resize((width, self.height), Image.Resampling[self.resample.upper()])
        return width, (1.0 - self._np.asarray(image, dtype=self._np.float32) / 255.0)

    def _read(self, frames, *, word_confidence=False, alternatives=True, gated=True) -> LineReading | None:
        """One line's reading from its frames; None below the model's minimum confidence, unless ``gated`` is false."""
        np = self._np
        tokens = frames.argmax(axis=-1)
        probabilities = np.exp(frames - frames.max(axis=-1, keepdims=True))
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        best = probabilities.max(axis=-1)
        # The mean over the frames that emit a character; a line that emits none is empty.
        confidence = float(best[tokens != 0].mean()) if (tokens != 0).any() else None
        if gated and self.min_confidence is not None and confidence is not None and confidence < self.min_confidence:
            return None
        characters, sure = ctc_characters(tokens, self.alphabet, best, WIDE_GAP * self.height / STRIDE)
        characters = round_letters(characters)
        # The model writes the line as it looks, left to right, and a figure stands the same way there as in the text.
        found = tuple((m.group(), min(sure[m.start():m.end()])) for m in _FIGURE.finditer(characters))
        unsure = frozenset(m.group()[::-1] for m in _HEBREW_WORD.finditer(characters) if min(sure[m.start():m.end()]) < UNSURE_LETTER)
        visual, _ = ctc_characters(tokens, self.alphabet)
        scored, words = self._words(tokens, probabilities, visual, alternatives) if word_confidence else (None, None)
        left = logical_left_to_right(characters)
        if self.canonical_marks:
            left = _canonical_mark_order(left, list(range(len(left))))[0]
        text = samekh_in_words(self._output_logical(characters)[0])
        quoted = None
        if ("״" in characters or "׳" in characters) and re.search("[A-Za-z]", characters):
            quoted = logical_with_plain_quotes(characters)
            if self.canonical_marks:
                quoted = _canonical_mark_order(quoted, list(range(len(quoted))))[0]
            quoted = samekh_in_words(quoted)
        return LineReading(text, found, samekh_in_words(left), confidence, words, scored, unsure, quoted=None if quoted == text else quoted)

    def _words(self, tokens, probabilities, visual: str, alternatives: bool) -> tuple[str, list[dict]]:
        """The model's own text, before any repair, and its words with their scores."""
        np = self._np
        text, order = self._output_logical(visual)
        if not order:
            return text, []
        # There is one emitted code point per nonblank run. Score its strongest
        # frame, and compare against the runner-up in that same frame.
        changes = np.flatnonzero(np.r_[True, tokens[1:] != tokens[:-1], True])
        spans = [(a, b) for a, b in zip(changes[:-1], changes[1:]) if tokens[a]]
        peaks = np.array([a + probabilities[a:b, tokens[a]].argmax() for a, b in spans])
        winners = probabilities[peaks, tokens[peaks]]
        runner_up = np.partition(probabilities[peaks], -2, axis=-1)[:, -2]
        scores = (winners, winners - runner_up, probabilities[peaks, 0])
        words = []
        for match in re.finditer(r"\S+", text):
            start, end = match.span()
            indices = order[start:end]
            sure, margin, blank = ([round(100 * float(values[i]), 4) for i in indices] for values in scores)
            word = {"text": match[0], "start": start, "end": end, "confidence": min(sure),
                    "letter_confidences": sure, "letter_margins": margin, "letter_blank_confidences": blank}
            left, right = min(indices), max(indices) + 1
            if alternatives and min(margin) < ALTERNATIVE_MARGIN and right - left == len(indices):
                first, last = spans[left][0], spans[right - 1][1]
                if last - first <= 96:
                    window = probabilities[first:last]
                    chosen = tokens[first:last]
                    competitors = window.copy()
                    competitors[np.arange(len(chosen)), chosen] = -1
                    choices = zip(chosen, competitors.argmax(axis=-1), strict=True)
                    alternative = _second_word(window, choices, self.alphabet, visual, left, right, text, start, end, self._output_logical)
                    if alternative:
                        word["alternative"] = alternative
            words.append(word)
        return text, words

    @staticmethod
    def _logical(visual: str) -> tuple[str, list[int]]:
        """Reading order and the visual CTC index of each character."""
        return logical_with_order(visual)

    def _output_logical(self, visual: str) -> tuple[str, list[int]]:
        text, order = self._logical(visual)
        return _canonical_mark_order(text, order) if self.canonical_marks else (text, order)

    def _with_high(self, reading: LineReading | None, crop, frames) -> LineReading | None:
        """The reading with those of its hyphens that stand as high as a maqaf in the line's picture."""
        if reading is None or not re.search("[א-ת][\u0591-\u05c7]*-", reading.text):
            return reading
        tokens = [int(token) for token in frames.argmax(axis=-1)]
        starts = [k for k, token in enumerate(tokens) if token and token != (tokens[k - 1] if k else 0)]
        text, order = self._output_logical(ctc_characters(tokens, self.alphabet)[0])
        return reading._replace(high=high_hyphens(self._tensor(crop)[1], text, [(starts[k] + 0.5) * STRIDE for k in order]))

    def recognize_many(self, crops, *, word_confidence=False, alternatives=True):
        """Read lines as text, or return LineReading objects when scores are requested."""
        readings = self.read_many(crops, word_confidence=word_confidence, alternatives=alternatives)
        return readings if word_confidence else [None if reading is None else reading.text for reading in readings]

    def read_many(self, crops, *, word_confidence=False, alternatives=True, convention_evidence=None,
                  progress=None, gated=True, refused=None) -> list[LineReading | None]:
        """Read many line crops: each line's text and figures, or None below the model's minimum confidence, unless ``gated`` is false.

        If supplied, the refused mapping receives below-limit readings by input position.
        Dynamic batches group at most BATCH_LINES crops of similar widths and
        keep scores inside each crop's unpadded frames. ``progress`` is called with the number of lines read after each batch.
        """
        crops = list(crops)
        results: list[LineReading | None] = [None] * len(crops)
        read = 0
        for group, frames, tags in self._run_many(crops, convention_evidence):
            readings = [self._read(line, word_confidence=word_confidence, alternatives=alternatives, gated=gated)
                        for line in frames]
            if self.pointing_prior is not None:
                readings = self.pointing_prior.reread(self, frames, readings, tags)
            for i, line, reading in zip(group, frames, readings, strict=True):
                if refused is not None and reading is None:
                    # Decode the existing frames only. Never admit this text through the gate.
                    refused[i] = self._read(line, gated=False)
                results[i] = self._with_high(reading, crops[i], line)
            read += len(group)
            if progress is not None:
                progress(read)
        return results

    def frames_many(self, crops, *, convention_evidence=None, progress=None) -> list:
        """Each line's frames as log-probabilities over the model's classes (blank first), left to right as the image runs:
        what ``read_many`` reads, with no minimum confidence and no pointing prior. ``progress`` as there."""
        np = self._np
        crops = list(crops)
        results: list = [None] * len(crops)
        read = 0
        for group, frames, _ in self._run_many(crops, convention_evidence):
            for i, line in zip(group, frames, strict=True):
                line = line.astype(np.float64)
                results[i] = line - np.logaddexp.reduce(line, axis=-1, keepdims=True)
            read += len(group)
            if progress is not None:
                progress(read)
        return results

    def _run_many(self, crops, convention_evidence=None):
        """Run the model over a list of line crops in batches of similar widths. Yields each batch's crop indices, their
        unpadded frames (logits) and their convention tags (None for a model without a convention input)."""
        router = self._cantillation_router if self.convention_aware and self.convention is None else None
        tensors = [self._tensor(crop) for crop in crops]
        tags = None
        if self.convention_aware:
            if convention_evidence is not None and len(convention_evidence) != len(tensors):
                raise ValueError("CRNN convention evidence must match the line crops")
            evidence = convention_evidence if convention_evidence is not None else ("",) * len(tensors)
            if router is not None:
                tags = [CONVENTIONS.index(router.classify(crop, text)) for crop, text in zip(crops, evidence, strict=True)]
            else:
                tags = [CONVENTIONS.index(self.convention or infer_convention(text)) for text in evidence]
        order = sorted(range(len(tensors)), key=lambda i: tensors[i][0])
        groups, current = [], []
        for i in order:
            if current and (len(current) >= (BATCH_LINES if self.batchable else 1)
                            or tensors[i][0] > BATCH_SPREAD * tensors[current[0]][0]):
                groups.append(current)
                current = []
            current.append(i)
        if current:
            groups.append(current)
        for group in groups:
            widest = max(tensors[i][0] for i in group)
            batch = self._np.zeros((len(group), 1, self.height, widest), dtype=self._np.float32)
            for row, i in enumerate(group):
                batch[row, 0, :, :tensors[i][0]] = tensors[i][1]
            inputs = {self._input: batch}
            if tags is not None:
                inputs["convention"] = self._np.asarray([tags[i] for i in group], dtype=self._np.int64)
            try:
                logits, = self._session.run([self._output], inputs)
            except Exception as exc:
                raise ValueError("CRNN ONNX line inference failed") from exc
            if logits.shape != (len(group), widest // STRIDE, len(self.alphabet) + 1):
                raise ValueError("CRNN ONNX model returned incompatible line logits")
            frames = [logits[row, :tensors[i][0] // STRIDE] for row, i in enumerate(group)]
            yield group, frames, None if tags is None else [tags[i] for i in group]


# Without the reader of older print (a download), the bundled reader of modern documents reads old print in its place.
# DEV, 2026-12-10, letters CER, paired against Tesseract alone: non-Vilna Rashi-script lines -0.59 points [-0.95, -0.31];
# old-book crops, synthetic sentences and pointed print unchanged. Not literary print: there it read a modern sans font
# worse than Tesseract (synthetic DEV, +0.77 [+0.15, +1.54]). Not pointed print, whose marks it cannot write.
MODERN_STANDS_IN = frozenset({"heocr_phist_measured"})


def downloads_off(doc) -> bool:
    """Whether automatic model downloads are off for this document: offline mode, or a time limit."""
    import os

    offline = os.environ.get("HF_HUB_OFFLINE", "").upper() in {"1", "YES", "TRUE", "ON"}
    return offline or getattr(doc, "_deadline", None) is not None


def _specialist_path(doc, model):
    """Resolve a first-use specialist locally before allowing a bounded download."""
    from heocr import models

    try:
        return models.locate(model)
    except models.ModelError:
        if downloads_off(doc):
            raise
        return models.download(model.public_id, timeout=10)


def table_document(doc, engine):
    """Scope the modern cell reader to this table without changing the page reader."""
    from copy import copy
    from http.client import HTTPException

    from heocr import models

    settings = getattr(doc, "_ocr_settings", None) or {}
    if (not settings.get("line_reader") or settings.get("crnn_model")
            or getattr(engine, "lang", None) != "heocr_modern_measured"
            or (doc._crnn is not None and getattr(doc._crnn, "sha256", None) != models.LINE_READER.sha256)):
        return doc
    model = models.TABLE_LINE_READER
    key = ("line_reader", model.name)
    if key not in doc._ocr_engines:
        doc._ocr_engines[key] = None
        try:
            path = _specialist_path(doc, model)
        except (models.ModelError, HTTPException, OSError, ValueError):  # no file: the page's own reader reads the cells
            if "table_line_reader_unavailable" not in doc.flags:
                doc.flags.append("table_line_reader_unavailable")
            return doc
        try:
            reader = CrnnReader(path, model.sha256)
            reader.min_confidence = models.TABLE_READER_MIN_CONFIDENCE
            reader.settles_words = True
            doc._ocr_engines[key] = reader
        except (OSError, ValueError):  # onnxruntime or numpy is missing, which a download would not change
            pass
    reader = doc._ocr_engines[key]
    if reader is None:
        return doc
    scoped = copy(doc)
    scoped._crnn = reader
    doc.components[f"line_reader:{model.public_id}"] = f"sha256:{model.sha256}"
    return scoped


def _load_line_reader(doc, model) -> CrnnReader:
    """The pinned reader; the pointed one is downloaded on its first use. An older pointed reader never stands in for it."""
    from http.client import HTTPException

    from heocr.models import FULLYPOINTED_LINE_READER, POINTED_LINE_READER, ModelError, locate

    try:
        path = _specialist_path(doc, model) if model in (POINTED_LINE_READER, FULLYPOINTED_LINE_READER) else locate(model)
    except HTTPException as exc:
        raise ModelError(f"the download of {model.public_id} failed") from exc
    return CrnnReader(path, model.sha256)


def _pointing_prior(doc, reader):
    if getattr(doc, "_deadline", None) is None:
        from heocr.ocr.nakdan import installed_prior

        prior = installed_prior()
        if prior is not None:
            reader.pointing_prior = prior
            doc.components["pointing_prior:dicta-menaked"] = f"sha256:{prior.sha256}"


def _fullypointed_reader(doc):
    """Load only after a positive routing decision. Try at most once per document, even on failure."""
    if (getattr(doc, "options", {}).get("ocr") or {}).get("pointed_reader") != "fullypointed":
        return None
    from heocr.models import FULLYPOINTED_LINE_READER as model, ModelError

    key = ("line_reader", model.name)
    if key not in doc._ocr_engines:
        try:
            reader = _load_line_reader(doc, model)
            _pointing_prior(doc, reader)
            reader.canonical_marks = True
            reader.settles_words = False
            doc.components[f"line_reader:{model.name}"] = f"sha256:{reader.sha256}"
        except (ModelError, OSError, ValueError):
            doc.flags.append("fullypointed_line_reader_unavailable")
            reader = None
        doc._ocr_engines[key] = reader
    return doc._ocr_engines[key]


def line_reader_for(doc, tesseract_model: str) -> CrnnReader | None:
    """HeOCR's own line reader that goes with a Tesseract model (``heocr.models.LINE_READERS``), loaded once for the document; None
    when it cannot run here. The document then has a flag, and the command line says how to get the reader of older print.
    Old print without its reader gets the bundled modern reader instead (flag ``modern_line_reader_for_print``)."""
    from heocr.models import LINE_READER, LINE_READERS, POINTED_LINE_READER, PRINT_LINE_READER, ModelError

    model, limit = LINE_READERS[tesseract_model]
    key = ("line_reader", tesseract_model)
    if key not in doc._ocr_engines:
        try:
            if model is POINTED_LINE_READER:
                selected = _fullypointed_reader(doc)
                if selected is not None:
                    doc._ocr_engines[key] = selected
                    return selected
            reader = _load_line_reader(doc, model)
            if model is POINTED_LINE_READER:
                _pointing_prior(doc, reader)
            reader.canonical_marks = getattr(reader, "canonical_marks", False) or model.name == PRINT_LINE_READER.name  # convention readers set it
            if limit is not None:
                reader.min_confidence = limit
            reader.settles_words = model.name == LINE_READER.name  # ``settle_unsure_words`` was chosen on modern documents
            doc._ocr_engines[key] = reader
            doc.components[f"line_reader:{model.name}"] = f"sha256:{reader.sha256}"
        except (ModelError, OSError, ValueError):  # its file, onnxruntime or numpy is missing
            doc._ocr_engines[key] = None
            if model.name == POINTED_LINE_READER.name:  # pointed print falls back to the print reader, as before it had its own
                if "pointed_line_reader_unavailable" not in doc.flags:
                    doc.flags.append("pointed_line_reader_unavailable")
                doc._ocr_engines[key] = _print_reader_for_pointed(doc, limit)
                return doc._ocr_engines[key]
            flag = "line_reader_unavailable" if model.name == LINE_READER.name else "print_line_reader_unavailable"
            if flag not in doc.flags:
                doc.flags.append(flag)
            if tesseract_model in MODERN_STANDS_IN:
                stand_in = line_reader_for(doc, "heocr_modern_measured")
                if stand_in is not None:
                    doc._ocr_engines[key] = stand_in
                    if "modern_line_reader_for_print" not in doc.flags:
                        doc.flags.append("modern_line_reader_for_print")
    return doc._ocr_engines[key]


def _print_reader_for_pointed(doc, limit: float | None) -> CrnnReader | None:
    """The print reader with the pointed limit, for pointed print when heocr-reader-pointed is not installed."""
    from heocr.models import PRINT_LINE_READER, ModelError, locate

    try:
        reader = CrnnReader(locate(PRINT_LINE_READER), PRINT_LINE_READER.sha256)
    except (ModelError, ValueError):
        if "print_line_reader_unavailable" not in doc.flags:
            doc.flags.append("print_line_reader_unavailable")
        return None
    reader.canonical_marks = True
    if limit is not None:
        reader.min_confidence = limit
    reader.settles_words = False
    doc.components[f"line_reader:{PRINT_LINE_READER.name}"] = f"sha256:{PRINT_LINE_READER.sha256}"
    return reader


_POINT = re.compile("[\u05b0-\u05bc\u05c1\u05c2\u05c7]")
POINTED_LINE_MARKS = 1  # a line whose first reading holds this many niqqud marks is read again by the pointed reader
POINTED_PAGE_LINES = 3  # with this many such lines the page is partly pointed: all its lines are read again (lone marks the first reading lost)


POINTED_UPDATE_RETRY = 3600.0  # seconds: a failed download is not tried again on every document of a batch
_pointed_update_failed: float | None = None  # when it last failed (``time.monotonic``)


def _pointed_reader_path(doc):
    """The pinned pointed reader's file. Where only an earlier release's is installed, its successor is downloaded, by the rules
    of the other automatic downloads: not offline, not under a time limit. Where that is not possible the document is flagged
    ``pointed_line_reader_outdated``. Without any pointed reader nothing is downloaded and nothing flagged."""
    import time
    from http.client import HTTPException

    from heocr import models

    global _pointed_update_failed
    model = models.POINTED_LINE_READER
    try:
        return models.locate(model)
    except models.ModelError:
        if not models.older_pointed_reader_here():
            raise
    recent = _pointed_update_failed is not None and time.monotonic() - _pointed_update_failed < POINTED_UPDATE_RETRY
    if not recent and not downloads_off(doc):
        try:
            return models.download(model.public_id, timeout=10)
        except (models.ModelError, HTTPException, OSError, ValueError):
            _pointed_update_failed = time.monotonic()
    if "pointed_line_reader_outdated" not in doc.flags:
        doc.flags.append("pointed_line_reader_outdated")
    raise models.ModelError(f"model {model.public_id} is not downloaded; run: heocr --download-model pointed")


def _local_pointed_reader(doc):
    """The pointed line reader when it is installed (or an earlier one is, ``_pointed_reader_path``), loaded once for the
    document; else None."""
    from heocr.models import POINTED_LINE_READER, ModelError

    key = ("pointed_lines", POINTED_LINE_READER.name)
    if key not in doc._ocr_engines:
        try:
            reader = CrnnReader(_pointed_reader_path(doc), POINTED_LINE_READER.sha256)
        except (ModelError, OSError, ValueError):
            reader = None
        if reader is not None:
            _pointing_prior(doc, reader)
            reader.canonical_marks = True
            reader.settles_words = False
            doc.components[f"line_reader:{POINTED_LINE_READER.name}"] = f"sha256:{reader.sha256}"
        doc._ocr_engines[key] = reader
    return doc._ocr_engines[key]


# Marks onto the first reading's letters. This step never changes a letter: the first reading's text stays, every
# character but its marks, and the pointed model's frames are decoded forced to its letters, with marks free in front of
# each (``heocr.ocr.constrained_marks.point_letters``; the model writes a line as it looks, left to right, and a letter's
# marks just before it). Each letter the model sees gets the surest legal mark of each kind. The pointing prior (Dicta) is
# not used here.
POINTED_MARK_MIN = 0.3  # a mark's surest frame below this is not written (``point_letters``' default). On the 84 unpointed DEV
                        # pages (3,408 Hebrew lines, 156,621 letters) it wrote one mark (0.0006 per 100 letters; 0.0013 even at
                        # 0; under 0.05 at every minimum). The surest mark of a letter there: p50, p99 and p99.9 0, max 0.71
POINTED_LETTER_MIN = 0.3  # a letter whose surest frame is below this gets no marks (``point_letters``' default)
LINE_ALIGN_MIN = math.log(0.5)  # the mean over a line's letters of the log of each one's surest frame; below it the line
                                # stays as first read
LETTER_FLOOR = math.log(0.01)  # in that mean a letter counts at least this: one letter the first reader got wrong would
                               # otherwise leave a whole line of right letters without marks


class MarkDecoding(NamedTuple):
    """One line's constrained mark decoding: its text, its line score (None when nothing was aligned), the marks written,
    and whether the decoding was taken."""

    text: str
    score: float | None = None
    marks: int = 0
    taken: bool = False


def _strip_marks(text: str) -> str:
    return "".join(c for c in text if not unicodedata.category(c).startswith("M"))


def constrained_marks(first: str, frames, alphabet) -> MarkDecoding:
    """The first reading of a line with marks read from the pointed model's ``frames`` (log-probabilities) of the same
    crop, by ``point_letters``. Every character but the marks stays, byte for byte: where it would not, where the frames
    cannot carry the letters, or where the line scores under ``LINE_ALIGN_MIN``, the line stays as first read."""
    from heocr.ocr.constrained_marks import point_letters

    if frames is None or not first.strip():
        return MarkDecoding(first)
    pointing = point_letters(frames, alphabet, first, letter_min=POINTED_LETTER_MIN, mark_min=POINTED_MARK_MIN,
                             log_probabilities=True)
    if not pointing.aligned or not pointing.letters:
        return MarkDecoding(first)
    line = sum(max(math.log(sure) if sure > 0 else -math.inf, LETTER_FLOOR)
               for sure in pointing.letters.values()) / len(pointing.letters)
    if line < LINE_ALIGN_MIN or _strip_marks(pointing.text) != _strip_marks(first):  # never: letters, spaces, signs stay
        return MarkDecoding(first, line)
    return MarkDecoding(pointing.text, line, len(pointing.marks), True)


def _marks_again(reading: LineReading | None, frames, alphabet) -> LineReading | None:
    """A pointed line's reading with its marks read from the ``frames`` of another cut of the line. It stays as it was where it
    has no marks, holds two directions, or the frames do not carry its letters."""
    if reading is None or reading.left not in (None, reading.text) or (letters := _strip_marks(reading.text)) == reading.text:
        return reading
    marked = constrained_marks(letters, frames, alphabet)
    if not marked.taken:
        return reading
    text = _with_unwritten(marked.text, reading.text)
    return reading._replace(text=text, left=reading.left and text)


def _with_unwritten(marked: str, before: str) -> str:
    """``marked``, with the marks of ``before`` (the same letters) on each letter it has none on: it writes only the marks it
    is sure of."""
    new, old = _clusters(marked), _clusters(before)
    if len(new) != len(old):
        return marked
    return "".join(before[first:last] if end - start == 1 else marked[start:end]
                   for (start, end), (first, last) in zip(new, old, strict=True))


# ``doc.options["crnn"]["pointed_letters"]``, or else the environment variable HEOCR_POINTED_LETTERS (neither is in the CLI:
# for DEV arms), is "arbitrate" (the default, arm CA), "keep" (arm C: the pointed reader never changes a letter) or "union"
# (arm CU: C, plus on pages where the probe found marks the modern line reader's own dagesh, ``union_dagesh``). With
# "arbitrate", on a page where the probe found marks, the pointed reader's own reading of a line (letters and marks, the
# pointing prior applied) is taken in place of the marks put onto the first reading where all of these hold:
POINTED_CONFIDENCE_MARGIN = 0.05  # (a) its confidence beats the first reading's (0-1: the modern line reader's, or
                                  #     Tesseract's mean word confidence / 100) by more than this, as in 28290eb, which
                                  #     also never took a reading that changes figures, loses a comparison sign or reads a
                                  #     mostly Latin line, nor one of a line with print the pointed model cannot write
POINTED_ARBITRATE_SURE = 0.9      # (b) its own confidence is at least this
POINTED_ARBITRATE_LETTERS = 1     # (c) its Hebrew letters (marks aside) are as many as the first reading's, give or take this
POINTED_LETTERS = ("arbitrate", "keep", "union")  # the first is the default
_DAGESH, _RAFE = "\u05bc", "\u05bf"
_NO_DAGESH = "חע"


def pointed_letters(doc) -> str:
    """``arbitrate``, ``keep`` or ``union`` (see ``POINTED_LETTERS``); anything else is ``arbitrate``."""
    import os

    mode = (doc.options.get("crnn") or {}).get("pointed_letters") or os.environ.get("HEOCR_POINTED_LETTERS")
    return mode if mode in POINTED_LETTERS else POINTED_LETTERS[0]


def pointed_room(doc) -> bool | str:
    """Which of a photo's lines have their marks read from a second cut with more room below (``pieces.POINTED_BELOW``): none
    (False), all (True) or only those whose own cut goes through ink ("cut", ``pieces.cut_through``). From
    ``doc.options["crnn"]["pointed_room"]``, or else the environment variable HEOCR_POINTED_ROOM at 1 or cut (neither is in the
    CLI: for DEV arms). None by default: both helped a lot on photos of two books. On other pointed photos "cut" changed no
    figure, and all lines did not help."""
    import os

    asked = (getattr(doc, "options", None) or {}).get("crnn") or {}
    mode = asked["pointed_room"] if "pointed_room" in asked else {"1": True, "cut": "cut"}.get(os.environ.get("HEOCR_POINTED_ROOM"))
    return mode if mode is True or mode == "cut" else False


def _letters(text: str) -> str:
    """The Hebrew letters of a text (U+05D0-U+05EA, after NFD), without marks, punctuation, spaces or maqaf."""
    return "".join(_HEBREW_LETTER.findall(unicodedata.normalize("NFD", text)))


def arbitrated(pointed, text: str, sure: float | None, second) -> bool:
    """Whether, with "arbitrate", the pointed reader's own reading ``second`` of a line replaces the line first read as
    ``text`` with confidence ``sure`` (conditions a to c of ``POINTED_LETTERS``)."""
    return (second is not None and bool(second.text.strip()) and second.text != text and bool(text.strip())
            and sure is not None and second.confidence is not None
            and second.confidence > sure + POINTED_CONFIDENCE_MARGIN                                   # (a)
            and second.confidence >= POINTED_ARBITRATE_SURE                                             # (b)
            and abs(len(_letters(second.text)) - len(_letters(text))) <= POINTED_ARBITRATE_LETTERS      # (c)
            and not figures_differ(text, second.text) and not comparison_lost(text, second.text)
            and not mostly_latin(text, second.text) and not _unwritable_for(pointed, text))


def _clusters(text: str) -> list[tuple[int, int]]:
    """The spans of each character with the marks that follow it."""
    spans = []
    for i, char in enumerate(text):
        if unicodedata.category(char).startswith("M") and spans:
            spans[-1] = (spans[-1][0], i + 1)
        else:
            spans.append((i, i + 1))
    return spans


def _adds_points(first: str, second: str) -> bool:
    """Keep extra points only on the same letters, without replacing a mark the pointed reader saw."""
    if len(first) <= len(second) or _POINT.match(first) or _POINT.match(second):
        return False
    if _POINT.sub("", first) != _POINT.sub("", second):
        return False
    from heocr.ocr.constrained_marks import LETTERS, MARKS, legal_marks

    # A higher count can hide a vowel dropped on another word, a point on a
    # space or two vowels on one letter. Check just the clusters that changed.
    for (a, b), (c, d) in zip(_clusters(first), _clusters(second), strict=True):
        if first[a:b] == second[c:d]:
            continue
        marks = [ch for ch in first[a:b] if ch in MARKS]
        if first[a] not in LETTERS or Counter(_POINT.findall(second[c:d])) - Counter(marks):
            return False
        if len(legal_marks(first[a], ((mark, 1.0) for mark in marks))) != len(marks):
            return False
    return True


def union_dagesh(text: str, modern: str | None) -> tuple[str, int]:
    """Arm CU: ``text`` with the modern line reader's own dagesh (its reading ``modern`` of the same line) on each Hebrew letter
    where the two readings' letters match (difflib over the Hebrew letters alone, as markhead's tools/union_dagesh.py), unless
    that letter has a dagesh or a rafe already or is het or ayin. Only dagesh is added; every other character stays as it is.
    Returns the text and the dagesh added."""
    if not modern:
        return text, 0
    own, theirs = _clusters(text), _clusters(modern)
    mine = [k for k, (a, _) in enumerate(own) if "\u05d0" <= text[a] <= "\u05ea"]
    seen = [k for k, (a, _) in enumerate(theirs) if "\u05d0" <= modern[a] <= "\u05ea"]
    add = set()
    for a, b, size in SequenceMatcher(None, "".join(modern[theirs[k][0]] for k in seen),
                                      "".join(text[own[k][0]] for k in mine), autojunk=False).get_matching_blocks():
        for j in range(size):
            start, end = theirs[seen[a + j]]
            at, stop = own[mine[b + j]]
            if (_DAGESH in modern[start + 1:end] and text[at] not in _NO_DAGESH
                    and _DAGESH not in text[at + 1:stop] and _RAFE not in text[at + 1:stop]):
                add.add(mine[b + j])
    if not add:
        return text, 0
    pieces = []
    for k, (a, b) in enumerate(own):
        pieces.append(text[a] + "".join(sorted(text[a + 1:b] + _DAGESH, key=unicodedata.combining)) if k in add else text[a:b])
    out = "".join(pieces)
    return (out, len(add)) if _strip_marks(out) == _strip_marks(text) else (text, 0)


def marks_onto(pointed, crops, texts, sure=None, *, arbitrate=False, modern=None, roomy=None, count=lambda total: {}) -> tuple[list[str], dict]:
    """``constrained_marks`` for each line: its text (the first reading where nothing was taken), and the counts. With
    ``arbitrate``, the pointed reader's own reading where ``arbitrated`` against ``sure``, each line's first confidence.
    With ``modern``, each line's modern line reader's reading (or None), its dagesh too (``union_dagesh``). With ``roomy``, the
    lines cut with more room below, every mark is read there, and the letters still from ``crops``: they are read worse where
    they fill less of the image. A line that is None in ``roomy`` is read as without it. ``count(total)`` is ``heocr.progress.counted`` of the document: each time the lines are read is
    told of."""
    crops, texts = list(crops), list(texts)
    roomy = [None] * len(crops) if roomy is None else list(roomy)
    letters, seconds, chosen = list(texts), [], []
    if arbitrate and texts:
        seconds = pointed.read_many(crops, alternatives=False, convention_evidence=texts, **count(len(crops)))
        chosen = [i for i, (text, first, second) in enumerate(zip(texts, sure or [None] * len(texts), seconds, strict=True))
                  if arbitrated(pointed, text, first, second)]
        for i in chosen:
            if roomy[i] is not None:
                letters[i] = _strip_marks(seconds[i].text)
    cuts = [own if more is None else more for own, more in zip(crops, roomy, strict=True)]
    frames = pointed.frames_many(cuts, convention_evidence=texts, **count(len(crops))) if texts else []
    decoded = [constrained_marks(text, line, pointed.alphabet) for text, line in zip(letters, frames, strict=True)]
    scores = [d.score for d in decoded if d.score is not None]
    taken = sum(d.taken for d in decoded)
    out = [d.text for d in decoded]
    counts = {"lines_constrained": taken, "lines_left": len(decoded) - taken, "marks_added": sum(d.marks for d in decoded),
              "mean_align": round(sum(scores) / len(scores), 4) if scores else None}
    if arbitrate and texts:
        for i in chosen:
            out[i] = _with_unwritten(out[i], seconds[i].text) if roomy[i] is not None and decoded[i].taken else seconds[i].text
        counts["lines_arbitrated"] = len(chosen)
    if modern is not None:
        added = [union_dagesh(text, other) for text, other in zip(out, modern, strict=True)]
        out = [text for text, _ in added]
        counts["dagesh_added"] = sum(n for _, n in added)
    return out, counts


def _set_line_texts(changes) -> int:
    """Put new texts on lines, ``(block, line, text)`` each, and the blocks' text and flags after them. Returns the change in
    character count."""
    from heocr.textflags import text_flags

    blocks = {}
    for block, line, text in changes:
        if text == line.text:
            continue
        blocks.setdefault(id(block), (block, block.text))
        if line.words is not None and line._word_source is None:
            line._word_source = line.text
        line.text = text
        line._align_words()
    difference = 0
    for block, original in blocks.values():
        block.text = "\n".join(line.text for line in block.lines)
        difference += sum(not c.isspace() for c in block.text) - sum(not c.isspace() for c in original)
        stale = set(text_flags(original))
        block.flags[:] = [flag for flag in block.flags if flag not in stale] + text_flags(block.text)
    return difference


def _reread_flag(doc, before, after) -> None:
    if any(a != b for a, b in zip(before, after, strict=True)) and "pointed_lines_reread" not in doc.flags:
        doc.flags.append("pointed_lines_reread")


def pointed_lines(doc, reader, readings):
    """Partly pointed prose: which lines of a page read by the modern reader the pointed reader adds marks to, when the page
    probe did not find marks. A page that points only some words never reaches the pointed model by the page sample
    (``routes.detect_pointed``), and the modern reader misses lone marks. Where ``POINTED_PAGE_LINES`` lines show marks every
    line of the page is read again, else only those lines. Returns the pointed reader and the lines, or None (not this reader,
    turned off, no marked line, or the pointed model not here)."""
    from heocr.models import LINE_READER

    if (getattr(reader, "sha256", None) != LINE_READER.sha256 or getattr(reader, "convention_aware", False) is True
            or (doc.options.get("crnn") or {}).get("pointed_lines") is False):
        return None
    marked = [i for i, reading in enumerate(readings)
              if reading is not None and len(_POINT.findall(reading.text)) >= POINTED_LINE_MARKS]
    if not marked:
        return None
    if len(marked) >= POINTED_PAGE_LINES:
        marked = [i for i, reading in enumerate(readings) if reading is not None]
    pointed = _local_pointed_reader(doc)
    return None if pointed is None else (_fullypointed_reader(doc) or pointed, marked)


# One page path for all print. With the default model and the pointed line reader here, every page read by OCR is probed:
# a few of its lines are read by the pointed reader, and where marks appear the pointed model's frames of every line give
# that line's marks (``constrained_marks``), or its whole reading where that is surer (``arbitrated``). A document whose raster
# sample shows sustained marks never comes here: the pointed model reads all of it (``routes.detect_pointed``). That sample
# misses most phone photos.
POINTED_PROBE_LINES = 5          # lines spread evenly over the page's OCR text lines, read by the pointed reader first
POINTED_PROBE_LINE_LETTERS = 3   # a line with fewer Hebrew letters is not probed (page numbers, rules, specks)
# Marks appear when the probe readings hold routes.POINTED_MIN_LETTERS letters at routes.POINTED_MIN_DENSITY (the
# raster sample's and the line-crop route's own numbers), or when partly pointed prose shows in a few lines:
POINTED_PARTIAL_MARKS = 3        # a probe line with this many pointed letters ...
POINTED_PARTIAL_LINES = 2        # ... in this many of the probe lines
_HEBREW_LETTER = re.compile("[\u05d0-\u05ea]")


def _pointed_letters(text: str) -> int:
    from heocr.ocr.routes import point_density

    letters, density = point_density(text)
    return round(letters * density)


def _probe_indexes(texts) -> list[int]:
    """At most ``POINTED_PROBE_LINES`` lines, evenly spread over those with enough Hebrew letters."""
    eligible = [i for i, text in enumerate(texts) if len(_HEBREW_LETTER.findall(text)) >= POINTED_PROBE_LINE_LETTERS]
    if len(eligible) <= POINTED_PROBE_LINES:
        return eligible
    step = (len(eligible) - 1) / (POINTED_PROBE_LINES - 1)
    return [eligible[round(k * step)] for k in range(POINTED_PROBE_LINES)]


def marks_appear(readings) -> tuple[bool, dict]:
    """Whether the probe readings show pointed print, and their counts (the page signal)."""
    from heocr.ocr.routes import POINTED_MIN_DENSITY, POINTED_MIN_LETTERS, point_density

    texts = [reading.text for reading in readings if reading is not None]
    letters, density = point_density(" ".join(texts))
    partial = sum(_pointed_letters(text) >= POINTED_PARTIAL_MARKS for text in texts)
    found = letters >= POINTED_MIN_LETTERS and density >= POINTED_MIN_DENSITY or partial >= POINTED_PARTIAL_LINES
    return found, {"probe_lines": len(readings), "probe_letters": letters, "probe_density": round(density, 4),
                   "probe_marked_lines": partial}


def _pointed_pass_on(doc) -> bool:
    from heocr.contract import time_up

    return (getattr(doc, "_pointed_pass", False) is True and (doc.options.get("crnn") or {}).get("pointed_lines") is not False
            and not time_up(doc))


def probe_page(doc, crop, texts):
    """The page probe. ``crop(i)``: line i's image; ``texts``: per line, its first reading. Returns the pointed reader and the
    page signal where marks appear, else None (the probe did not run, or marks did not appear: then nothing changes)."""
    if not texts or not _pointed_pass_on(doc):
        return None
    probe = _probe_indexes(texts)
    if not probe:
        return None
    pointed = _local_pointed_reader(doc)
    if pointed is None:
        return None
    found, signal = marks_appear(pointed.read_many([crop(i) for i in probe], alternatives=False,
                                                   convention_evidence=[texts[i] for i in probe]))
    return (_fullypointed_reader(doc) or pointed, signal) if found else None


def _modern_readings(doc, crops, texts) -> list[str | None]:
    """Arm CU on a page Tesseract read alone: the modern line reader's (the bundled reader of the default model) reading of
    each line, or None."""
    reader = line_reader_for(doc, "heocr_modern_measured")
    if reader is None:
        return [None] * len(texts)
    return [None if reading is None else reading.text for reading in reader.read_many(crops, alternatives=False, **counted(doc, len(crops)))]


def pointed_page(doc, crop, texts, sure=None, roomy=None) -> tuple[list[str], dict | None]:
    """The page probe, then where marks appear every line's marks from the pointed model's frames (``marks_onto``). ``sure``:
    each line's first confidence (0-1 or None), for "arbitrate" only. ``roomy(i)``: line i's image with more room below, for
    the marks alone (``marks_onto``). Returns each line's text (the first reading
    where nothing changed) and the page signal (None where nothing ran)."""
    texts = list(texts)
    probed = probe_page(doc, crop, texts)
    if probed is None:
        return texts, None
    pointed, signal = probed
    mode, crops = pointed_letters(doc), [crop(i) for i in range(len(texts))]
    modern = _modern_readings(doc, crops, texts) if mode == "union" else None
    out, counts = marks_onto(pointed, crops, texts, sure, arbitrate=mode == "arbitrate", modern=modern,
                             roomy=[roomy(i) for i in range(len(texts))] if roomy else None, count=lambda total: counted(doc, total))
    signal.update(lines=len(texts), **counts)
    _reread_flag(doc, texts, out)
    return out, signal


def pointed_pieces(doc, image, pieces, read) -> tuple[list, dict | None]:
    """``pointed_page`` on a photo read piece by piece by Tesseract alone (the default model): the first reading is
    Tesseract's line. Each cut is the one ``read_pieces`` gives the line model: the piece straightened and level as
    photographed, since a piece's box is not a straight crop of the photo (it may lean or bend). With ``pointed_room`` the
    marks are read from a second cut. Returns ``read`` with the marks added, and the page signal."""
    from dataclasses import replace
    from statistics import median

    from heocr.ocr import pieces as found
    from heocr.ocr.tesseract import OcrWord

    if not read or not _pointed_pass_on(doc):
        return read, None
    gray = image.convert("L")
    paper = int(median(gray.resize((32, 32)).tobytes()))

    def crop(k, below=0.0):
        i = read[k][1]
        return found.cut(gray, pieces[i], found._near(pieces, i), paper, below)[0]

    wanted = pointed_room(doc)

    def room(k):
        more = crop(k, found.POINTED_BELOW)
        return more if wanted is True or found.cut_through(more, crop(k).height, pieces[read[k][1]]) else None

    texts, signal = pointed_page(doc, crop, [line.text for line, _ in read],
                                 [sum(line.confidences) / len(line.confidences) / 100 if line.confidences else None for line, _ in read],
                                 roomy=room if wanted else None)
    if signal is None:
        return read, None
    out = []
    for (line, i), text in zip(read, texts, strict=True):
        if text == line.text or any(word.inserted for word in line.words):
            out.append((line, i))
            continue
        parts = text.split()
        if len(parts) == len(line.words):  # each word keeps its box and confidence
            words = [replace(word, text=a, unconfirmed=word.unconfirmed and _strip_marks(a) == _strip_marks(word.text))
                     for a, word in zip(parts, line.words, strict=True)]
        else:  # an arbitrated reading with other words: they share the line's box by their length, the first on the right
            x0, y0, x1, y1 = line.bbox
            sure = sum(line.confidences) / len(line.confidences) if line.confidences else 0.0
            unit, right, words = (x1 - x0) / sum(len(a) + 1 for a in parts), x1, []
            for a in parts:
                words.append(OcrWord(a, [right - len(a) * unit, y0, right, y1], sure))
                right -= (len(a) + 1) * unit
            text = " ".join(parts)
        out.append((replace(line, text=text, confidences=[word.confidence for word in words], words=words), i))
    return out, signal


def pointed_blocks(doc, blocks, image, scale: float) -> tuple[int, dict | None]:
    """``pointed_page`` on the text blocks of a page Tesseract read alone (no line model): a scan page the line reader does
    not read, or a photo read whole. Returns the change in character count and the page signal."""
    lines = [(block, line) for block in blocks if block.lines and block.source == "ocr" and block.kind == "text"
             for line in block.lines]
    if not lines or not _pointed_pass_on(doc):
        return 0, None
    boxes = [line_box(image, line.bbox, scale, CROP_MARGIN_X, CROP_MARGIN_Y) for _, line in lines]
    keep = [k for k, (x0, y0, x1, y1) in enumerate(boxes) if x0 < x1 and y0 < y1]
    if not keep:
        return 0, None
    texts, signal = pointed_page(doc, lambda j: image.crop(boxes[keep[j]]), [lines[k][1].text for k in keep],
                                 [_sureness(lines[k][1]) / 100 for k in keep])
    if signal is None:
        return 0, None
    return _set_line_texts((*lines[k], text) for k, text in zip(keep, texts, strict=True) if not lines[k][1]._inserted), signal


SIGNED_LINE = 10  # times its height: a wider line holds more than one short figure
_MEASURED = re.compile(r"\d+(?:[.,]\d+)?(?:°[CF]?|[%₪$€£])|\d+[.,]\d{1,2}|(?P<bare>\d+)")


def signed_figures(reader, crops, texts, **options) -> dict[int, LineReading]:
    """The lines that hold one figure with a sign before it, by their place in ``crops``. The model saw few signs in training:
    a plus it drops, or writes as a 4 or a minus, and "±" lowers its confidence until the whole line is refused and
    Tesseract's "1790" stays for "+17°C". So the sign is told by its ink (``plusminus.leading_sign``) and the model reads
    the figure without it, by its own minimum confidence. A plus or minus before a bare whole number is left alone: "18+" and
    "5-" look the same in a Hebrew line. ``texts``: Tesseract's lines, for the record."""
    from heocr.ocr.plusminus import leading_sign

    found = {i: sign for i, crop in enumerate(crops)
             if 0 < crop.height and crop.width <= SIGNED_LINE * crop.height and (sign := leading_sign(crop))}
    bare = []
    for i, (_, end, _) in found.items():
        gray = crops[i].convert("L")
        margin = round(CROP_MARGIN_X * gray.height)
        figure = gray.crop((end + 1, 0, gray.width, gray.height))
        paper = sorted(gray.tobytes())[int(0.9 * gray.width * gray.height)]
        image = Image.new("L", (figure.width + margin, gray.height), paper)
        image.paste(figure, (margin, 0))
        bare.append(image)
    out = {}
    for (i, (sign, _, apart)), reading in zip(found.items(), reader.read_many(bare, **options) if bare else (), strict=True):
        match = reading and _MEASURED.fullmatch(reading.text.strip())
        if not match or match["bare"] and sign != "±":
            continue
        text = f"{sign}{' ' if apart and sign == '±' else ''}{match[0]}"
        number = sign + _FIGURE.match(match[0])[0]
        before = " ".join(signed(texts[i]))
        out[i] = reading._replace(text=text, left=text, signs=("", "") if text == texts[i] or before == number else (before, number), quoted=None)
    return out


_SPEECH_EDGE = r"""[\s"'״׳“”„«»()\[\]]*"""
_SPEECH = re.compile(rf"^{_SPEECH_EDGE}[-–—]{_SPEECH_EDGE}(?=[א-ת])")
_WORD_STOP = re.compile(r"""([א-ת]+)(?:\s*|["'״׳”’»]+(?=[!?][\s.]*$))([!?])""")
_DOTS = re.compile(r"[.…](?:[ \u00a0]?[.…])*")


def _pauses(text: str) -> int:
    """The pauses in a line: "…", or three or four dots, also set apart (". . ."). Longer rows of dots are leaders."""
    return sum(re.sub(r"[ \u00a0]", "", run) in ("…", "….", ".…", "...", "....") for run in _DOTS.findall(text))


def _keep_pauses(first: str, second: str) -> str:
    """``second`` with the pauses of ``first`` it has a stop or nothing for: at the end of the line, and after a word both read."""
    if _pauses(first) <= _pauses(second):
        return second
    end = re.search(r"([ \u00a0]?[.…](?:[ \u00a0]?[.…])*)[\"״”»’']*\s*$", first)
    if end and _pauses(end[1]):
        kept = re.sub(r"\s*[.,:;·]*([\"״”»’']*)\s*$", lambda m: end[1] + m[1], second, count=1)
        if _pauses(kept) > _pauses(second):
            second = kept
    for word, run in re.findall(r"([\u0591-\u05c7א-ת]+)([ \u00a0]?[.…](?:[ \u00a0]?[.…])*)", first):
        if _pauses(run) and _pauses(first) > _pauses(second):
            places = [m for m in re.finditer(r"([\u0591-\u05c7א-ת]+)[.,:;·]*(?=\s|$)", second) if _letters(m[1]) == _letters(word)]
            if len(places) == 1 and _letters(word):
                second = second[:places[0].end(1)] + run + second[places[0].end():]
    return second


def _lost_in_scan(first: str, second: str) -> bool:
    """Don't change a checked figure or discard a speech mark in the first reading of a scan.

    The page reader saw the whole margin. A tight line crop can clip the folio or the dash.
    Compare figures in order, including repeats. A quote or a bracket can adjoin a pause.
    """
    if figures(first) != figures(second):
        return True
    if _SPEECH.match(first) and not _SPEECH.match(second):
        return True
    # A stop after a word can turn into a period. Ignore isolated marks, and marks after a quote inside the line (often note
    # numbers). A mark that stood for a letter ("העיכו?" for "העיכול") may go: then the word before it isn't in the second reading.
    if "!" in first or "?" in first:
        stops, words = _WORD_STOP.findall(_strip_marks(first)), set(re.findall("[א-ת]+", _strip_marks(second)))
        marks = [mark for _, mark in stops]
        if any(marks.count(c) > second.count(c) for c in set(marks)) and (
                len(_letters(second)) <= len(_letters(first))
                or any(marks.count(mark) > second.count(mark) and word in words for word, mark in stops)):
            return True
    return _pauses(first) > _pauses(second)


def read_page_lines(doc, blocks, image, scale: float, *, punctuation=None, numeric_review=None, lists_reader=None) -> int:
    """Read the existing prose boxes in order. Return the change in character count. ``lists_reader`` gives the
    model that knows the spaces in lists of numbers (``numbers_apart``); it is asked for only when a line needs it."""
    from heocr.contract import time_up
    from heocr.textflags import text_flags

    reader = doc._crnn
    difference = 0
    work = []                                   # (block, boxes) of the blocks that can be read
    for block in blocks:
        if not block.lines or block.source != "ocr" or block.kind != "text":
            continue
        boxes = [line_box(image, line.bbox, scale, CROP_MARGIN_X, CROP_MARGIN_Y) for line in block.lines]
        if time_up(doc) or any(x0 >= x1 or y0 >= y1 for x0, y0, x1, y1 in boxes):
            block.flags.append("crnn_line_read_skipped")
            continue
        work.append((block, boxes))
    options = {"word_confidence": True} if doc.options.get("crnn", {}).get("word_confidence") else {}
    if getattr(reader, "convention_aware", False) is True:
        options["convention_evidence"] = [line.text for block, _ in work for line in block.lines]
    everything = reader.read_many([image.crop(box) for _, boxes in work for box in boxes], **options,
                                  **counted(doc, sum(len(boxes) for _, boxes in work)))  # one pass over the page's lines
    flat = [box for _, boxes in work for box in boxes]
    doc._pointed_probe = None
    marks = _pointed_plan(doc, reader, image, flat, [line for block, _ in work for line in block.lines], everything)
    with_sign = signed_figures(reader, [image.crop(box) for box in flat], [line.text for block, _ in work for line in block.lines],
                               **{key: value for key, value in options.items() if key == "word_confidence"})
    position = 0
    pauses = []
    for block, boxes in work:
        readings = everything[position:position + len(boxes)]
        own_sign = [None if line._inserted or line._scan_folio else with_sign.get(position + k)
                    for k, line in enumerate(block.lines)]
        position += len(boxes)
        original = block.text
        above = partial(_goes_on_from_english, texts=[line.text for line in block.lines], boxes=[line.bbox for line in block.lines])
        readings = [reading and ordered_as(reading, line.text, line._words, restore_slashes=_settles_words(reader), english_above=partial(above, k))
                    for k, (line, reading) in enumerate(zip(block.lines, readings, strict=True))]
        readings = [reading and reading._replace(text=_settled_by(reader, reading, line._words)) for line, reading in zip(block.lines, readings, strict=True)]
        joined = [k for k, reading in enumerate(readings) if lists_reader and reading and may_join_numbers(reading.text)]
        cells = lists_reader() if joined else reader
        for k, other in zip(joined, cells.read_many([image.crop(boxes[k]) for k in joined]) if cells is not reader else ()):
            if other is not None:
                readings[k] = readings[k]._replace(text=numbers_apart(readings[k].text, other.text))
        latin = [reading and _left_to_tesseract(line.text, reading) for line, reading in zip(block.lines, readings, strict=True)]
        readings = [entry if entry and entry.text != line.text else reading for entry, line, reading in zip(latin, block.lines, readings, strict=True)]
        latin = [entry and entry.text == line.text and entry for entry, line in zip(latin, block.lines, strict=True)]
        latin = [None if sign else line for line, sign in zip(latin, own_sign, strict=True)]
        notes = [number_reading(line._words, line.text, reading, line.bbox) for line, reading in zip(block.lines, latin, strict=True) if reading and any(reading.signs)]
        if notes and NUMBER_FLAG not in block.flags:
            block.flags.append(NUMBER_FLAG)
        readings = [None if line else reading for line, reading in zip(latin, readings, strict=True)]
        readings = [sign or reading for reading, sign in zip(readings, own_sign, strict=True)]
        kept = [reading is not None and not sign and (
                    line._inserted or _unwritable_for(reader, line.text, doc._keep_points)
                    or comparison_lost(line.text, reading.text)
                    or line._scan_folio and line.text != reading.text
                    or doc._keep_points and _lost_in_scan(line.text, reading.text))
                for line, reading, sign in zip(block.lines, readings, own_sign, strict=True)]
        doubtful = any(reading is None and not line for line, reading in zip(latin, readings, strict=True))
        if any(kept):  # Tesseract's line stays: the model has no character for what is printed there, or cannot see it
            block.flags.append("crnn_characters_missing")
            readings = [None if keep else reading for keep, reading in zip(kept, readings, strict=True)]
        empty = [reading is not None and not reading.text.strip() and bool(line.text.strip())
                 for line, reading in zip(block.lines, readings, strict=True)]
        if any(empty):  # a line Tesseract is sure of stays where the model saw nothing; what it was unsure of there is dirt
            block.flags.append("crnn_empty_line")
            readings = [None if nothing and _sureness(line) >= EMPTY_LINE_SURE else reading
                        for line, nothing, reading in zip(block.lines, empty, readings, strict=True)]
        if all(reading is None for reading in readings):
            if notes:
                block.checks = {**(block.checks or {}), "number_readings": [*((block.checks or {}).get("number_readings") or ()), *notes]}
            if doubtful:
                block.flags.append("crnn_low_confidence")
            continue
        # What the number check found in a line that keeps Tesseract's text still holds.
        stay = set(figures(" ".join(line.text for line, reading in zip(block.lines, readings, strict=True) if reading is None)))
        differ = [entry for entry in (block.checks or {}).get("number_readings") or ()
                  if stay.intersection(figures(f"{entry['first']} {entry['second']}"))]
        earlier = len(differ)
        differ += notes
        for line, reading, box in zip(block.lines, readings, boxes, strict=True):
            if reading is not None:
                if numeric_review is not None:
                    numeric_review.consider(block, line, reading, image, box)
                if figures_differ(line.text, reading.text) or any(reading.signs):
                    differ.append(number_reading(line._words, line.text, reading, line.bbox))
                if line._scan_digits:
                    from heocr.pdf.ocrretryfigures import corroborated

                    line._scan_digits = corroborated(line._scan_digits, reading.text, reading.figures)
                    line._scan_verified = True
                if line.text.startswith(("-", "–", "—")) or "…" in line.text or "..." in line.text:
                    pauses.append((block, line, line.text, box))
                line.text = reading.text
                if reading.words is not None:  # the scores belong to the model's own text; words a repair changed lose theirs
                    line.words, line._word_source = reading.words, reading.scored
                    line._align_words()
        block.text = "\n".join(line.text for line in block.lines)
        difference += sum(not c.isspace() for c in block.text) - sum(not c.isspace() for c in original)
        stale = set(text_flags(original)) | {"latin_from_second_reading"}
        if all(entry.get("used") is False for entry in differ[:earlier]):
            stale.add("numbers_from_second_reading")
        block.flags[:] = [flag for flag in block.flags if flag not in stale] + text_flags(block.text)
        if doubtful:
            block.flags.append("crnn_low_confidence_lines")
        found = block.ocr or {}
        block.ocr = {"engine": "crnn", "layout_engine": "tesseract", "dpi": round(scale * 72, 1),
                     "model_sha256": reader.sha256, "status": "unverified"}
        if found.get("mean_confidence") is not None:  # of the reading whose lines these are; whether the page stands is judged by it
            block.ocr |= {"layout_words": found.get("words", 0), "layout_confidence": found["mean_confidence"]}
        block.tool = reader.version
        block.checks = {"number_readings": differ} if differ else None
        if len(differ) > earlier + len(notes) and NUMBER_FLAG not in block.flags:
            block.flags.append(NUMBER_FLAG)
        if punctuation is not None:
            for line, box, reading in zip(block.lines, boxes, readings, strict=True):
                if reading is not None:
                    punctuation.consider(block, line, image, box)
    if punctuation is not None:
        difference += punctuation.apply(max(1, round(scale * 72)))
    if marks is not None:  # last, on the lines as they now read: the marks go onto those letters
        difference += _mark_page_lines(doc, marks, [(block, line) for block, _ in work for line in block.lines], image, flat)
    if pauses:  # the pointed reader can also have replaced the line
        difference += _set_line_texts((block, line, scan_punctuation(line.text, first, image, box))
                                      for block, line, first, box in pauses)
    return difference


def _pointed_plan(doc, reader, image, boxes, lines, readings):
    """Choose the lines to read with the pointed model.

    The probe uses the modern reading, or Tesseract's text and confidence where the modern reader
    abstains or the scan keeps Tesseract's pointed line. If the probe finds no marks, try the lines
    where the modern reader saw niqqud (``pointed_lines``). Return the reader, line indices, probe
    signal, first confidences and modern readings (the last three None for the older rule), or None.
    """
    from heocr.models import LINE_READER

    if getattr(reader, "sha256", None) != LINE_READER.sha256 or getattr(reader, "convention_aware", False) is True:
        return None
    # On a scan with a hidden layer, Tesseract's pointed lines stay. A rejected
    # reading's confidence must not veto the pointed reader's correction of those lines.
    first = [None if doc._keep_points and _POINT.search(line.text) else reading
             for line, reading in zip(lines, readings, strict=True)]
    texts = [reading.text if reading is not None else line.text for line, reading in zip(lines, first, strict=True)]
    probed = probe_page(doc, lambda i: image.crop(boxes[i]), texts)
    if probed is not None:
        sure = [reading.confidence if reading is not None else _sureness(line) / 100
                for line, reading in zip(lines, first, strict=True)]
        return probed[0], list(range(len(lines))), probed[1], sure, [reading and reading.text for reading in readings]
    older = pointed_lines(doc, reader, readings)
    if older is None:
        return None
    pointed, chosen = older
    if doc._keep_points:
        # Without a positive page probe the fallback sees only the modern
        # reader's hints. Use it on bare lines, not to erase existing points.
        chosen = [i for i in chosen if not _POINT.search(lines[i].text)]
    return (pointed, chosen, None, None, None) if chosen else None


def _mark_page_lines(doc, plan, lines, image, boxes) -> int:
    """``marks_onto`` the settled lines of the plan (``_pointed_plan``). Returns the change in character count."""
    from heocr.contract import time_up

    pointed, chosen, signal, sure, modern = plan
    texts = [lines[i][1].text for i in chosen]
    mode = pointed_letters(doc) if signal is not None else "keep"  # the older rule (no probe signal) is always arm C
    if time_up(doc):
        out, counts = texts, {"lines_constrained": 0, "lines_left": len(texts), "marks_added": 0, "mean_align": None}
    else:
        out, counts = marks_onto(pointed, [image.crop(boxes[i]) for i in chosen], texts, sure, arbitrate=mode == "arbitrate",
                                 modern=[modern[i] for i in chosen] if mode == "union" else None,
                                 count=lambda total: counted(doc, total))
    if doc._keep_points:
        # Extra points are useful only on the same text. A mistaken letter can
        # carry several marks. Keep the pointed reader's corrections to words
        # and punctuation, but never let it substitute a different number.
        for i, (before, after) in enumerate(zip(texts, out, strict=True)):
            if lines[chosen[i]][1]._scan_folio:
                lost = True
            elif _POINT.search(before):
                lost = figures(before) != figures(after) or _adds_points(before, after)
            else:
                lost = _lost_in_scan(before, after)
            out[i] = before if lost else _keep_pauses(before, after)
    if signal is not None:
        signal.update(lines=len(lines), **counts)
        doc._pointed_probe = signal
    _reread_flag(doc, texts, out)
    return _set_line_texts((*lines[i], text) for i, text in zip(chosen, out, strict=True))


def read_pieces(doc, image, pieces, read, scale: float) -> list:
    """The lines of a photo read piece by piece (``heocr.ocr.pieces``), with the model's text where it has one. Returns the pairs
    of line and piece as ``read`` has them; a piece Tesseract found no words in can come in. A line keeps Tesseract's text for
    the same reasons as on a page read whole. Each cut is the piece as photographed: the model saw bad photos in training, and
    reads those made ready for Tesseract worse.

    The model gives no boxes. Its words share the piece's box by their length; in a line whose words are as many as before
    each keeps its own. Words keep the confidence of Tesseract's line, by which a page read piece by piece is judged against
    the same page read whole; only where Tesseract found nothing is it the model's."""
    from statistics import median

    from heocr.contract import time_up
    from heocr.ocr import pieces as found
    from heocr.ocr.tesseract import OcrLine, OcrWord

    reader = doc._crnn
    if not pieces or time_up(doc):
        return read
    gray = image.convert("L")
    paper = int(median(gray.resize((32, 32)).tobytes()))
    first = {i: line for line, i in read}
    options, pointed = {}, getattr(reader, "convention_aware", False) is True
    if pointed:
        options["convention_evidence"] = [first[i].text if i in first else "" for i in range(len(pieces))]

    def cuts(below=0.0):
        return [found.cut(gray, piece, found._near(pieces, i), paper, below)[0] for i, piece in enumerate(pieces)]

    own, room = cuts(), pointed_room(doc)
    readings = reader.read_many(own, **options, **counted(doc, len(pieces)))
    if pointed and room and getattr(reader, "pointing_prior", None) is None:  # as in ``pointed_pieces``
        more = cuts(found.POINTED_BELOW)
        again = [i for i, piece in enumerate(pieces) if room is True or found.cut_through(more[i], own[i].height, piece)]
        evidence = [options["convention_evidence"][i] for i in again]
        frames = reader.frames_many([more[i] for i in again], convention_evidence=evidence, **counted(doc, len(again))) if again else []
        readings = list(readings)
        for i, line in zip(again, frames, strict=True):
            readings[i] = _marks_again(readings[i], line, reader.alphabet)
    out = []
    places = {i: place for place, (_, i) in enumerate(read)}
    above = partial(_goes_on_from_english, texts=[line.text for line, _ in read], boxes=[line.bbox for line, _ in read])
    for i, (piece, reading) in enumerate(zip(pieces, readings)):
        line = first.get(i)
        before = line.text if line is not None else ""
        if reading is not None:
            seen = [(word.text, word.confidence) for word in line.words] if line is not None else ()
            reading = ordered_as(reading, before, seen, restore_slashes=_settles_words(reader),
                                 english_above=partial(above, places[i]) if line is not None else None)
            reading = reading._replace(text=_settled_by(reader, reading, seen) if not _settles_words(reader) else maqaf_as_seen(reading.text, seen, reading.high))
        latin = _left_to_tesseract(before, reading) if line is not None and reading is not None else None
        if latin and latin.text != before:
            reading = latin
        elif latin:
            if any(latin.signs):
                line.number_readings = [*(line.number_readings or ()), number_reading([(word.text, word.confidence) for word in line.words], before, latin, [v / scale for v in line.bbox])]
            out.append((line, i))
            continue
        if (reading is None or not reading.text.strip() or line is not None and any(word.inserted for word in line.words)
                or _unwritable_for(reader, before, doc._keep_points) or comparison_lost(before, reading.text)):
            if line is not None:
                out.append((line, i))
            continue
        texts = reading.text.split()
        sure = (sum(line.confidences) / len(line.confidences) if line is not None and line.confidences
                else 100 * (reading.confidence or 0.0))
        if line is not None and len(line.words) == len(texts):
            words = [OcrWord(text, list(word.bbox), sure, unconfirmed=word.unconfirmed and text == word.text) for text, word in zip(texts, line.words)]
        else:
            x0, y0, x1, y1 = piece.bbox()
            unit, right, words = (x1 - x0) / sum(len(text) + 1 for text in texts), x1, []
            for text in texts:  # the first word of a Hebrew line is the rightmost
                words.append(OcrWord(text, [right - len(text) * unit, y0, right, y1], sure))
                right -= (len(text) + 1) * unit
        new = OcrLine(" ".join(texts), piece.bbox(), [sure] * len(words), (str(i), "0"), words,
                      word_order_restored=line is not None and line.word_order_restored)
        if figures_differ(before, new.text) or any(reading.signs):
            entry = number_reading([(word.text, word.confidence) for word in line.words] if line is not None else [],
                                   before, reading, [v / scale for v in new.bbox])
            new.number_readings = [entry]
        out.append((new, i))
    return out


def mark_blocks(doc, blocks) -> None:
    """Say in the blocks of a page read piece by piece whose reading their text is, as ``read_page_lines`` does."""
    for block in blocks:
        found = block.ocr or {}
        kept = {key: value for key, value in found.items() if key in ("dpi", "status")}
        block.ocr = {**kept, "engine": "crnn", "layout_engine": "tesseract", "model_sha256": doc._crnn.sha256,
                     "layout_words": found.get("words", 0), "layout_confidence": found.get("mean_confidence")}
        block.tool = doc._crnn.version


BOX_DARK = 60  # a solid box over a name is darker than this ...
BOX_FILL, BOX_WIDTH = 0.9, 0.35  # ... over this share of the line's height, for this many line heights along the line


def _solid_boxes(image, bbox) -> list[tuple[float, float]]:
    """The stretches along a line, in pixels of ``image``, that a solid dark box covers from the line's top to its foot."""
    x0, y0, x1, y1 = (int(v) for v in bbox)
    if x1 <= x0 or y1 <= y0:
        return []
    band = image.crop((x0, y0, x1, y1)).convert("L").point(lambda v: 1 if v < BOX_DARK else 0)
    width, height = band.size
    data = band.tobytes()
    found, start = [], None
    for x in range(width + 1):
        full = x < width and sum(data[x::width]) >= BOX_FILL * height
        if full and start is None:
            start = x
        elif not full and start is not None:
            if x - start >= BOX_WIDTH * height:
                found.append((x0 + start, x0 + x))
            start = None
    return found


def _apart_at_boxes(image, line, text: str) -> str:
    """The model's text with the space back where it joined two of Tesseract's words that a solid box stands between: the model
    reads a box over a name as nothing."""
    joined = {}
    for first, second in zip(line.words, line.words[1:]):
        if first.text + second.text in text.split():
            joined[first.text + second.text] = first, second
    boxes = _solid_boxes(image, line.bbox) if joined else []
    for word, (first, second) in joined.items():
        low, high = sorted((w.bbox[0] + w.bbox[2]) / 2 for w in (first, second))
        if any(low < (a + b) / 2 < high for a, b in boxes):
            words = text.split(" ")
            words[words.index(word)] = f"{first.text} {second.text}"
            text = " ".join(words)
    return text


def reread_lines(doc, image, lines, *, whole_rows: bool = False, cells=None, observed=None,
                 refused_cell=None) -> list[LineReading] | None:
    """Read OCR lines (boxes in pixels of ``image``) with the CRNN; None when any line cannot be read.

    Used for table cells, where Tesseract found the lines. A line Tesseract read as blank stays blank (a CRNN
    invents text for rules and specks). A line below the model's minimum confidence, with print the model has no
    character for, or where the model saw nothing keeps Tesseract's text (with the decimal point of the model's number, ``with_point``),
    and a group where the CRNN read no line, a line whose box is empty, or an expired time limit leaves the
    whole group to Tesseract. ``cells`` says which cell each line is in, when they are not all of one.
    For a single isolated cell, ``refused_cell`` collects a below-limit alternative for comparison
    after all the number checks. It never participates in choosing the text.
    """
    from heocr.contract import time_up

    reader = doc._crnn
    boxes = []
    for line in lines:
        box = line_box(image, line.bbox, 1.0, CROP_MARGIN_X, CROP_MARGIN_Y)
        if box[0] >= box[2] or box[1] >= box[3] or time_up(doc):
            return None
        boxes.append(box)
    to_read = [k for k, line in enumerate(lines) if line.text.strip()]
    options = {"convention_evidence": [lines[k].text for k in to_read]} if getattr(reader, "convention_aware", False) is True else {}
    if cells is not None or (refused_cell is not None and len(lines) == 1):
        from heocr.models import TABLE_LINE_READER

        if getattr(reader, "sha256", None) == TABLE_LINE_READER.sha256:
            options["refused"] = {}
    found = dict(zip(to_read, reader.read_many([image.crop(boxes[k]) for k in to_read], **options)))
    if observed is not None:
        observed.update((k, r.text) for k, r in found.items() if r is not None)
    pointed = {} if whole_rows or not _settles_words(reader) else _points_seen(
        reader, image, lines, boxes, [k for k in to_read if found[k] is None], observed)
    readings = []
    read_any = False
    above = partial(_goes_on_from_english, texts=[line.text for line in lines], boxes=[line.bbox for line in lines],
                    cells=range(len(lines)) if whole_rows else cells)
    for k, line in enumerate(lines):
        if k in pointed:
            readings.append(pointed[k])
            read_any = True
            continue
        reading = found[k] if k in found else LineReading("")
        seen = [(word.text, word.confidence) for word in line.words]
        reading = reading and ordered_as(reading, line.text, seen, restore_slashes=_settles_words(reader), english_above=partial(above, k))
        if reading and (whole_rows or not _settles_words(reader)):
            reading = reading._replace(text=_settled_by(reader, reading, seen))
        if reading is not None and len(line.words) > 1:
            reading = reading._replace(text=_apart_at_boxes(image, line, reading.text))
        if reading and _settles_words(reader):
            reading = reading._replace(text=_with_end_mark(reading.text, line.text, seen))
        if reading is not None and line.text.strip() and (latin := _left_to_tesseract(line.text, reading)):
            readings.append(latin)
            read_any = read_any or latin.text != line.text or any(latin.signs)
            continue
        if reading is not None and line.text.strip() and (
                # The cell reader already checked this text. Keep extra points only when
                # every other character agrees, including the figures beside the word.
                any(word.inserted for word in line.words) or _unwritable_for(reader, line.text)
                or (doc._keep_points and _adds_points(line.text, reading.text))
                or comparison_lost(line.text, reading.text) or not reading.text.strip()):
            reading = None
        readings.append(LineReading(line.text, tuple((f, c / 100) for f, c in tesseract_figures((w.text, w.confidence) for w in line.words)))
                        if reading is None else reading)
        read_any = read_any or (reading is not None and bool(line.text.strip()))
    if cells is None and refused_cell is not None:
        refused_cell.update(options.get("refused", {}))
    elif options.get("refused"):
        # Only row tables use temporary lines. Keep any accepted decimal check.
        sizes = Counter(cells)
        for i, other in options["refused"].items():
            k = to_read[i]
            if sizes[cells[k]] == 1 and readings[k].confidence is None:
                confidence = min((w.confidence for w in lines[k].words), default=None)
                if note := refused_figure(lines[k].text, other, lines[k].bbox, confidence):
                    lines[k].number_readings.append(note)
                    read_any = True
    return readings if read_any or not any(line.text.strip() for line in lines) else None


# A short reference or a number split by the OCR can have several separators.
_SINGLE_FIGURE = re.compile(r"[-+−(]?[0-9]+(?:[.,/ ][0-9]+)*[.)%]?")


def refused_figure(text, reading, bbox, confidence):
    """Report competing digits without using the refused reading as text."""
    first, second = text.strip(), reading.text.strip()
    if (reading.confidence is None or reading.confidence < 0.80
            or not _SINGLE_FIGURE.fullmatch(first) or not _SINGLE_FIGURE.fullmatch(second)
            or re.sub(r"\D", "", first) == re.sub(r"\D", "", second)):
        return None
    return {"first": first, "second": second, "used": False, "bbox": bbox,
            "first_confidence": confidence,
            "second_confidence": round(reading.confidence * 100, 1),
            "second_model": "crnn", "below_minimum": True}


def read_row_tables(doc, image, tables) -> dict[int, tuple[str | None, dict | None, tuple[tuple[str, float], ...]]]:
    """Read the cells of unruled tables (``heocr.pdf.ocrrows``) with the model: the text of each piece of a cell by the piece's
    id, with the entry for ``checks.number_readings`` where its figures differ from Tesseract's. A piece that keeps Tesseract's
    text, for the same reasons as a line, is not in it, or with None for a text if the two read other figures there.
    The last entry holds the figures the model saw before settling its text against Tesseract."""
    from heocr.ocr import table_signs
    from heocr.ocr.tesseract import OcrLine

    pieces, cells = [], []
    for cell in (cell for table in tables if not table.row_major for row in table.rows for cell in row):
        pieces += (inside := [piece for piece in cell if piece.text.strip()])
        cells += [id(cell)] * len(inside)
    lines = [OcrLine(piece.text, piece.bbox, [word.confidence for word in piece.words], words=list(piece.words)) for piece in pieces]
    seen = [k for k, line in enumerate(lines) if (box := line_box(image, line.bbox, 1.0, CROP_MARGIN_X, CROP_MARGIN_Y))[0] < box[2] and box[1] < box[3]]
    observed = {} if seen and table_signs.enabled(doc._crnn) else None
    readings = reread_lines(doc, image, [lines[k] for k in seen], cells=[cells[k] for k in seen], observed=observed) if seen else None
    out = {}
    for k, reading in zip(seen, readings or ()):
        line = lines[k]
        if reading.confidence is None:  # Tesseract's own text came back
            if any(reading.signs):
                out[id(pieces[k])] = None, number_reading([(word.text, word.confidence) for word in line.words], line.text, reading, line.bbox), ()
            elif line.number_readings:
                out[id(pieces[k])] = None, line.number_readings[0], ()
            continue
        entry = number_reading([(word.text, word.confidence) for word in line.words], line.text, reading, line.bbox) if figures_differ(line.text, reading.text) or any(reading.signs) else None
        out[id(pieces[k])] = reading.text, entry, reading.figures
    if observed is not None:
        for i, k in enumerate(seen):
            line = lines[k]
            key = id(pieces[k])
            chosen, entry, digits = out.get(key, (None, None, ()))
            if not any(ch.isdigit() for ch in chosen or line.text):
                continue
            box = line_box(image, line.bbox, 1.0, CROP_MARGIN_X, CROP_MARGIN_Y)
            raw = observed.get(i, "")
            checked, unsure = table_signs.check(image.crop(box), chosen or line.text, line.text, raw)
            if checked != (chosen or line.text):
                out.pop(key, None)  # the first reading was right, including its separator
            elif unsure:
                note = entry or {"first": line.text, "second": raw or line.text, "first_confidence": None,
                                 "second_confidence": None, "second_model": "crnn", "bbox": line.bbox, "used": False}
                out[key] = chosen, {**note, table_signs.FLAG: True}, digits
    return {**out, **_read_headed_rows(doc, image, tables)}


def _read_headed_rows(doc, image, tables):
    """Use the same full row the ordinary line reader had, with its text placed in cells."""
    rows = [[cell[0] for cell in row] for table in tables if table.row_major for row in table.rows]
    lines = [row[0].line for row in rows]
    readings = reread_lines(doc, image, lines, whole_rows=True) if lines else None
    if readings is None:
        return {}
    out = {}
    for row, line, reading in zip(rows, lines, readings, strict=True):
        if reading.confidence is None:
            continue
        tokens = reading.text.split()
        if len(tokens) != len(line.words) or any(len(word.text.split()) != 1 for word in line.words):
            continue
        by_word = {id(word): token for word, token in zip(line.words, tokens, strict=True)}
        texts = [" ".join(by_word[id(word)] for word in piece.words) for piece in row]
        if any(bool(figures(text)) != bool(figures(piece.text)) for piece, text in zip(row, texts, strict=True)):
            continue  # a number crossed an OCR word boundary
        for piece, text in zip(row, texts, strict=True):
            entry = None
            if figures_differ(piece.text, text):
                entry = number_reading([(word.text, word.confidence) for word in piece.words],
                                       piece.text, reading._replace(text=text, signs=("", "")), piece.bbox)
            out[id(piece)] = text, entry, reading.figures
    return out
