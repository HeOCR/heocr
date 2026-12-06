"""Set "<", ">" and brackets by the side their ink opens to on the page image.

Tesseract reads a line left to right and turns such marks itself where it takes the text as right to left, so a model has to
write the shape it sees. The Hebrew models do that in Hebrew text, but often write the turned mark inside a run of Latin letters
and numbers: "(p<0.001)" in a Hebrew sentence, and "<" in an English line. Tesseract's hOCR output gives the box of every
character, so the ink itself is looked at. Which character a shape stands for depends on the way the text runs at that place: in
"משקל < 50" the page shows ">", in "p < 0.001" it shows "<". That way is also read from the boxes, so a statement keeps its
meaning even in a line whose words came in another order.

A mark is changed only when its shape is clear and both its neighbours in the text agree on the way the text runs, and brackets
only when the line has no more of them without a partner than before. Letters and digits are never changed. "<" over a bar is
"≤", which the models cannot write.

Tesseract also gives the words of a spaced expression in a Hebrew line right to left ("(0.001 > )p"). An expression that starts
with Latin letters and has a comparison sign, "=" or ":" before a number is written as the page shows it, together with the
brackets around it. So is a name with its year in brackets, "(Cohen 1998)". A stop or bracket that stands beside Latin text but
belongs to the Hebrew around it goes to its place: ".(6mA" is "6mA)." from the right.

A line that changed also loses the invisible direction marks Tesseract put in, where its characters are seen in the same order
without them (``heocr.ocr.bidi``).
"""

from __future__ import annotations

import html
import math
import re
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, replace

from heocr.ocr.bidi import display
from heocr.ocr.plusminus import checked_reading
from heocr.repairs import unpaired_brackets

TURNED = {a: b for pair in ("<>", "≤≥", "()", "[]") for a, b in (pair, pair[::-1])}
_TURN = str.maketrans(TURNED)
COMPARISONS = "<>≤≥"
_BARRED = {"<": "≤", ">": "≥"}
_UNBARRED = {barred: bare for bare, barred in _BARRED.items()}
_MARK = re.compile(r"[<>()\[\]]")
_DIRECTION = re.compile("[\u200e\u200f]")
_HEBREW = re.compile("[א-ת]")
_LATIN = re.compile("[A-Za-z]")
# Latin letters, a sign and a number, as the page shows them from left to right. The "=" of a sum between numbers is no part of it.
_RELATION = re.compile(r"[A-Za-z][\w%.²/-]*\)?\s*[<>≤≥=:]\s*[-−+]?[.\d](?:[\d.,%]*\s*[<>≤≥=]\s*[-−+]?[.\d])*")
# In brackets of their own also a name and its year, or letters and a number with a dash between them. Letters and a number alone
# tell nothing: "(50 USD)" in Hebrew text is shown as "(USD 50)".
_BRACKETED = re.compile(r"[A-Z][a-z]+[.,]? (?:1[5-9]|20)\d\d(?!\d)|[A-Za-z] ?[-–] ?\d")
# The same at the end of a line, with the bracket closed on the next one: the page shows "Levy and Cohen 1998;)", "(" from the right.
_OPENED = re.compile(r"[A-Z][^()\[\]]*[A-Z][a-z]+[.,]? (?:1[5-9]|20)\d\d[a-z]?[;,]?[)\]]|[A-Z][a-z]+[.,]? (?:1[5-9]|20)\d\d[a-z]?[;,]?[)\]]")
_STOPS = ".,;:!?"
_NUMBER = re.compile(r"^[-−+]?\d[\d.,]*%?[\u200e\u200f]*$")
_LIMIT = re.compile(r"^([-−+]?\d[\d.,]*(?:%|[A-Za-z]{0,3}))([<>≤≥])([\u200e\u200f]*)$")
_WORD = re.compile(r"<span class='ocrx_word'")
_SYMBOL = re.compile(r"<span class='ocrx_cinfo' title='x_bboxes (-?\d+) (-?\d+) (-?\d+) (-?\d+);[^']*'>(.*?)</span>", re.DOTALL)
_TAG = re.compile("<[^>]*>")

CONTRAST = 40  # grey levels between paper and ink, at least
INK = 0.4  # of the way from paper to ink: a pixel of a stroke
OPEN = {"<>": 0.4, "()": 0.3, "[]": 0.18}  # of the mark's width: how far its ends reach past the middle, at least
BOTH = 0.15  # ... and half or a third of this much for each end by itself
FAR = 2.0  # times the mark's height: wider than any word space
POINT = 0.7  # of a sign's width is as far as the ink reaches in its middle rows, where the point is
ONE_STROKE = 0.75  # of a bracket's width is as far as the ink reaches in most rows: a letter has strokes on both sides
ALIKE = 0.25  # of a bracket's width: how much its halves may differ
SLENDER = 2.6  # times as high as wide: a bracket for sure, when it is shaped like one; a narrow digit can come near it
HIGH = 2.0  # times as high as wide: a bracket, at least


@dataclass
class Symbol:
    text: str  # one character, and perhaps a direction mark
    box: tuple[int, int, int, int]

    @property
    def x(self) -> float:
        return (self.box[0] + self.box[2]) / 2


def pages(hocr: str) -> list[list[str]]:
    """The markup of each page's words. Words without text are left out, as in the TSV reading."""
    out = []
    for page in hocr.split("class='ocr_page'")[1:]:
        out.append([word for word in _WORD.split(page)[1:] if _text(word)])
    return out


def _text(word: str) -> str:
    return html.unescape(_TAG.sub("", word.partition(">")[2])).strip()


def _symbols(word, markup: str) -> list[Symbol] | None:
    symbols = [Symbol(html.unescape(text), tuple(map(int, box))) for *box, text in _SYMBOL.findall(markup)]
    return symbols if symbols and "".join(symbol.text for symbol in symbols) == word.text else None


def symbols_of(lines, markup: list[str]) -> dict[int, list[Symbol]]:
    """The symbols of each word of the lines that hold a mark, by the word's id; nothing when the two outputs differ."""
    words = [(word, _MARK.search(line.text)) for line in lines for word in line.words]
    if len(words) != len(markup):
        return {}
    return {id(word): symbols for (word, marked), text in zip(words, markup) if marked and (symbols := _symbols(word, text))}


def restore(image, lines, known: dict[int, list[Symbol]], hebrew: bool) -> None:
    """Set the marks of ``lines`` in place. ``line.marks_turned`` counts the changes, ``line.marks_unsure`` the comparison signs
    whose shape or place was not clear: those stay as they were. ``hebrew``: the page is Hebrew, so a sentence ends on the left."""
    for line in lines:
        if not _MARK.search(line.text) or line.text != " ".join(word.text for word in line.words):
            continue
        before = line.text, list(line.words), [word.text for word in line.words], list(line.confidences)
        _set(image, line, known, hebrew)
        if unpaired_brackets(line.text) > unpaired_brackets(before[0]):  # the line itself speaks against what was seen
            line.text, line.words[:], texts, line.confidences[:] = before
            for word, text in zip(line.words, texts):
                word.text, word.marks_shown = text, False
            line.marks_turned, line.marks_unsure = Counter(), 0
            _set(image, line, known, hebrew, brackets=False)
        if line.text != before[0]:
            _drop_marks(line)


def _drop_marks(line) -> None:
    """Take out the direction marks that Tesseract put in and the line no longer needs: those without which its characters are
    seen in the same order, shown from right to left, and from left to right too when a program could take that from its first
    letter. Spaces don't count: a mark between two words can move the space to the far side of the second."""
    texts = [word.text for word in line.words]
    letter = re.search("[A-Za-zא-ת]", line.text)
    ways = (True,) if letter and _HEBREW.match(letter.group()) else (True, False)

    def look(words):
        return [display(" ".join(words), rtl).replace(" ", "") for rtl in ways]

    seen = look(texts)
    bare = [_DIRECTION.sub("", text) for text in texts]
    if bare != texts and all(bare) and look(bare) == seen:
        texts = bare
    else:
        for i, text in enumerate(texts):
            for k in range(len(text) - 1, -1, -1):
                if _DIRECTION.match(texts[i][k]):
                    less = [*texts[:i], texts[i][:k] + texts[i][k + 1:], *texts[i + 1:]]
                    if less[i] and look(less) == seen:
                        texts = less
    for word, text in zip(line.words, texts):
        word.text = text
    line.text = " ".join(texts)


def _set(image, line, known: dict[int, list[Symbol]], hebrew: bool, brackets: bool = True) -> None:
    own = [known.get(id(word)) for word in line.words]
    own = [symbols if symbols and "".join(symbol.text for symbol in symbols) == word.text else None for word, symbols in zip(line.words, own)]
    if not any(own):
        return
    own = [symbols and [Symbol(symbol.text, symbol.box) for symbol in symbols] for symbols in own]
    shapes: dict[int, tuple[Symbol, str | None]] = {}  # with the symbol: an id is its own only while it lives

    def shape(symbol):
        if id(symbol) not in shapes:
            shapes[id(symbol)] = symbol, shown(image, symbol) if brackets or _bare(symbol) in COMPARISONS else None
        return shapes[id(symbol)][1]

    for i, symbols in enumerate(own):
        if symbols:
            own[i] = _whole(symbols, shape)
            line.words[i].text = "".join(symbol.text for symbol in own[i])
    drawn = {id(word): _drawn(symbols, shape) for word, symbols in zip(line.words, own) if symbols}
    line.marks_turned += _as_shown(line, own, shape)
    changed, unsure = _turn(line, own, shape)
    line.marks_turned += changed
    line.marks_unsure += unsure
    if hebrew:
        line.marks_turned += _edges(line, own, drawn)
    _limits(line)
    line.text = " ".join(word.text for word in line.words)


def _limits(line) -> None:
    """A number and the sign that touches it, or that is alone with it in a line or between two rules, is a limit. It is written
    with the sign first in either direction: what reads "50 >" from left to right is "< 50"."""
    words = line.words
    for word, after in zip(words, [*words[1:], None]):
        if word.marks_shown and (match := _LIMIT.match(word.text)) and not (after and _beside(word, after)):
            number, sign, marks = match.groups()
            word.text = TURNED[sign] + number + marks
            line.marks_turned[sign, TURNED[sign]] += 1
    ends = [-1, *(i for i, word in enumerate(words) if word.text == "|"), len(words)]
    for start, stop in zip(ends, ends[1:]):
        if stop - start == 3 and is_sign(words[stop - 1]) and _NUMBER.match(words[start + 1].text):
            for values in (words, line.confidences):
                values[start + 1:stop] = values[start + 1:stop][::-1]
            sign = _DIRECTION.sub("", words[start + 1].text)
            words[start + 1].text = words[start + 1].text.replace(sign, TURNED[sign])
            line.marks_turned[sign, TURNED[sign]] += 1


def _beside(word, after) -> bool:
    """Whether the next word can be what a number is compared with: Latin letters or a number, a word space away."""
    gap = max(after.bbox[0] - word.bbox[2], word.bbox[0] - after.bbox[2])
    return after.text[:1].isalnum() and not _HEBREW.match(after.text) and gap < word.bbox[3] - word.bbox[1]


def _whole(symbols: list[Symbol], shape) -> list[Symbol]:
    """A sign the model wrote twice, both ways round ("<>"), as the one the page shows."""
    out: list[Symbol] = []
    for symbol in symbols:
        if out and _bare(symbol) in "<>" and _bare(out[-1]) in "<>" and _bare(symbol) != _bare(out[-1]):
            one, two = out[-1].box, symbol.box
            both = Symbol(symbol.text, (min(one[0], two[0]), min(one[1], two[1]), max(one[2], two[2]), max(one[3], two[3])))
            if both.box[2] - both.box[0] <= 1.2 * (both.box[3] - both.box[1]) and shape(both):
                out[-1] = both
                continue
        out.append(symbol)
    return out


def is_sign(word) -> bool:
    """Whether a word is a comparison sign the page shows, and not a piece of a number misread as one."""
    return word.marks_shown and word.text.strip("\u200e\u200f") in tuple(COMPARISONS)


_OUTER = re.compile(r"^((?:[.,;:]*[<>≤≥()\[\]\s])*)(.*?)((?:[<>≤≥()\[\]\s\u200e\u200f][.,;:]*)*)$", re.DOTALL)


def keep(words, reading: str) -> str:
    """A second reading of words, of their number, with the marks around it that the page shows: the number model reads them as
    they look, whichever way the text runs, and has no "<". It may take one for a digit, so beside a comparison sign it has to
    find as many digits as there were."""
    first = " ".join(word.text for word in words)
    reading = checked_reading(first, reading)
    compared = any(sign in first for sign in COMPARISONS) and any(word.marks_shown for word in words)
    if not compared and not (len(words) == 1 and words[0].marks_shown):
        return reading
    (before, own, after), (_, core, _) = _OUTER.match(first).groups(), _OUTER.match(reading).groups()
    if any(mark in own + core for mark in TURNED) or compared and sum(map(str.isdigit, core)) != sum(map(str.isdigit, own)):
        return first if compared else reading
    core = core.rstrip(".,;:") if after else core
    core = core.lstrip(".,;:") if before else core
    return before + core + after if own and core else first


@contextmanager
def kept(lines):
    """Read numbers of ``lines`` again inside this, and the marks the page shows around them stay (``keep``)."""
    held = [(line, word, replace(word)) for line in lines for word in line.words if word.marks_shown]
    yield
    for line, word, before in held:
        if word.text != before.text:
            word.text = keep([before], word.text)
            line.text = " ".join(word.text for word in line.words)


def _bare(symbol) -> str:
    return _DIRECTION.sub("", symbol.text)


def _turn(line, own, shape) -> tuple[Counter, int]:
    changes: Counter = Counter()
    unsure = 0
    for i, (word, symbols) in enumerate(zip(line.words, own)):
        if symbols is None or not _MARK.search(word.text):
            continue
        out = [symbol.text for symbol in symbols]
        unclear, brackets = [], [k for k, symbol in enumerate(symbols) if _bare(symbol) in "()[]"]
        for k, symbol in enumerate(symbols):
            mark = _bare(symbol)
            if mark not in TURNED:
                continue
            drawn = shape(symbol)
            ltr = _runs_right(line, symbols, i, k, mark) if drawn else None
            if ltr is None:
                unsure += mark in COMPARISONS
                unclear.append(k)
                continue
            meant = drawn if ltr else TURNED[drawn]
            if meant != mark:
                out[k] = symbol.text.replace(mark, meant)
                changes[mark, meant] += 1
                symbol.text = out[k]
        if len(brackets) == 2 and unclear in ([brackets[0]], [brackets[1]]):  # its partner tells which one it is
            one, two = (_bare(symbols[k]) for k in brackets)
            if one == two and one in ("([" if unclear == brackets[1:] else ")]"):
                k = unclear.pop()
                symbols[k].text = out[k] = out[k].replace(one, TURNED[one])
                changes[one, TURNED[one]] += 1
        word.text, word.marks_shown = "".join(out), not unclear
    return changes, unsure


def _runs_right(line, symbols, i: int, k: int, mark: str) -> bool | None:
    """Whether the text runs left to right at a mark: the character before it in the text is left of it on the page, and the one
    after it right of it. None when they disagree. It goes by the characters it touches; by the words beside it when it stands alone."""
    x = symbols[k].x
    before = next((s.x for s in reversed(symbols[:k]) if _bare(s) not in TURNED), None)
    after = next((s.x for s in symbols[k + 1:] if _bare(s) not in TURNED), None)
    if before is after is None:
        box = symbols[k].box
        near = {}  # words that stand beside the mark: not a table's rule, nor the far side of a column gap when the other is close
        for side, place in ((-1, i - 1), (1, i + 1)):
            if 0 <= place < len(line.words) and line.words[place].text != "|":
                other = line.words[place].bbox
                near[side] = max(other[0] - box[2], box[0] - other[2]), (other[0] + other[2]) / 2
        if len(near) == 2 and max(gap for gap, _ in near.values()) > FAR * (box[3] - box[1]) >= min(gap for gap, _ in near.values()):
            del near[max(near, key=lambda side: near[side][0])]
        before, after = (near[side][1] if side in near else None for side in (-1, 1))
    ways = {way for way in (None if before is None else before < x, None if after is None else after > x) if way is not None}
    return ways.pop() if len(ways) == 1 else None


def _middle(word) -> float:
    return (word.bbox[0] + word.bbox[2]) / 2


def _drawn(symbols: list[Symbol], shape) -> str:
    """A word as the page shows it, from left to right; NUL for a mark that is not clear."""
    return "".join((shape(symbol) or "\0") if _bare(symbol) in TURNED else _bare(symbol) for symbol in sorted(symbols, key=lambda s: s.x))


def _edges(line, own, drawn: dict[int, str]) -> Counter:
    """Put the stops and brackets around Latin words and numbers of a Hebrew line where they belong in the text.

    Tesseract writes such a word whole from left to right, with what touches it: ":CI)" for what reads "(CI:" from the right, and
    ".(6mA" for "6mA).". A stop left of a word follows it, and so does a bracket that has its partner across such a stop or a
    Hebrew word, or that stands right after the stop. Brackets with their partner in the same Latin text stay."""
    changes: Counter = Counter()
    steps = [_middle(b) - _middle(a) for a, b in zip(line.words, line.words[1:])]
    if sum(step > 0 for step in steps) > sum(step < 0 for step in steps):
        return changes  # an English line
    places = sorted(range(len(line.words)), key=lambda i: _middle(line.words[i]))
    part, parts, marks, partner = 0, {}, [], {}  # the stretch of Latin text each word is in; open brackets; what closes them
    for i in places:
        text = drawn.get(id(line.words[i]), line.words[i].text)
        if "\0" in text:
            return changes
        apart = bool(_HEBREW.search(text)) or text == "|"
        part += apart or text[:1] in _STOPS
        parts[i] = part
        part += apart
        for k, char in enumerate(text):
            if char in "([":
                marks.append((char, i, k))
            elif char in ")]" and marks and marks[-1][0] == TURNED[char]:
                _, *opened = marks.pop()
                partner[tuple(opened)], partner[i, k] = (i, k), tuple(opened)
    stretches: dict[int, list[int]] = {}
    for i in places:
        stretches.setdefault(parts[i], []).append(i)
    for part, words in stretches.items():
        texts = [drawn.get(id(line.words[i]), "") for i in words]
        if (words != list(range(words[0], words[0] + len(words))) or not all(own[i] for i in words) or _HEBREW.search("".join(texts))
                or not any(map(str.isalnum, "".join(texts))) or own[words[0]][0].x >= own[words[-1]][-1].x
                or any(_DIRECTION.sub("", line.words[i].text) != text for i, text in zip(words, texts))):
            continue  # not written from left to right, or settled already
        left, right = texts[0], texts[-1]

        def outside(i: int, k: int) -> bool:
            return (i, k) in partner and parts[partner[i, k][0]] != part

        first, last = 0, len(right)
        while first < len(left) and left[first] in _STOPS:
            first += 1
        stops = first
        while first < len(left) and left[first] in "([" and (outside(words[0], first) or stops and (words[0], first) not in partner):
            first += 1
        while last and right[last - 1] in ")]" and (outside(words[-1], last - 1) or stops and (words[-1], last - 1) not in partner):
            last -= 1
        before, after = right[last:][::-1].translate(_TURN), left[:first][::-1].translate(_TURN)
        if not before and not after:
            continue
        texts[-1] = right[:last]
        texts[0] = texts[0][first:]
        if not texts[0] or not texts[-1]:
            continue
        texts[0] = before + texts[0]
        texts[-1] += after
        for i, text in zip(words, texts):
            line.words[i].text = text + "".join(_DIRECTION.findall(line.words[i].text))
        changes += Counter((a, TURNED[a]) for a in right[last:] + left[:first] if a in TURNED)
    return changes


def _as_shown(line, own, shape) -> Counter:
    """Write the line's Latin expressions from left to right, as the page shows them. Returns the marks that changed."""
    changes: Counter = Counter()
    order = sorted(range(len(line.words)), key=lambda i: _middle(line.words[i]))
    start = 0
    while start < len(order):
        stop = start
        while stop < len(order) and own[order[stop]] and not _HEBREW.search(line.words[order[stop]].text):
            stop += 1
        if stop > start:
            changes += _expressions(line, own, shape, order[start:stop], start == 0 and stop < len(order))
        start = max(stop, start + 1)
    return changes


def _expressions(line, own, shape, run: list[int], ends: bool) -> Counter:
    """Words side by side without Hebrew letters, left to right: rewrite the expressions among them. ``ends``: a Hebrew line ends with
    them, on the left."""
    changes: Counter = Counter()
    if not any(_LATIN.search(line.words[i].text) for i in run):
        return changes
    seen, owner = "", []  # the run as the page shows it, and the word each character is in
    texts, starts = {}, {}
    for i in run:
        texts[i] = text = _drawn(own[i], shape)
        seen += " " if seen else ""
        starts[i] = len(seen)
        seen += text
        owner += ([owner[-1]] if owner else []) + [i] * len(text)
    groups: list[list[int]] = []
    matches = [(match, True) for match in _RELATION.finditer(seen)] + [(match, False) for match in _BRACKETED.finditer(seen)]
    for match, alone in sorted(matches, key=lambda item: item[0].start()):
        first, last = _group(seen, match.start(), match.end())
        if not alone and seen[first] not in "([":
            continue
        if groups and first < groups[-1][1]:
            groups[-1][1] = max(last, groups[-1][1])
        else:
            groups.append([first, last])
    opened = ends and not groups and _OPENED.fullmatch(seen) is not None
    if opened:
        groups.append([0, len(seen)])
    for first, last in groups:
        words = list(dict.fromkeys(owner[first:last]))
        places = sorted(words)
        if places != list(range(places[0], places[0] + len(places))) or any("\0" in texts[i] for i in words):
            continue
        new = [texts[i] for i in words]
        lead = re.match(r"[.,;:!?]+(?=[(\[A-Za-z])", new[0])
        if lead and first <= starts[words[0]] + lead.end():  # what ends the sentence stands left of the expression
            new[0] = new[0][lead.end():]
            new[-1] += lead.group()
        if opened:
            new[0], new[-1] = new[-1][-1].translate(_TURN) + new[0], new[-1][:-1]
        if new == [_DIRECTION.sub("", line.words[i].text) for i in places]:
            continue
        old = "".join(line.words[i].text for i in places)
        changes += _differences(old, "".join(new))
        new[-1] += "".join(_DIRECTION.findall(old))[-1:]
        moved = [(line.words[i], line.confidences[i]) for i in words]
        for place, text, (word, confidence) in zip(places, new, moved):
            word.text, word.marks_shown = text, any(char in TURNED for char in text)
            line.words[place], line.confidences[place] = word, confidence
            own[place] = None  # settled: its marks are as the page shows them
    return changes


def _differences(old: str, new: str) -> Counter:
    """The marks that turned between two writings of the same words."""
    gone, come = Counter(old) - Counter(new), Counter(new) - Counter(old)
    changes: Counter = Counter()
    for mark, count in gone.items():
        for meant in (TURNED.get(mark), _BARRED.get(mark), _BARRED.get(TURNED.get(mark))):
            same = min(count, come[meant]) if meant else 0
            if same:
                changes[mark, meant] += same
                come[meant] -= same
                count -= same
    return changes


def _group(seen: str, start: int, stop: int) -> tuple[int, int]:
    """The brackets around an expression, with what they hold; or the expression's own words."""
    depth = 0
    for left in range(start - 1, -1, -1):
        depth += (seen[left] in ")]") - (seen[left] in "([")
        if depth < 0:
            depth = 0
            for right in range(stop, len(seen)):
                depth += (seen[right] in "([") - (seen[right] in ")]")
                if depth < 0:
                    return left, right + 1
            break
    left = seen.rfind(" ", 0, start) + 1
    right = seen.find(" ", stop)
    return left, len(seen) if right < 0 else right


def shown(image, symbol) -> str | None:
    """The mark the page shows in a symbol's box, "≤" and "≥" included; None when its shape is not clear."""
    import numpy as np

    mark = _bare(symbol)
    pair = next(pair for pair in ("()", "[]", "<>") if mark in pair or _UNBARRED.get(mark, " ") in pair)
    x0, y0, x1, y1 = symbol.box
    wide, high = x1 - x0, y1 - y0
    if wide < 2 or high < 5:
        return None
    # Tesseract's box can miss a part of the mark, or hold its neighbour too.
    beside, above = max(wide // 3, high // (2 if pair == "<>" else 4)) + 2, high // 5 + 2
    left, top = max(0, x0 - beside), max(0, y0 - above)
    crop = np.asarray(image.crop((left, top, min(image.width, x1 + beside), min(image.height, y1 + above))).convert("L"), float)
    if 2 * np.median(crop) < np.percentile(crop, 1) + np.percentile(crop, 99):
        crop = 255 - crop  # light text on a dark ground
    paper, dark = np.percentile(crop, 90), np.percentile(crop, 1)
    if paper - dark < CONTRAST:
        return None
    ink = np.clip((paper - crop) / (paper - dark), 0, 1)
    parts, tall = _parts(ink >= INK), high * (0.4 if pair == "<>" else 0.8)  # a letter beside a bracket is lower than it
    if not parts:
        return None
    inside = [sum(x0 <= x + left < x1 and y0 <= y + top < y1 for y, x in part) for part in parts]
    most = max(range(len(parts)), key=inside.__getitem__)
    if not inside[most]:
        return None
    part, opens, barred = parts[most], None, False
    if pair == "<>" or wide <= 0.6 * high:
        if pair == "<>":
            part, barred = _above_bar(part)
        opens = _opens_right(ink, part, pair, tall)
        if opens is None:  # perhaps it touches its neighbour
            part, barred = [(y, x) for y, x in parts[most] if x0 <= x + left < x1], False
            opens = _opens_right(ink, part, pair, tall)
    edges = {0, ink.shape[1] - 1}  # what goes on past the crop has half its shape
    others = [(other, way) for other in parts if other is not parts[most] and not any(x in edges for _, x in other)
              and (way := _opens_right(ink, other, pair, tall, True)) is not None]
    if opens is None and len(others) == 1:
        part, opens = others[0]
    elif opens is not None and pair != "<>" and _slender(part) < SLENDER and any(way != opens and _slender(other) > 1.3 * _slender(part) for other, way in others):
        # Tesseract's box lies on a digit beside the bracket: "2" opens to one side too, but is wider.
        part, opens = max(others, key=lambda item: _slender(item[0]))
    if opens is None:
        return None
    drawn = pair[int(not opens)]
    return _BARRED[drawn] if pair == "<>" and (barred or _barred(parts, part)) else drawn


def _slender(part) -> float:
    ys, xs = [y for y, _ in part], [x for _, x in part]
    return (max(ys) - min(ys) + 1) / (max(xs) - min(xs) + 1)


def _opens_right(ink, part, pair: str, tall: float, strict: bool = False) -> bool | None:
    """Whether both ends of a stroke reach to the right of its middle (True) or to the left (False); None when it is not shaped
    like the pair, or lower than ``tall``. ``strict``, for ink outside the mark's own box: each end for itself."""
    import numpy as np

    if len(part) < 5:
        return None
    ys, xs = np.array(part).T
    width, height = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
    if height < tall or not (0.5 * width <= height <= 1.8 * width if pair == "<>" else height >= HIGH * width):
        return None
    weight = np.zeros_like(ink)
    weight[ys, xs] = ink[ys, xs]
    rows = weight[ys.min():ys.max() + 1]
    if not rows.sum(1).all():
        return None
    spans = [row.nonzero()[0] for row in rows]
    across = [int(span[-1] - span[0] + 1) for span in spans]
    if pair != "<>" and np.median(across) > ONE_STROKE * width:
        return None
    if pair == "<>" and max(across[int(height * 0.4):math.ceil(height * 0.6)]) > POINT * width:
        return None  # an arrow: its shaft runs through the point
    places = (rows * np.arange(ink.shape[1])).sum(1) / rows.sum(1)
    end = max(1, round(height * {"<>": 0.2, "()": 0.1, "[]": 0.05}[pair]))

    def between(a: float, b: float) -> float:
        return places[int(height * a):max(int(height * a) + 1, math.ceil(height * b))].mean()

    middle = between(0.4, 0.6)
    upper, lower = (places[:end].mean() - middle) / width, (places[-end:].mean() - middle) / width
    reach = (upper + lower) / 2
    # Its two halves are alike, but for a lean, which moves them by about half as much as the ends. Those of a lamed are not.
    if pair != "<>" and abs((between(0.2, 0.35) - between(0.65, 0.8)) / width - 0.55 * (upper - lower)) > ALIKE:
        return None
    if abs(reach) < OPEN[pair] or min(upper * reach, lower * reach) <= BOTH * abs(reach) / (2 if strict else 3):
        return None
    return bool(reach > 0)


def _above_bar(part) -> tuple[list[tuple[int, int]], bool]:
    """A sign without the bar that touches it from below, and whether there was one. No other row of it is inked right across."""
    xs = [x for _, x in part]
    top, width = min(y for y, _ in part), max(xs) - min(xs) + 1
    height = max(y for y, _ in part) - top + 1
    rows = Counter(y for y, _ in part)
    bar = [y for y in rows if y - top >= 0.6 * height and rows[y] >= 0.75 * width]
    if not bar:
        return part, False
    above = [(y, x) for y, x in part if y < min(bar)]
    return (above, True) if len(above) >= 5 else (part, False)


def _barred(parts, part) -> bool:
    """Whether a level bar as wide as the sign lies right under it."""
    bottom, left = max(y for y, _ in part), min(x for _, x in part)
    height, width = bottom - min(y for y, _ in part) + 1, max(x for _, x in part) - left + 1
    for other in parts:
        if other is part or not other:
            continue
        ys, xs = [y for y, _ in other], [x for _, x in other]
        if (min(ys) > bottom - height * 0.15 and min(ys) - bottom <= 0.5 * height and max(ys) - min(ys) + 1 <= 0.35 * height
                and 0.75 * width <= max(xs) - min(xs) + 1 <= 1.4 * width and abs(min(xs) - left) <= 0.3 * width):
            return True
    return False


def _parts(mask) -> list[list[tuple[int, int]]]:
    """The connected parts of a small mask, as ``(row, column)`` lists."""
    import numpy as np

    left = set(zip(*(values.tolist() for values in np.nonzero(mask))))
    out = []
    while left:
        stack, part = [left.pop()], []
        while stack:
            y, x = stack.pop()
            part.append((y, x))
            for near in ((y - 1, x - 1), (y - 1, x), (y - 1, x + 1), (y, x - 1), (y, x + 1), (y + 1, x - 1), (y + 1, x), (y + 1, x + 1)):
                if near in left:
                    left.discard(near)
                    stack.append(near)
        out.append(part)
    return out
