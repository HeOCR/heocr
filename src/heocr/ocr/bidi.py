"""How a line of Hebrew, Latin and numbers is displayed: the Unicode bidirectional algorithm (UAX #9) for one line without
embeddings or Arabic. CRNN targets use a separate code-point order."""

from __future__ import annotations

import unicodedata

MARKS = "‎‏"
_HEBREW_QUOTES = "״׳"
_HEBREW_QUOTES_PLAIN = str.maketrans(_HEBREW_QUOTES, "\"'")
_MIRROR = str.maketrans("()[]{}<>«»≤≥‹›", ")(][}{><»«≥≤›‹")
# Unicode 16.0 BidiBrackets.txt: paired brackets (not quotation marks).
_OPEN = dict(zip(
    '([{༺༼᚛⁅⁽₍⌈⌊〈❨❪❬❮❰❲❴⟅⟦⟨⟪⟬⟮⦃⦅⦇⦉⦋⦍⦏⦑⦓⦕⦗⧘⧚⧼⸢⸤⸦⸨⹕⹗⹙⹛〈《「『【〔〖〘〚﹙﹛﹝（［｛｟｢',
    ')]}༻༽᚜⁆⁾₎⌉⌋〉❩❫❭❯❱❳❵⟆⟧⟩⟫⟭⟯⦄⦆⦈⦊⦌⦐⦎⦒⦔⦖⦘⧙⧛⧽⸣⸥⸧⸩⹖⹘⹚⹜〉》」』】〕〗〙〛﹚﹜﹞）］｝｠｣',
))
_CLOSE = frozenset(_OPEN.values())
_MIRROR.update(str.maketrans({**_OPEN, **{v: k for k, v in _OPEN.items()}}))


def _types(text: str, base: str) -> list[str]:
    """Each character's type once the weak ones are settled: L, R, EN or ON (rules W1 to W7)."""
    types: list[str] = []
    for ch in text:
        kind = unicodedata.bidirectional(ch)
        kind = "R" if kind == "AL" else kind
        types.append((types[-1] if types else base) if kind in ("NSM", "BN") else kind)
    for i in range(1, len(types) - 1):
        if types[i] in ("ES", "CS") and types[i - 1] == types[i + 1] == "EN":
            types[i] = "EN"
    i = 0
    while i < len(types):
        stop = i
        while stop < len(types) and types[stop] == "ET":
            stop += 1
        if stop > i and (i and types[i - 1] == "EN" or stop < len(types) and types[stop] == "EN"):
            types[i:stop] = ["EN"] * (stop - i)
        i = max(stop, i + 1)
    strong = None
    for i, kind in enumerate(types):
        if kind in "LR":
            strong = kind
        elif kind == "EN":
            types[i] = "L" if strong == "L" else "EN"
        else:
            types[i] = "ON"
    return types


def _levels(text: str, rtl: bool, pair_brackets: bool) -> list[int]:
    base = "R" if rtl else "L"
    types = _types(text, base)
    if not rtl:  # a number at the start of a left-to-right line stands as a Latin word does
        strong = "L"
        for i, kind in enumerate(types):
            if kind in "LR":
                strong = kind
            elif kind == "EN" and strong == "L":
                types[i] = "L"

    def side(kind: str) -> str:
        return "R" if kind == "EN" else kind

    if pair_brackets:
        stack, pairs = [], []
        for i, ch in enumerate(text):
            if ch in _OPEN and types[i] == "ON":
                stack.append((_OPEN[ch], i))
            elif ch in _CLOSE and types[i] == "ON":
                for k in range(len(stack) - 1, -1, -1):
                    if stack[k][0] == ch:
                        pairs.append((stack[k][1], i))
                        del stack[k:]
                        break
        for one, two in sorted(pairs):  # rule N0
            inside = {side(kind) for kind in types[one + 1:two]} - {"ON"}
            if base in inside:
                types[one] = types[two] = base
            elif inside:
                before = next((side(kind) for kind in reversed(types[:one]) if kind != "ON"), base)
                types[one] = types[two] = before if before != base else base
    i = 0
    while i < len(types):  # rules N1 and N2
        stop = i
        while stop < len(types) and types[stop] == "ON":
            stop += 1
        if stop > i:
            before = side(types[i - 1]) if i else base
            after = side(types[stop]) if stop < len(types) else base
            types[i:stop] = [before if before == after else base] * (stop - i)
        i = max(stop, i + 1)
    levels = [{"L": 2, "R": 1, "EN": 2}[kind] if rtl else {"L": 0, "R": 1, "EN": 2}[kind] for kind in types]
    for i in range(len(text) - 1, -1, -1):
        if not text[i].isspace():
            break
        levels[i] = int(rtl)
    return levels


def display(text: str, rtl: bool = True) -> str:
    """The line as it is seen, from left to right, without its direction marks."""
    return display_with_order(text, rtl)[0]


def display_with_order(text: str, rtl: bool = True) -> tuple[str, list[int]]:
    """Return the displayed line and its source character indices."""
    return _reorder(text, rtl, pair_brackets=True, base_first=True)


def _balanced(text: str) -> bool:
    stack = []
    for char in text:
        if char in _OPEN:
            stack.append(_OPEN[char])
        elif char in _CLOSE and (not stack or stack.pop() != char):
            return False
    return not stack


def logical_with_order(visual: str) -> tuple[str, list[int]]:
    """Undo legacy CRNN label order and return each character's visual index.

    The trainer uses the Python Unicode bidi backend, which omits L3 and N0.
    A recognized line can nevertheless contain a visually intact bracket pair.
    Use N0 only to preserve such pairs when legacy ordering breaks them.
    """
    text, order = _reorder(visual, True, pair_brackets=False, base_first=False)
    if any(char in _OPEN for char in visual) and _balanced(visual) and not _balanced(text):
        paired, paired_order = _reorder(visual, True, pair_brackets=True, base_first=False)
        if _balanced(paired):
            return paired, paired_order
    return text, order


def logical_with_plain_quotes(visual: str) -> str:
    """``logical_with_order``'s text with each gershayim and geresh ordered as a plain quotation mark. Both are Hebrew letters to
    the algorithm, so one that a CRNN reads for the closing quote of ``"Dell" (Latitude)`` parts the two English words, and they
    change places."""
    return "".join(visual[i] if visual[i] in _HEBREW_QUOTES else ch
                   for ch, i in zip(*logical_with_order(visual.translate(_HEBREW_QUOTES_PLAIN)), strict=True))


def logical_left_to_right(visual: str) -> str:
    """A CRNN's characters as the text of a left-to-right line, such as an English one with Hebrew words in it."""
    return _reorder(visual, False, pair_brackets=True, base_first=False)[0]


def _reorder(text: str, rtl: bool, *, pair_brackets: bool, base_first: bool) -> tuple[str, list[int]]:
    levels = _levels(text, rtl, pair_brackets)
    chars = [ch.translate(_MIRROR) if level % 2 else ch for ch, level in zip(text, levels)]
    order = list(range(len(text)))
    for level in range(max(levels, default=0), 0, -1):
        i = 0
        while i < len(order):
            stop = i
            while stop < len(order) and levels[order[stop]] >= level:
                stop += 1
            order[i:stop] = order[i:stop][::-1]
            i = max(stop, i + 1)
    if base_first:
        # L3: restore each sequence of combining marks to its base after reversal.
        i = 0
        while i < len(text):
            end = i + 1
            while end < len(text) and unicodedata.bidirectional(text[end]) == "NSM":
                end += 1
            if end > i + 1:
                for mark in range(i + 1, end):
                    order.remove(mark)
                at = order.index(i) + 1
                order[at:at] = range(i + 1, end)
            i = end
    order = [i for i in order if chars[i] not in MARKS]
    return "".join(chars[i] for i in order), order
