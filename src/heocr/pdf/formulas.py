"""Formulas inside a right-to-left line: where one starts and ends, from the marks as the page shows them.

A formula is drawn left to right as a whole. The line builder takes two numbers with a space between them for two runs of a
right-to-left line, as an RTL paragraph lays out "1, 2" or "5 + 3" that was typed into it, so "f(K) = K2 − 2" came out as
"2 − f(K) = K2". Both readings can look the same on the page, and nothing in it tells them apart but what stands there. Only
sure formulas are taken:

- it holds a letter, and its letters are variables (one letter, two that aren't a unit) or functions (``sin``): not
  "Excel 2019 = 5" and not "5 + 3 kg";
- it holds a relation ("=", "<", "∈"), or the signs between its numbers stand inside its brackets;
- operators stand between terms, and its brackets pair up. Two numbers side by side, a comma outside brackets, an arrow and
  any other mark end it. Brackets around the whole belong to the sentence.

One thing can tell them apart: "3 + x = 8" typed into a right-to-left line is laid out as "x = 8 + 3", and a program that draws
each direction run as an object of its own leaves "x = 8", "+" and "3" in three (``_typed``). Such a line is read as typed.

Numbers alone ("3 + 5 = 8", "5 - 7", dates, amounts) are never one.
"""

from __future__ import annotations

import unicodedata
from itertools import product

RELATIONS = frozenset("=≠≈≡≅≃<>≤≥⩽⩾≪≫∈∋∉⊂⊃⊆⊇≺≻∝")
OPERATORS = RELATIONS | frozenset("+−-±∓×·⋅∙∗*÷/∪∩∖∧∨⊕⊗∘∣")
SIGNS = frozenset("+−-±∓¬")  # these may also stand before a term
TERMS = frozenset("∆∇∂∞∅∑∏√′″!…")  # marks that are a term or part of one
BARS = frozenset("|‖")
PAIRS = {ch: pair for pair in ("()", "[]", "{}") for ch in pair}
FUNCTIONS = frozenset("sin cos tan cot sec csc arcsin arccos arctan sinh cosh tanh log ln lg exp max min sup inf lim mod det dim ker deg gcd lcm arg sgn tr Re Im Res Pr Var Cov".split())
UNITS = frozenset("kg gr mg cm mm km nm ml dl cl kw mw hz kb mb gb tb ms ha oz lb ft in mi pt px bp kj kv ah db gh mh kn".split())
MAX_BRACKETS = 10


def _kind(ch: str) -> str:
    if ch in PAIRS:
        return "B"
    if ch in OPERATORS:
        return "O"
    if ch in BARS:
        return "|"
    if ch in TERMS:
        return "T"
    if ch[0].isalpha() and unicodedata.bidirectional(ch[0]) == "L":
        return "V"
    if unicodedata.bidirectional(ch[0]) in ("EN", "AN"):
        return "D"
    return "X"


def resolve_formulas(texts: list[str], types: list[str], resolved: list[str], runs: list[tuple[int, int]]) -> None:
    """Settle the formulas of a right-to-left line: their units read left to right, their brackets as shown. ``runs`` gives each
    unit's text object and font (``Atom.run``)."""
    for a, b, marks, (left, right) in formula_spans(texts, types):
        if _typed(texts, runs, a, b):
            continue
        resolved[a:b] = ["L"] * (b - a)
        for k, mark in marks.items():
            texts[k] = mark
        if right:  # a remark in brackets before what stands on its right: both belong to the line
            resolved[left] = resolved[right] = resolved[right + 1] = "R"
            texts[left], texts[right] = PAIRS[texts[left]][1], PAIRS[texts[right]][0]
            while left > 0 and types[left - 1] == "N":  # "DNA — (p < 0.05) 15%": the dash comes after the remark
                left -= 1
                resolved[left] = "R"


def _typed(texts: list[str], runs: list[tuple[int, int]], a: int, b: int) -> bool:
    """Whether the PDF draws the formula in the direction runs of a right-to-left line: an operator between two numbers and the
    number after it are each an object of their own, in one font, while the number before it shares one with what precedes it.
    A formula drawn as one piece has no such seam, or has one at every sign or where the font changes."""
    for k in range(a + 2, b - 2):
        if texts[k] not in OPERATORS or texts[k] in RELATIONS or texts[k - 1] != " " or texts[k + 1] != " ":
            continue
        before, sign, after = runs[k - 2], runs[k], runs[k + 2]
        if _kind(texts[k - 2]) != "D" or _kind(texts[k + 2]) != "D" or not sign[0] or before[1:] != sign[1:] or sign[1:] != after[1:]:
            continue
        lead = k - 2
        while lead > a and (texts[lead] in " .,:" or _kind(texts[lead]) == "D"):
            lead -= 1
        if len({before[0], sign[0], after[0]}) == 3 and _kind(texts[lead]) != "D" and runs[lead] == before:
            return True
    return False


def formula_spans(texts: list[str], types: list[str]) -> list[tuple[int, int, dict[int, str], tuple[int, int]]]:
    """The formulas of a visual line (``texts`` left to right): first and one past the last unit, its brackets as shown, and
    the places of the brackets around it when it is a remark ("(p < 0.05) 44%" on the page: "44% (p < 0.05)")."""
    out, i, n = [], 0, len(texts)
    while i < n:
        if types[i] in ("R", "S"):
            i += 1
            continue
        j = i
        while j < n and types[j] not in ("R", "S"):
            j += 1
        if any(texts[k] in OPERATORS for k in range(i, j)) and any(types[k] == "L" for k in range(i, j)):
            for a, b in _segments(texts, i, j):
                out += _formulas(texts, a, b)
        i = j
    return out


def _segments(texts: list[str], start: int, end: int) -> list[tuple[int, int]]:
    """The stretch cut where a formula can't go on."""
    cuts, depth, ink = [start], 0, None
    total = sum(texts[k] in PAIRS for k in range(start, end))
    seen = 0
    for k in range(start, end):
        ch = texts[k]
        if ch == " ":
            continue
        kind = _kind(ch)
        seen += kind == "B"
        decimal = ch in ".,:" and 0 < k < end - 1 and _kind(texts[k - 1]) == _kind(texts[k + 1]) == "D"
        inner = ch in ",;:" and 0 < seen < total  # a comma between brackets: "I(m, n)", "{0, 1, 3}"
        if kind == "X" and not decimal and not inner:
            cuts += [k, k + 1]
        elif ink is not None and k - ink > 1 and kind == "D" and _kind(texts[ink]) == "D":
            cuts.append(k)  # two numbers side by side
        ink = k
    cuts.append(end)
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if b - a > 2]


def _formulas(texts: list[str], a: int, b: int) -> list[tuple[int, int, dict[int, str], tuple[int, int]]]:
    if b < len(texts) and texts[b] != " " and texts[b - 1] != " " and _hebrew(texts[b]) and texts[b - 1] not in OPERATORS:
        return []  # it touches a Hebrew word: "50=(ב)לכ" is "כל(ב)=50"
    whole = (a, b)
    tries = 0
    while tries < 8:
        tries += 1
        while a < b and (texts[a] == " " or (texts[a] in OPERATORS and not _before_term(texts, a, b))):
            a += 1
        while b > a and (texts[b - 1] == " " or texts[b - 1] in OPERATORS):
            if texts[b - 1] in SIGNS and b - 2 > a and _kind(texts[b - 2]) == "D" and (b == len(texts) or texts[b] in (" ", *PAIRS)):
                return []  # "t < 4 > 3−": typed into a right-to-left line as "−3 < t < 4", which laid it out so
            b -= 1
        if b - a < 3 or not _holds(texts, a, b):
            return []
        marks = _brackets(texts, a, b)
        if marks is not None:
            end = _partner(marks, a) if texts[a] in PAIRS else None
            if end == b - 1:
                a, b = a + 1, b - 1  # the sentence's brackets
                continue
            if end is not None and end + 2 < b and texts[end + 1] == " " and texts[end + 2] not in OPERATORS and any(t in RELATIONS for t in texts[a:end]):
                # A statement in brackets is no factor of what stands beside it, but a remark on it.
                inner, after = _formulas(texts, a + 1, end), _formulas(texts, end + 2, b)
                if len(inner) != 1 or inner[0][:2] != (a + 1, end) or (not after and any(_kind(t) == "V" for t in texts[end + 2 : _stretch_end(texts, b)])):
                    return []  # the latter: "(p < 0.05) 15% — DNA", whose order isn't sure
                return [(*inner[0][:3], (a, end)), *after]
            commas = _outer_commas(texts, a, b, marks)
            if commas:
                edges = [a - 1, *commas, b]
                return [f for i, j in zip(edges, edges[1:]) for f in _formulas(texts, i + 1, j)]
            if not _terms(texts, a, b, marks):
                return []
            return [(*_cut(texts, a, b, *whole), marks, (0, 0))]
        if texts[a] in PAIRS and _brackets(texts, a + 1, b) is not None:
            a += 1
        elif texts[b - 1] in PAIRS and _brackets(texts, a, b - 1) is not None:
            b -= 1
        else:
            return []
    return []


def _before_term(texts: list[str], a: int, b: int) -> bool:
    """A minus that touches the first term, and no word before it: "−3 < t"."""
    return (texts[a] in SIGNS and a + 1 < b and _kind(texts[a + 1]) in "VDTB|" and texts[a + 1] != " "
            and (a == 0 or texts[a - 1] in (" ", ",", ".", ";", ":", *PAIRS)))


def _holds(texts: list[str], a: int, b: int) -> bool:
    """Letters that are variables or functions, and a relation or an operator inside brackets."""
    words, word = [], ""
    for k in range(a, b + 1):
        if k < b and _kind(texts[k]) == "V":
            word += texts[k]
        elif word:
            words.append(word)
            word = ""
    if not words:
        return False
    for word in words:
        plain = unicodedata.normalize("NFKC", word)
        if len(plain) == 1 or plain in FUNCTIONS or (len(plain) == 2 and plain.lower() not in UNITS):
            continue
        return False
    if any(texts[k] in RELATIONS for k in range(a, b)):
        return True
    edges = [k for k in range(a, b) if texts[k] in PAIRS]
    return bool(edges) and any(texts[k] in OPERATORS and texts[k] not in "-/" for k in range(edges[0], edges[-1]))


def _brackets(texts: list[str], a: int, b: int) -> dict[int, str] | None:
    """Each bracket as the page shows it, so that all pair up; None when they can't.

    The characters aren't asked first: a PDF library turns some brackets of a right-to-left line round and not others. What
    stands beside a bracket tells most of them: one opens before a term and after an operator, and closes after a term and
    before an operator. Between two terms both can be ("f(K)", "(a + b)2"): the rest has to pair up, and where that leaves a
    choice, the characters decide."""
    places = [k for k in range(a, b) if texts[k] in PAIRS]
    if not places:
        return {}
    if len(places) % 2 or len(places) > MAX_BRACKETS:
        return None
    near = {}
    for k in places:
        left = next((texts[x] for x in range(k - 1, a - 1, -1) if texts[x] != " "), "")
        right = next((texts[x] for x in range(k + 1, b) if texts[x] != " "), "")
        near[k] = (left, right)
    choices = []
    for k in places:
        left, right = near[k]
        can = [0, 1]
        if not left or (left in OPERATORS) or left in ",;:":
            can = [0]
        elif not right or (right in OPERATORS and right not in SIGNS) or right in ",;:":
            can = [1]
        elif right in SIGNS and _kind(left) in "VDT|":
            # "(a) − b" and "f(−1)": a sign that touches what follows it, and not the bracket's other side, belongs inside.
            can = [1] if texts[k + 1] == " " else [0, 1]
        choices.append(can)
    best = None
    for guess in product(*choices):
        stack: list[int] = []
        ok = True
        for k, side in zip(places, guess):
            if side == 0:
                stack.append(k)
            elif stack and PAIRS[texts[stack[-1]]] == PAIRS[texts[k]] and any(t != " " for t in texts[stack[-1] + 1 : k]):
                stack.pop()
            else:
                ok = False
                break
        if not ok or stack:
            continue
        cost = sum(PAIRS[texts[k]][side] != texts[k] for k, side in zip(places, guess))
        # "c(x) − 1" is more often meant than "c(−1)".
        cost += 1.5 * sum(side == 0 and texts[k + 1] in SIGNS and _kind(near[k][0] or " ") in "VD" for k, side in zip(places, guess))
        if best is None or cost < best[0]:
            best = (cost, {k: PAIRS[texts[k]][side] for k, side in zip(places, guess)})
    return None if best is None else best[1]


def _cut(texts: list[str], a: int, b: int, start: int, end: int) -> tuple[int, int]:
    """A formula that a line break cuts after a relation ends its line with the sign, at its right; one cut before it starts with
    it, at its left. Only one that has a relation already: in "X = הגן" the sign is the sentence's, and so is any other
    operator ("גבוה + Z = 6")."""
    if not any(t in RELATIONS for t in texts[a:b]):
        return a, b
    after = next((k for k in range(b, end) if texts[k] != " "), None)
    if after is not None and texts[after] in RELATIONS and not any(t != " " for t in texts[:a]):
        return a, after + 1
    before = next((k for k in range(a - 1, start - 1, -1) if texts[k] != " "), None)
    if before is not None and texts[before] in RELATIONS and not any(t != " " for t in texts[b:]):
        return before, b
    return a, b


def _stretch_end(texts: list[str], k: int) -> int:
    while k < len(texts) and not _hebrew(texts[k]):
        k += 1
    return k


def _outer_commas(texts: list[str], a: int, b: int, marks: dict[int, str]) -> list[int]:
    depth, out = 0, []
    for k in range(a, b):
        if k in marks:
            depth += 1 if marks[k] in "([{" else -1
        elif not depth and texts[k] in ",;:" and not (a < k < b - 1 and _kind(texts[k - 1]) == _kind(texts[k + 1]) == "D"):
            out.append(k)
    return out


def _partner(marks: dict[int, str], first: int) -> int | None:
    depth = 0
    for k in sorted(marks):
        if k < first:
            continue
        depth += 1 if marks[k] in "([{" else -1
        if depth == 0:
            return k
    return None


def _hebrew(text: str) -> bool:
    return unicodedata.bidirectional(text[0]) in ("R", "AL")


def _terms(texts: list[str], a: int, b: int, marks: dict[int, str]) -> bool:
    """Operators stand between terms; a sign may also stand before one."""
    bars = [k for k in range(a, b) if texts[k] in BARS]
    if len(bars) % 2:
        return False
    for n, k in enumerate(bars):
        # Between bars: "|a| > |b|". Typed into a right-to-left line, the first bar goes to the far end: "a| > 5|".
        way = range(k + 1, b) if n % 2 == 0 else range(k - 1, a - 1, -1)
        beside = next((texts[x] for x in way if texts[x] != " "), "")
        if not beside or (beside in OPERATORS and (n % 2 or beside not in SIGNS)):
            return False
    term = False
    for k in range(a, b):
        ch = texts[k]
        if ch == " ":
            continue
        if ch in OPERATORS:
            if not term and ch not in SIGNS:
                return False
            term = False
        elif ch in ",;:" or marks.get(ch if isinstance(ch, int) else k, "") in ("(", "[", "{"):
            term = False
        else:
            term = True
    return term
