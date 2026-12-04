"""Small things in a line that a line model gets wrong and Tesseract's reading of the same line tells (``settle``).

A line model reads what it sees, sign by sign. It can take a round samekh for a zero, miss a space, a slash or the bar between
two fields, and it doesn't know which way a number and its unit stand in a Hebrew line. Tesseract has read the same line, its
words are known, and heocr has put them in order by their places. Each rule here takes one such thing over, and only where the
rest of the word or words is the same in both readings."""
from __future__ import annotations

import re
from difflib import SequenceMatcher

_HEBREW = re.compile("[א-ת]")
_LATIN = re.compile("[A-Za-z]")
_HEBREW_WORD = re.compile("[א-ת\"'-]+")
_SAME = str.maketrans({"״": '"', "׳": "'", "”": '"', "“": '"', "„": '"', "’": "'", "‘": "'", "־": "-", "–": "-", "—": "-",
                       "‎": None, "‏": None})
_EDGE = ".,;:!?"
_ROUND = re.compile(r"(?<![\w.,:/\-])[0oO](?=[א-ת\"'״׳]*[א-ת])|(?<=[א-ת])[0oO](?![\w.,:/\-]*[\w])|(?<=[א-ת][\"'״׳])[0oO](?![\w.,:/\-]*[\w])|(?<=[א-ת])[oO](?=[א-ת])")
_BARS = "ןו1lI|!"
_NOUGHT = re.compile(r"[^\w]*0(?:[.,]0+)?[^\w]*")
_TIME = re.compile(r"\d{1,2}:\d\d")
_SIGNS = "<>≤≥"
_SIGN = re.compile("[<>≤≥]")
_NUMBER = re.compile(r"[<>≤≥±+-]?\d[\d.,:/]*%?")
UNITS = frozenset("""bar mbar psi Pa hPa kPa MPa W kW MW Wh kWh MWh V kV mV A mA Ah mAh VA kVA Hz kHz MHz GHz rpm hp Nm N kN dB lux lm cd K °C C °F F
    mm cm m km ft in mi m2 m3 m²  m³ km2 km/h m/s m/h m3/h m³/h l L ml mL dl dL cl cL g mg µg ug mcg kg t lb oz g/L mg/L µg/L ug/L mg/dL g/dL mmol/L µmol/L
    umol/L nmol/L pmol/L mEq/L IU IU/L U/L mIU/L mIU/mL ng/mL pg/mL ng/dL fL pg ppm ppb pH uS/cm µS/cm mS/cm mmHg bpm kcal kJ cal s ms sec min h hr
    KB MB GB TB Mb Mbps Gbps kbps px dpi pt EUR USD GBP NIS ILS""".split())
_THOUSANDS = re.compile(r"\d{1,3}(?:,\d{3})*,")


def _plain(text: str) -> str:
    return text.translate(_SAME)


def _core(token: str) -> str:
    return _plain(token).strip(_EDGE)


def samekh(text: str, first: str) -> str:
    """A round letter read as "0" or "o" at the edge of a Hebrew word. Alone with one letter it can be a number ("ל0"): then Tesseract
    must have the word with a samekh. Where Tesseract has a nought of its own that the model's line has not, this may be it, and
    nothing is touched."""
    known = {_core(word) for word in first.split()}
    noughts = [sum(bool(_NOUGHT.fullmatch(word)) for word in line.split()) for line in (first, text)]
    if noughts[0] > noughts[1]:
        return text

    def word(token: str) -> str:
        if len(re.findall(r"\d", token)) > 1 or _LATIN.search(re.sub("[oO]", "", token)) or not _HEBREW.search(token):
            return token
        new = _ROUND.sub("ס", token)
        if _core(whole := re.sub("[0oO]", "", token)) in known:  # a speck at a whole word
            return whole
        return new if new != token and (_core(new) in known or len(_HEBREW.findall(token)) >= 2 or _ROUND.match(token)) else token

    return re.sub(r"\S+", lambda m: word(m.group()), text)


def _number_goes_on(left: str, right: str) -> bool:
    """Whether two pieces of Tesseract's may be one number: "12," and "345", or "3." and "5"."""
    if not (re.search(r"\d[.,:/]?$", left) and right[:1].isdigit()):
        return False
    return not left.endswith(",") or bool(_THOUSANDS.fullmatch(left) and re.fullmatch(r"\d{3}\W*", right)) or len(re.sub(r"\D", "", right)) <= 2 and not _LATIN.search(left)


def _parts(token: str, words: list[str]) -> str | None:
    """Tesseract's words for what the model wrote as one, if a space really belongs there."""
    if _plain(token) != "".join(words):
        return None
    out, at = [], 0
    for left, right in zip(words, words[1:] + [""]):
        out.append(token[at:at + len(left)])
        at += len(left)
        if not right:
            break
        kinds = [(_HEBREW.search(side), _LATIN.search(side), re.search(r"\d", side)) for side in (left[-1], right[0])]
        belongs = (left[-1] in ",.;:)|" or right[0] in "(|" or any(bool(a) != bool(b) for a, b in zip(*kinds)) and left[-1].isalnum() and right[0].isalnum()
                   or min(len(_HEBREW.findall(left)), len(_HEBREW.findall(right))) >= 4 and not {"/", "-"} & {left[-1], right[0]})
        if belongs and not _number_goes_on(left, right):
            out.append(" ")
    joined = "".join(out)
    return joined if " " in joined else None


def _digits_in_hebrew(core: str, known: str) -> bool:
    """Whether the model has digits where Tesseract has letters of a Hebrew word that is the same otherwise: "תש1ם", "מ7מין". Short ones
    are numbers with a letter: "ב7", and "4א" in the sections of a law. At the end of a word a digit can be a number of its own
    that lost its space: "חדר1"."""
    if len(core) != len(known) or not _HEBREW_WORD.fullmatch(known) or not _HEBREW.search(core):
        return False
    other = [i for i, (a, b) in enumerate(zip(core, known)) if a != b]
    return all(core[i] in "0123456789oO" for i in other) and other[-1] < len(core) - 1 and len(_HEBREW.findall(core)) >= 3 and len(other) <= len(core) / 3


def _word(token: str, other: str) -> str:
    """The model's word, with a sign of Tesseract's where the two are the same but for it."""
    a, b = _plain(token), _plain(other)
    if a == b:
        return token
    lead, tail = a[:len(a) - len(a.lstrip(_EDGE))], a[len(a.rstrip(_EDGE)):]
    core, known = a.strip(_EDGE), b.strip(_EDGE)
    if not core or core == known:
        return token
    if _digits_in_hebrew(core, known):
        return lead + known + tail
    if "/" in known and known.replace("/", "") == core and re.search(r"[^\W\d]/[^\W\d]", known):
        return lead + known + tail
    if _TIME.fullmatch(known) and known.replace(":", ".") == core:
        return lead + known + tail
    if known[:1] == "+" and core[:1] == "*" and known[1:] == core[1:]:
        return lead + known + tail
    if set(_SIGNS) & set(core) and set(_SIGNS) & set(known) and _SIGN.sub("", core) == _SIGN.sub("", known):  # heocr has set Tesseract's by its shape on the page
        return lead + known + tail
    return token


def _units_after_numbers(words: list[str], first: list[str]) -> list[str]:
    """"1.4 bar" and "bar 1.4" look the same in a Hebrew line: a number and its unit stand as in Tesseract's line. A name or a code with
    a number ("A3, 160", "iPhone 15") looks the same both ways too, and is left."""
    known = [(_core(a), _core(b)) for a, b in zip(first, first[1:])]
    i = 0
    while i + 1 < len(words):
        unit, number = _core(words[i]), _core(words[i + 1])
        if unit in UNITS and _NUMBER.fullmatch(number) and (number, unit) in known:
            end = _plain(words[i + 1])
            words[i:i + 2] = [number, unit + end[len(end.rstrip(_EDGE)):]]
            i += 1
        i += 1
    return words


def settle(text: str, first: str) -> str:
    """The model's line with the small things that Tesseract's line ``first`` settles."""
    if not text.strip() or not first.strip():
        return text
    words, known = text.split(), [word for word in _plain(first).split() if word]
    out = []
    for kind, a0, a1, b0, b1 in SequenceMatcher(None, [_core(word) for word in known], [_core(word) for word in words], autojunk=False).get_opcodes():
        theirs, ours = known[a0:a1], words[b0:b1]
        if kind == "delete" and theirs == ["|"] and out and b0 < len(words) and not out[-1].endswith(":"):  # after a label it is the field's frame
            out.append("|")
        elif kind == "replace":
            i = 0
            for token in ours:
                if theirs[i:i + 1] == ["|"] and token in _BARS:
                    out.append("|")
                    i += 1
                    continue
                if theirs[i:i + 1] == ["|"] and len(token) > 2 and token[0] in _BARS and _core(token[1:]) == _core(" ".join(theirs[i + 1:i + 2])):
                    out += ["|", token[1:]]  # the bar read as a letter of the next word
                    i += 2
                    continue
                for n in range(len(theirs) - i, 1, -1):
                    if (apart := _parts(token, theirs[i:i + n])) is not None:
                        out.extend(apart.split())
                        i += n
                        break
                else:
                    out.append(_word(token, theirs[i]) if i < len(theirs) and len(ours) == len(theirs) else token)
                    i += 1
        else:
            out.extend(ours)
    out = _units_after_numbers(out, known)
    return samekh(" ".join(out) if out != text.split() else text, first)
