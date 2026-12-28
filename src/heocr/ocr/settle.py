"""Small things in a line that a line model gets wrong and Tesseract's reading of the same line tells (``settle``).

A line model reads what it sees, sign by sign. It can take a round samekh for a zero, miss a space, a slash or the bar between
two fields, turn a plus into a minus, and it doesn't know which way a number and its unit stand in a Hebrew line. Tesseract has
read the same line, its words are known, and heocr has put them in order by their places. Near a figure the model gives the
digits and Tesseract what stands around them. Each rule works only where the rest of the word or words is the same in both."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher

from heocr.ocr.plusminus import checked_reading
from heocr.ocr.strokes import beside, opening_dash

_HEBREW = re.compile("[א-ת]")
_LATIN = re.compile("[A-Za-z]")
_HEBREW_WORD = re.compile("[א-ת\"'-]+")
_SAME = str.maketrans({"״": '"', "׳": "'", "”": '"', "“": '"', "„": '"', "’": "'", "‘": "'", "־": "-", "–": "-", "—": "-",
                       "‎": None, "‏": None})
_EDGE = ".,;:!?"
_MAQAF_PLACE = re.compile(r"[א-ת]-(?:[א-ת]{2}|\d)")
_AROUND = "()[]\"'-" + _EDGE
_ROUND = re.compile(r"(?<![\w.,:/\-])[0oO](?=[א-ת\"'״׳]*[א-ת])|(?<=[א-ת])[0oO](?![\w.,:/\-]*[\w%])|(?<=[א-ת][\"'״׳])[0oO](?![\w.,:/\-]*[\w])|(?<=[א-ת])[oO](?=[א-ת])")
_BARS = "ןו1lI|!"
_NOUGHT = re.compile(r"[^\w]*0(?:[.,]0+)?[^\w]*")
_SIGNS = "<>≤≥"
_SIGN = re.compile("[<>≤≥]")
SURE = 60.0  # Tesseract's confidence in a word whose signs are taken
_FIGURE = re.compile(r"(\D*)(\d(?:.*\d)?)(\D*)", re.S)
_LEAD = re.compile(r"(?:[א-ת]{1,4}-)?[+\-±]?[₪$€£]?")
_TAIL = re.compile(r"[%°]?[₪$€£]?[+-]?")
_NO_SIGNS = str.maketrans("", "", "*+-±%₪$€£")
_SIGN_MARKS = "*+-±"
_SIGNS_OFF = str.maketrans("", "", _SIGN_MARKS)
_PLUS = re.compile(r"\+[₪$€£]?[.,]?\d|\d[%°]?[₪$€£]?\+")
_GLUED = re.compile(r"(?<=[\w%°₪+*-]),(?=[*+±-]?[A-Za-zא-ת]|[*+±-]+\d)|(?<=[%°₪CF]),(?=\d)")  # "+4,-4"
_OTHER_SIGNS = frozenset("+±×÷=<>≤≥*#@&%°/\\|~^_§©™®€$£₪•")  # what the model saw too little of: letters, digits and plain punctuation are its part
_CODE = re.compile(r"(?=(?:.*\d){2})[A-Za-z0-9][A-Za-z0-9./:-]*")
_MAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_MEASURE = re.compile(r"\d[\d.,]*\s*[°\"'*9]*[A-Za-z]{1,3}(?![A-Za-z])")  # "24°C", "8 kg"
_GRADE = re.compile(r"[A-Za-z]{1,3}[+-]{1,2}|[+-]{1,2}[A-Za-z]{1,3}|[A-Za-z]#|#[A-Za-z]")
_SIGN_FIRST = re.compile(r"(?<![^\s(\"־-])(\+{1,2})([A-Za-z]{1,3})(?![\w+-])")  # a Hebrew line has "C++" as "++C"
_NUMBER_AFTER = re.compile(r"(?P<word>[A-Za-z][A-Za-z0-9&+.-]*),?\s,(?P<number>\d(?:[\d.,]*\d)?%?)(?P<end>[.,;:]?)(?=\s|$)")  # "R8D ,12.5%,"
_ONE_NUMBER = re.compile(r"[*+±(-]*(?:4[*+±-]+)?\d(?:[\d.,]*\d)?[%°]?[₪$€£]?[)*+±-]*4?")  # and not "+4,-4"
_PLUS_AS_LETTER = re.compile(r"(?<=[\d%-])ד$|^[Hידן](?=-?\d)|^[<>](?=\d)")
_AFTER = re.compile(r"(?<!\w)(?<!\d[.,])(?:(\d[\d.,]*\d|\d)(%?|°[CF])\+(?![\w+])|(\d[\d.,]*[.,]\d+(?=%?-)|\d[\d.,]*(?=°))(%?|°[CF])-(?![\w-]))")  # "58.40+" is how "+58.40" looks in a Hebrew line
_PLUS_SEEN = re.compile(r"(?<![\w.,*+-])(?:--|\+-|-\+)-?(?=\d)|(?:(?<=[.,]\d\d)|(?<=[.,]\d))(%?)(?:--|\+-|-\+)(?![\w+-])|(?<=\d[.,]\d)(\d*%?)ד(?![\w\"'׳״])")  # nobody prints these
_VALUE = re.compile(r"\d(?:[\d.,:/]*\d)?")
_YEAR = re.compile(r"-(?:1[89]|20)\d\d")  # the hyphen of "התשפ"ו-2026", where a reader has a space before it
_APART = re.compile(r"(?<!\w)(?<!\d\s)\+\s+(?=[.,]?\d)")  # "+ 58.40", and no sum
_ZONE = re.compile(r"(?<![A-Za-z])(UTC|GMT)\s?(H?[*+±\d:–-]*\d)")
_OFFSET = re.compile(r"[+-]\d{1,2}(?::\d\d)?")
_DEGREES = re.compile(r"(?<![\dA-Za-z*+±–-])(?<!\d[.,])([*+±–-]*)(\d+(?:\.\d+)?)°([CF])([*+±–-]*[4דH]?)(?![\w+-])")  # as the model writes a temperature
_SUM = re.compile(r"(?<![\w+-])(?<!\d[.,])(\d[\d.,]*)(?:\s*\+\s*(\d[\d.,]*)\s*=\s*(\d[\d.,]*)|(?:\+|\s+\+\s|\+\s)\s*(\d[\d.,]*))")  # and not "20 +38"
_FORMS = [re.compile(form) for form in (r"\d+", r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", r"\d+\.\d+", r"\d{1,2}([./-])\d{1,2}\1\d{2,4}", r"\d{1,2}:\d\d(?::\d\d)?", r"\d{1,2}(?:\.\d{1,2}){2,}",
                                        r"\d+(?:[/-]\d+)+", r"\d{1,2}[:.]\d\d-\d{1,2}[:.]\d\d")]
_TIME = re.compile(r"\d{1,2}:[0-5]\d(?::[0-5]\d)?")
_SIGNED = re.compile(r"(?<![\w)])(?<!\d[.,])[+-][.,]?(?:\d[\d.,]*\d|\d)")
_SEEN_ROUND = re.compile(r"(?:(?<=[א-ת])|(?<=[א-ת][\"'״׳]))[0oO](?=[\s,.;:)\]|!?]|$)|(?<!\w)[oO](?=[\"'״׳]?[א-ת])|(?<=[א-ת])[oO](?=[א-ת])")
_ZERO = re.compile(r"(?:[א-ת]{1,4}-)?[+-]?0(?:[.,]\d+)?\W{0,2}")
_PREFIX = re.compile(r"[א-ת]{1,4}-(?=[^א-ת]+$)")
_NUMBER = re.compile(r"[<>≤≥±+-]?\d[\d.,:/]*%?")
UNITS = frozenset("""bar mbar psi Pa hPa kPa MPa W kW MW Wh kWh MWh V kV mV A mA Ah mAh VA kVA Hz kHz MHz GHz rpm hp Nm N kN dB lux lm cd K °C C °F F
    mm cm m km ft in inch inches mi m2 m3 m²  m³ km2 km/h m/s m/h m3/h m³/h l L ml mL dl dL cl cL g mg µg ug mcg kg t lb oz g/L mg/L µg/L ug/L mg/dL g/dL mmol/L µmol/L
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
    figures = {re.sub(r"\d", "0", word) for word in known if re.search(r"\d", word)}
    noughts = [sum(bool(_NOUGHT.fullmatch(word)) for word in line.split()) for line in (first, text)]
    if noughts[0] > noughts[1]:
        return text

    def word(token: str) -> str:
        if len(re.findall(r"\d", token)) > 1 or _LATIN.search(re.sub("[oO]", "", token)) or not _HEBREW.search(token):
            return token
        new = _ROUND.sub("ס", token)
        if len(_HEBREW.findall(token)) == 1 and re.sub(r"\d", "0", _core(token)) in figures:  # "דירה 0א", and Tesseract has a digit there too
            return token
        if _core(whole := re.sub("[0oO]", "", token)) in known:  # a speck at a whole word
            return whole
        return new if new != token and (_core(new) in known or len(_HEBREW.findall(token)) >= 2 or _ROUND.match(token)) else token

    return re.sub(r"\S+", lambda m: word(m.group()), text)


def _number_goes_on(left: str, right: str) -> bool:
    """Whether two pieces of Tesseract's may be one number: "12," and "345", or "3." and "5"."""
    if not (re.search(r"\d[.,:/]?$", left) and right[:1].isdigit()):
        return False
    if left.endswith(",") and re.search(r"\d[/-]\d", left):  # "24-34, 4 x 6"
        return False
    return not left.endswith(",") or bool(_THOUSANDS.fullmatch(left) and re.fullmatch(r"\d{3}\W*", right)) or len(re.sub(r"\D", "", right)) <= 2 and not _LATIN.search(left)


def signed(text: str) -> list[str]:
    """The numbers of a line that have a plus or a minus before them."""
    found = _SIGNED.findall(_AFTER.sub(lambda m: f" +{m[1]}{m[2]}" if m[1] else f" -{m[3]}{m[4]}", _APART.sub("+", _plain(text).replace("−", "-"))))
    return [number for number in found if not _YEAR.fullmatch(number)]


def round_letters(seen: str) -> str:
    """The same print as the model sees it, from left to right: a round letter that a Hebrew word begins with is a samekh, and so is a
    Latin "o" beside Hebrew letters. Taken for a digit or a Latin letter, it also upsets the order of a number beside the word."""
    return _SEEN_ROUND.sub("ס", seen)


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


def _right_form(number: str) -> bool:
    return any(form.fullmatch(number) for form in _FORMS)


def _figure(core: str, known: str) -> str | None:
    """The model's digits with the signs of Tesseract's: what stands before and after, and between them where Tesseract's has the form
    of a number. None where the two are too different to be one figure."""
    ours, theirs = _FIGURE.match(core), _FIGURE.match(known)
    if not ours or not theirs:
        return None
    (before, digits, after), (lead, number, tail) = ours.groups(), theirs.groups()
    count = [len(re.sub(r"\D", "", part)) for part in (digits, number)]
    if abs(count[0] - count[1]) > 1 or _LATIN.search(core + known):
        return None
    lead, tail = lead if _LEAD.fullmatch(lead) else "", tail if count[0] == count[1] and _TAIL.fullmatch(tail) else ""  # brackets and quotes may be dirt
    if count[0] == count[1]:
        read = iter(re.sub(r"\D", "", digits))
        same = "".join(next(read) if c.isdigit() else c for c in number)
        if same != digits and _right_form(same) and (not _right_form(digits) or len(same) > len(digits) or _TIME.fullmatch(same) and "%" not in core + known and len(same) == len(digits)):
            digits = same
    own = set(before + after) & set("+-±")
    if set(lead + tail) & set("+-±"):  # a sign has one place, and the model may have seen a plus as a star or a minus
        before, after = before.translate(_NO_SIGNS), after.translate(_NO_SIGNS)
        if tail and own == set(tail) & set("+-±"):  # "17.05-" is how "-17.05" looks in a Hebrew line
            lead, tail = "".join(own) + lead, "".join(c for c in tail if c not in own)
    mine = set() if set(lead + tail) & set("+-±") else own  # Tesseract can miss a sign too
    if lead:
        after = after.translate(_NO_SIGNS) + "".join(c for c in after if c in mine)
        before = "".join(c for c in before if c in "(\"'" or c in mine) + lead
    if tail:
        after = tail + "".join(c for c in after if c in ")\"'" or c in mine)
    return before + digits + after


def _temperatures(text: str, first: str) -> str:
    """Each temperature with one sign, before it. The model reads the number and the degree sign well and the plus badly. Tesseract reads the
    sign well, and has a quote, a star or a 9 for the degree sign: '34"C+' or "349C+" is "+34°C". A plus that either has is one, and
    so is a star, or a 4, a ד or an H after the letter."""
    at = 0

    def temperature(match):
        nonlocal at
        lead, number, letter, tail = match.groups()
        prefix = "-" if lead.startswith("-") and _HEBREW.search(match.string[:match.start()][-1:]) else ""  # "ב-5°C"
        signs = lead[len(prefix):] + tail
        for digits in (number, number[1:] if number.startswith("4") else ""):  # "434°C" for "+34°C"
            there = digits and re.compile(r"(?<!\d)(?<!\d[.,])([+±-]?)\s?" + r"\s?[.,:]?\s?".join(digits.replace(".", "")) + r"""(?:["'*°07-9]{0,2}[CFGc08]?|\s[0C])([+±-]?)(?!\d)""").search(first, at)
            if there and (digits == number or "+" in there[1] + there[2]):
                at, number = there.end(), digits
                before = there[1] if not re.search(r"[\dא-ת]$", first[:there.start(1)]) else ""  # a hyphen after a prefix
                theirs = before + there[2]
                if "+" not in theirs:
                    signs = signs.rstrip("4")  # a speck
                if "-" in theirs and "+" not in signs:  # and the model has a star
                    signs = ""
                signs += theirs
                break
        sign = "±" if "±" in signs else "+" if set("+*4דH") & set(signs) else "-" if signs else ""
        return f"{prefix}{sign}{number}°{letter}"

    return _DEGREES.sub(temperature, text)


def _zones(text: str, first: str) -> str:
    """"UTC43" or "UTC--3" as Tesseract has it: "UTC+3"."""
    theirs = [(name, offset) for name, offset in _ZONE.findall(first) if _OFFSET.fullmatch(offset)]

    def zone(match):
        for i, (name, offset) in enumerate(theirs):
            if name == match[1] and re.sub(r"\D", "", match[2]) in (digits := re.sub(r"\D", "", offset), "4" + digits):
                del theirs[:i + 1]
                return name + offset
        return match[0]

    return _ZONE.sub(zone, text)


def _sums(text: str, first: str) -> str:
    """The plus and the equals sign between numbers that Tesseract has as a sum: "5 - 4 — 9" is "5 + 4 = 9"."""
    for match in _SUM.finditer(first):
        one, two, three = (number and re.escape(number.rstrip(".,")) for number in (match[1], match[2] or match[4], match[3]))
        text = re.sub(rf"(?<!\d)(?<!\d[.,])({one}\s*)(?:[*–—-]|(?<=\s)4(?=\s))(\s*{two})(?![\d.,]*\d)", r"\1+\2", text)
        if three:
            text = re.sub(rf"(?<!\d)(?<!\d[.,])({one}\s*\+\s*{two}\s*)[–—-](\s*{three})(?![\d.,]*\d)", r"\1=\2", text)
    return text


def mostly_latin(first: str, second: str) -> bool:
    """Whether a line is one for Tesseract: by both readings under a fifth of its letters are Hebrew. The model learned from Hebrew documents.
    In English lines it earns nothing and loses signs. A code alone in its line ("K7-0045") isn't one, and "24°C", "2.3 bar" or "x + 7 = 15" holds
    no Latin words."""
    hebrew = len(_HEBREW.findall(first + second))
    words = " ".join(word for word in _MEASURE.sub(" ", first).split() if not _unit(_core(word).strip("()")))  # "2.3 L/min", "760 mmHg"
    if not _LATIN.search(second) or not re.search("[A-Za-z]{2}", words) and not any(_GRADE.fullmatch(_core(word)) for word in words.split()) or hebrew >= 0.2 * (hebrew + len(_LATIN.findall(first + second))):
        return False
    return not (_CODE.fullmatch(_core(first.strip())) and _CODE.fullmatch(_core(second.strip())))


def latin_line(first: str, second: str) -> str:
    """Tesseract's text of a mostly Latin line, with three kinds of words from the model's, which reads them better: codes of letters and
    digits, mail addresses and temperatures ("98.6*F")."""
    theirs, ours = first.split(), second.split()
    for kind, a0, a1, b0, b1 in SequenceMatcher(None, theirs, ours, autojunk=False).get_opcodes():
        if kind != "replace" or a1 - a0 != b1 - b0:
            continue
        for i, word in zip(range(a0, a1), ours[b0:b1]):
            known, core = theirs[i].strip(_EDGE + "()"), word.strip(_EDGE + "()")
            code = _CODE.fullmatch(core) and _LATIN.search(core) and len(core) == len(known) and _CODE.fullmatch(known)
            degrees = _DEGREES.fullmatch(core) and re.sub(r"[\D]", "", known).startswith(re.sub(r"\D", "", core))
            mail = _MAIL.fullmatch(core) and "@" in known and _near(core, known)
            if known and known != core and (code or degrees or mail):
                theirs[i] = theirs[i].replace(known, core, 1)
    return " ".join(theirs) if theirs != first.split() else first


def _latin(core: str, known: str, sure: float) -> str | None:
    """A word with Latin letters in a Hebrew line. A grade or a blood group with its sign ("A+", "C++") is Tesseract's. In a
    code, an address or a path the letters and digits are the model's and every other sign is Tesseract's, at its place."""
    if _GRADE.fullmatch(known):
        letters = known.strip("+-#")
        if "#" in known:  # the model sees "C", "C4", "CH" or "Cf"
            return letters + "#" if sure >= SURE and re.fullmatch(rf"{letters}[4fFHEt#]?|#{letters}", core) else None
        same = core.strip("+-*") == letters or letters == "O" and core.strip("+-*") in ("0", "4O", "O4")
        four = "+" in known and sure >= SURE and re.fullmatch(rf"4{{0,2}}{letters}[+*-]?4{{0,2}}[+*-]?|[+*-]{{1,2}}{letters}4?", core)  # "B4", "C44"
        if not same and not four or core == letters and "+" not in known and sure < SURE:  # "B12" is no grade, and a speck makes no "D-"
            return None
        return known if known[0] not in "+-" else known.lstrip("+-") + known[:len(known) - len(known.lstrip("+-"))]  # a Hebrew line has it as "+A"
    if not _LATIN.search(core):
        return None
    if known.isalpha():  # "NaCI" is "NaCl", but "qroup" is no better than "group"
        alike = len(core) == len(known) and all(a == b or {a, b} <= set("Il1|") or {a, b} <= set("O0") for a, b in zip(core, known))
        return known if alike or sure >= SURE and not core.isalnum() and not re.search(r"\d", core) and _near(core, known) else None  # "MP3" keeps its digit
    if not _near(core, known):
        return None
    known = known.rstrip("_|~^")  # dirt after the word
    if not re.search(r"\d", known) and re.sub("[^A-Za-z]", "", core) == re.sub("[^A-Za-z]", "", known) and not re.search("[^48]", re.sub(r"\D", "", core)):
        return known  # "R8D" is "R&D", and "B-+E" is "B+E"
    out = []
    for kind, a0, a1, b0, b1 in SequenceMatcher(None, known, core, autojunk=False).get_opcodes():
        theirs, ours = known[a0:a1], core[b0:b1]
        if kind == "equal":
            out.append(ours)
        elif not set(theirs) & _OTHER_SIGNS:
            out.append("".join(c for c in ours if c not in _OTHER_SIGNS) if sure >= SURE else ours)
        elif len(theirs) == len(ours):
            out.append("".join(t if t in _OTHER_SIGNS else o for t, o in zip(theirs, ours)))
        else:  # the signs, and of Tesseract's letters those that the model has nothing for; never a digit of its own
            out.append("".join(c for c in theirs if c in _OTHER_SIGNS or not (ours or c.isdigit())) + "".join(c for c in ours if c.isdigit()) if re.search(r"\d", theirs + ours) else theirs)
    return "".join(out)


def _address(ours: list[str], theirs: list[str]) -> list[str] | None:
    """Words that are one address, path or file name: the model has spaces where a sign stands ("backup 07.zip"), Tesseract has the signs."""
    one, two = "".join(map(_plain, ours)), "".join(theirs)
    if len(ours) <= len(theirs) or not _LATIN.search(two) or _HEBREW.search(one + two) or not re.search(r"[_@\\]|\.[a-z]{2}", two) or _alnum(one) != _alnum(two):
        return None
    words = " ".join(theirs).strip(_EDGE).split()
    words[-1] += ours[-1][len(ours[-1].rstrip(_EDGE)):]
    return words


def _near(one: str, two: str) -> bool:
    return SequenceMatcher(None, one.lower(), two.lower(), autojunk=False).ratio() >= 0.6


def _number_first(text: str, first: str) -> str:
    """"12.5%, R&D" in its order. An "8" for the "&" makes one run of the number and the word, and they change places: "R8D ,12.5%"."""
    if not _HEBREW.search(text):
        return text

    def swap(match):
        digits = re.sub(r"\D", "", match["number"])
        there = re.search(r"(\d[\d.,:]*)%?[\s,]+(" + re.escape(match["word"][0]) + r"\S*)", first)
        if not there or not re.sub(r"\D", "", there[1]).endswith(digits) or not _near(match["word"], there[2]):
            return match[0]
        return f"{match['number']}, {match['word']}{match['end']}"

    return _NUMBER_AFTER.sub(swap, text)


_HEBREW_MARKS = {ord("״"): '"', ord("׳"): "'"}
_IN_WORD_QUOTE = re.compile(r"(?<=[א-ת])[\"'](?=[א-ת])")


def quotes_as_seen(text: str, words) -> str:
    """The line with the form of geresh and gershayim that Tesseract's reading of it uses, where that reading uses one
    form only: the typed ``'`` and ``"`` or the Hebrew ``׳`` and ``״``. The reader of older print learnt the Hebrew marks
    from its training texts and writes them where a modern font prints a typed quote, which Tesseract reads as it is."""
    seen = "".join(word for word, _ in words)
    typed, hebrew = any(c in seen for c in "\"'"), any(c in seen for c in "״׳")
    if typed and not hebrew:
        return text.translate(_HEBREW_MARKS)
    if hebrew and not typed:  # only inside a word: a typed quote at a word's edge is a quotation mark
        return _IN_WORD_QUOTE.sub(lambda m: "״" if m[0] == '"' else "׳", text)
    return text


def maqaf_as_seen(text: str, words, high) -> str:
    """The line with a maqaf where Tesseract saw one, the model a hyphen, and the picture a stroke at the top of the letters
    (``high``, see ``strokes.high_hyphens``). In many typefaces the model takes a maqaf for a hyphen, and on pointed print
    Tesseract takes hyphens for maqafs. Not before a word's last letter, where gershayim stand and a maqaf hardly
    ever does, and only where a sign beside it is the same in both readings."""
    if not high or "-" not in text or not any("־" in word for word, _ in words):
        return text
    theirs = "".join(c for c in " ".join(word for word, _ in words) if unicodedata.category(c) != "Mn")
    places = [k for k, c in enumerate(text) if unicodedata.category(c) != "Mn"]
    ours, out = "".join(text[k] for k in places), list(text)
    for a, b, size in SequenceMatcher(None, theirs.replace("־", "-"), ours, autojunk=False).get_matching_blocks():
        for k in range(b, b + size if size > 1 else b):
            if theirs[a + k - b] == "־" and k and _MAQAF_PLACE.match(ours, k - 1) and beside(ours, k) in high:
                out[places[k]] = "־"
    return "".join(out)


_PRINT_WORD = r"""[א-ת](?:[א-ת\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7]|["'״׳](?=[א-ת]))*+(?!\w)"""
_DIALOGUE = re.compile(rf"^([-–—]\s*)({_PRINT_WORD})")
_OPENING = re.compile(rf'^\s*(?:["״“”„]\s*)?({_PRINT_WORD})')
_PAUSE = re.compile(rf"(?<!\S)({_PRINT_WORD})(?:\s*([!?]))?(…|\.{{0,3}})(?=\s+({_PRINT_WORD})|\s*$)")


def _bare(word: str) -> str:
    return "".join(c for c in word if unicodedata.category(c) != "Mn")


def _pauses(text: str):
    """Index the gaps by the words on either side, keeping only unambiguous places."""
    found = {}
    for match in _PAUSE.finditer(text):
        word, sign, dots, after = match.groups()
        key = _bare(word), sign, _bare(after or "")
        if len(key[0]) >= 2 and (after or dots):  # at line end the reader must still see a stop
            found[key] = match if key not in found else None
    return found


def scan_punctuation(text: str, first: str, image, box) -> str:
    """Keep the first reading's dialogue dash and ellipses where the line reader lost them."""
    if (dash := _DIALOGUE.match(first)) and (start := _OPENING.match(text)):
        if _bare(dash[2]) == _bare(start[1]) and opening_dash(image, box):
            text = dash[1] + text[start.start(1):]
    if "…" in first or "..." in first:
        seen = _pauses(first)
        changes = []
        for key, here in _pauses(text).items():
            there = seen.get(key)
            if here and there and there[3] in ("…", "...") and here[3] in ("", ".", ".."):
                changes.append((*here.span(3), there[3]))
        for start, end, dots in reversed(changes):
            text = text[:start] + dots + text[end:]
    return text


def pointed_words(text: str, words) -> str:
    """The model's line with Tesseract's niqqud on single words that it has none for, as old books point names and rare words. Only where the
    letters are the same and Tesseract has two marks or more: in unpointed old print a single mark is mostly a speck."""
    def marks(word: str) -> int:
        return sum(unicodedata.category(c) == "Mn" for c in word)

    def letters(word: str) -> str:
        return "".join(c for c in word if unicodedata.category(c) != "Mn")

    theirs = [_core(word).strip(_AROUND) for word, _ in words]
    if max(map(marks, theirs), default=0) < 2:
        return text
    tokens = text.split()
    ours = [_core(token).strip(_AROUND) for token in tokens]
    for kind, a0, a1, b0, _ in SequenceMatcher(None, list(map(letters, theirs)), list(map(letters, ours)), autojunk=False).get_opcodes():
        for i in range(a1 - a0 if kind == "equal" else 0):
            word, other = ours[b0 + i], theirs[a0 + i]
            if marks(other) > 1 and word and not marks(word) and len(_plain(tokens[b0 + i])) == len(tokens[b0 + i]):
                token, at = tokens[b0 + i], _plain(tokens[b0 + i]).index(word)  # the points go behind the model's own letters: its maqaf stays
                points = iter(re.split(r"(?<=.)(?=[^\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7])", other))
                tokens[b0 + i] = token[:at] + "".join(c + next(points)[1:] for c in token[at:at + len(word)]) + token[at + len(word):]
    return " ".join(tokens) if tokens != text.split() else text


def _as_written(new: str, token: str) -> str:
    """``new`` with the model's own quotes and hyphens at both ends, as far as it is the same word."""
    if len(_plain(token)) != len(token):
        return new
    old, start, end = _plain(token), 0, 0
    while start < min(len(new), len(old)) and new[start] == old[start]:
        start += 1
    while end < min(len(new), len(old)) - start and new[-1 - end] == old[-1 - end]:
        end += 1
    return token[:start] + new[start:len(new) - end] + token[len(token) - end:]


def _word(token: str, other: str, sure: float) -> str:
    """The model's word, with what Tesseract's word tells where the two are nearly the same."""
    a, b = _plain(token), _plain(other)
    if a == b:
        return token
    before, after = a[:len(a) - len(a.lstrip(_EDGE))], a[len(a.rstrip(_EDGE)):]
    core, known = a.strip(_EDGE), b.strip(_EDGE)
    new = None
    if not core or core == known:
        return token
    # A second reader can miss a minus on exactly the same number.
    if (retained := checked_reading(known, core)) != core and sure >= SURE and retained.lstrip("+−-") == core:
        return _as_written(before + retained + after, token)
    if _DEGREES.search(core) or "°" in core and "°" not in known and _LATIN.search(core):  # settled already
        return token
    if (prefix := _PREFIX.match(core)) and known.startswith(prefix[0]) and _LATIN.search(known):  # "ב-C#"
        rest = _word(core[prefix.end():], known[prefix.end():], sure)
        return token if rest == core[prefix.end():] else _as_written(before + prefix[0] + rest + after, token)
    if _LATIN.search(known) and not _HEBREW.search(core + known) and not _ZONE.search(core):
        new = _latin(core, known, sure)
        if new is not None:
            return token if new == core else _as_written(before + new + after, token)
    if known.startswith("#") and known[1:].isdigit() and core[1:] == known[1:]:  # "H42", "442"
        return _as_written(before + known + after, token)
    if known.startswith(("+", "-")) and core == known[1:] + known[0] and known[1:2].isdigit():  # the same sign, and Tesseract has it before the number
        return _as_written(before + known + after, token)
    if _PLUS.search(known) and (bare := core if set(_SIGNS) & set(known) or core[0] == known[0] else _PLUS_AS_LETTER.sub("", core)) and not _LATIN.search(bare + known) and not _HEBREW.search(bare):
        # The model saw few plus signs in training: for one it writes a star, a minus, a 4, a ד, an H or nothing. So the sign is Tesseract's, however
        # sure it is, and the digits are the model's. Where it has one more and that is a 4 at either end, this is the plus. Where
        # the two have another number of digits, Tesseract's stay if it is sure of them.
        core = bare
        if core[0] == known[0] == "(":
            before, core, known = before + "(", core[1:], known[1:]
        if core[-1:] == known[-1:] == ")":
            core, known, after = core[:-1], known[:-1], ")" + after
        ours, theirs = (re.sub(r"\D", "", word) for word in (core, known))
        if (less := _without_four(core, theirs)) is not None:
            core = less
            new = _figure(core, known) or known
        elif ours and len(ours) != len(theirs) and not _ONE_NUMBER.fullmatch(core):
            return token
        elif len(ours) == len(theirs):
            new = _figure(core, known)
        elif not ours or sure >= SURE and _right_form(known.strip(_SIGN_MARKS + "%₪$€£()")):
            new = known
        elif len(set(ours) & set(theirs)) and abs(len(ours) - len(theirs)) < 3:
            new = "+" + core.translate(_SIGNS_OFF)
        return token if new is None or new == a.strip(_EDGE) else _as_written(before + new + after, token)
    if sure < SURE:
        return token
    if _digits_in_hebrew(core, known):
        new = known
    elif "ס" in core and "0" in known and core.replace("ס", "0") == known.replace("ס", "0") and _ZERO.fullmatch(known):  # "ב-0", "0%"
        new = known
    elif "/" in known and known.replace("/", "") == core and re.search(r"[^\W\d]/[^\W\d]", known):
        new = known
    elif set(_SIGNS) & set(core) and set(_SIGNS) & set(known) and _SIGN.sub("", core) == _SIGN.sub("", known):  # heocr has set Tesseract's by its shape on the page
        new = known
    elif set(known) & set("+±-") and known.strip(_SIGN_MARKS) == core.strip(_SIGN_MARKS) and re.search(r"\d", core) and _LATIN.search(core):  # "+7°C"
        new = known
    elif _LATIN.search(core) and re.search(r"\d", core) and _alnum(core) == _alnum(known) and len(known) >= len(core) and not _HEBREW.search(core + known):  # "UTC+3"
        new = known
    elif re.search(r"\d", core) and re.search(r"\d", known):
        new = _figure(core, known)
    return token if new is None or new == core else _as_written(before + new + after, token)


def _without_four(core: str, digits: str) -> str | None:
    """The word without the 4 at one end that its number has more than ``digits``. A 4 before a comma, or after a sign, is a number of its own."""
    ours = re.sub(r"\D", "", core)
    if ours == "4" + digits and core[(at := core.index("4")) + 1:][:1] not in (",", "."):
        return core[:at] + core[at + 1:]
    if ours == digits + "4" and re.search(r"[\d%]$", core[:(at := core.rindex("4"))]):
        return core[:at] + core[at + 1:]
    return None


def _same_plus(token: str, other: str) -> bool:
    """Whether Tesseract has the number of ``token`` with a plus."""
    ours, theirs = (re.sub(r"\D", "", word) for word in (token, other))
    return bool(theirs and _PLUS.search(other)) and (ours == theirs or _without_four(_core(token), theirs) is not None)


def _alnum(text: str) -> str:
    return "".join(c for c in text if c.isalnum())


def _unit(token: str) -> bool:
    parts = [part for part in re.split("[/*·]", token) if part]
    return token in UNITS or bool(parts) and all(part in UNITS for part in parts)


def _runs(tokens: list[str]) -> list[tuple[int, int]]:
    """Where words without Hebrew letters stand side by side; the first may have a Hebrew prefix and a hyphen."""
    out, start = [], None
    for i, token in enumerate([*tokens, "א"]):
        prefixed = _PREFIX.match(_plain(token))
        if _HEBREW.search(token):
            if start is not None and i - start > 1:
                out.append((start, i))
            start = i if prefixed else None
        elif start is None:
            start = i
    return out


def _measures(words: list[str], first: list[str]) -> list[str]:
    """"32 GB RAM" and "GB RAM 32" look the same in a Hebrew line. Where Tesseract has a number and then its unit, the words stand as in
    Tesseract's line. A name or a code beside a number ("A3, 160", "iPhone 15") is left."""
    theirs = [first[a:b] for a, b in _runs(first)]
    for a, b in reversed(_runs(words)):
        ours = [_plain(word) for word in words[a:b]]
        prefix = _PREFIX.match(ours[0])
        own = words[a][:prefix.end()] if prefix else ""
        ours[0] = ours[0][prefix.end():] if prefix else ours[0]
        if ours[0][:1].isdigit() or not _LATIN.search(" ".join(ours)):
            continue
        for run in theirs:
            run = [word.strip(_EDGE) for word in run]
            run[0] = _PREFIX.sub("", run[0])
            run = [word for word in run if word]
            if len(run) < 2 or not _NUMBER.fullmatch(run[0]) or not _unit(run[1].strip("/")):
                continue
            core = ours[-1].rstrip(_EDGE)
            if core == run[0] and _alnum(ours[0]) == _alnum(run[1]):  # the same words, the number at the other end
                rest = [run[1] if "/" in run[1].strip("/") else ours[0], *ours[1:-1]]
                rest[-1] += ours[-1][len(core):]
                words[a:b] = [own + core, *rest]
                break
    return words


def settle(text: str, first: str, words=()) -> str:
    """The model's line with the small things that Tesseract's line ``first`` settles. ``words`` are Tesseract's, with confidences: one
    it was unsure of settles nothing."""
    if not text.strip() or not first.strip():
        return text
    sure = {_plain(word): confidence for word, confidence in words}
    plain = _plain(first)
    apart = _GLUED.sub(", ", text) if ", " in plain and not _GLUED.search(plain) and plain.count(",") >= text.count(",") else text
    settled = _sums(_zones(_temperatures(_number_first(apart, plain), plain), plain), plain)
    known = [word for word in _SUM.sub(lambda m: f"{m[1]} + {m[2] or m[4]}" + (f" = {m[3]}" if m[3] else ""), plain).split() if word]
    ours = settled.split()
    apart = {_core(number) for sign, number in zip(ours, ours[1:]) if not sign.strip(_SIGN_MARKS + "–—")}  # "שוטף + 30"
    for i in range(len(known) - 2, -1, -1):  # "+ 58.40", and no sum
        if known[i] == "+" and re.match(r"[.,]?\d", known[i + 1]) and not (i and known[i - 1][-1:].isdigit()) and _core(known[i + 1]) not in apart:
            known[i:i + 2] = ["+" + known[i + 1]]
    words = _measures(ours, known)
    plus = {re.sub(r"\D", "", word) for word in known if _PLUS.search(word)}
    for i in range(len(words) - 2, -1, -1):  # "* 54" for "+54"
        if plus and not words[i].strip(_SIGN_MARKS) and re.sub(r"\D", "", words[i + 1]) in plus:
            words[i:i + 2] = [words[i] + words[i + 1]]
    out = []

    def key(word: str) -> str:  # a word is the same whatever sign was seen on it
        return _core(word).strip(_SIGN_MARKS) or _core(word)

    def alike(one: str, two: str) -> bool:
        return one == two or SequenceMatcher(None, one, two, autojunk=False).ratio() >= 0.5

    keys = list(map(key, known)), list(map(key, words))
    if len(known) == len(words) and sum(map(alike, *keys)) >= 0.8 * len(words):  # word for word: "+34, -34" and "344, -34"
        pairs = [("replace", i, i + 1, i, i + 1) for i in range(len(words))]
    else:
        pairs = SequenceMatcher(None, *keys, autojunk=False).get_opcodes()
    for kind, a0, a1, b0, b1 in pairs:
        theirs, ours = known[a0:a1], words[b0:b1]
        if kind == "delete" and theirs == ["|"] and out and b0 < len(words) and not out[-1].endswith(":"):  # after a label it is the field's frame
            out.append("|")
        elif kind == "delete" and theirs == ["+"] and sure.get("+", 100.0) >= SURE and out and out[-1][-1:].isdigit() and words[b0:] and words[b0][:1].isdigit():  # "3 + 5"
            out.append("+")
        elif kind == "replace" and (address := _address(ours, theirs)):
            out.extend(address)
        elif kind == "replace":
            i = 0
            for at, token in enumerate(ours):
                beside = [bool(re.match(r"[₪$€£]?\d", word)) for word in (words[b0 + at - 1] if b0 + at else "", words[b0 + at + 1] if b0 + at + 1 < len(words) else "")]
                if theirs[i:i + 1] == ["+"] and len(ours) == len(theirs) and (
                        all(beside) if token == "4" else not token.strip(_SIGN_MARKS + "–—") and (any(beside) or sure.get("+", 100.0) >= SURE)):  # "5 4 9", and not "דירה 4"
                    out.append("+")
                    i += 1
                    continue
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
                    other = theirs[i] if i < len(theirs) and len(ours) == len(theirs) else next((word for word in theirs if _same_plus(token, word)), None)
                    out.append(token if other is None else _word(token, other, sure.get(other, 100.0)))
                    i += 1
        else:
            out.extend(_word(token, other, sure.get(other, 100.0)) for token, other in zip(ours, theirs)) if kind == "equal" else out.extend(ours)
    if any(map(_PLUS_SEEN.search, out)):  # a minus of Tesseract's that no other word of the line has is this one's
        others = {_core(word) for word in out if not _PLUS_SEEN.search(word)}
        minus = [word for word in map(_core, known) if "-" in word and not _HEBREW.match(word) and word not in others]
        out = [_PLUS_SEEN.sub(lambda m: (m[1] or m[2] or "") + ("-" if minus else "+"), word) for word in out]
    if _HEBREW.search(first):
        out = [_SIGN_FIRST.sub(r"\2\1", word) for word in out]
    return samekh(" ".join(out) if out != text.split() else text, first)


def digits_gone(before: str, after: str) -> tuple[list[str], list[str]]:
    """The words with a digit that the model has and the settled line hasn't, and the words that stand there instead, where a digit is gone
    with them. Hebrew words aren't counted: a nought in them is a samekh."""
    if not Counter(re.findall(r"\d", before)) - Counter(re.findall(r"\d", after)):
        return [], []
    old, new = (Counter(_PREFIX.sub("", _core(word)) for word in text.split()) for text in (before, after))
    if new["|"] > old["|"]:  # a bar between fields, seen as a 1
        old["1"] = 0
    gone = [word for word in (old - new).elements() if re.search(r"\d", word) and not _HEBREW.search(word)]
    return gone, [word for word in (new - old).elements() if word and not _HEBREW.search(word)] if gone else []


def values(text: str) -> list[str]:
    """The plain numbers of a line by what they say: "1500" and "15.00" are two, "1500" and "1,500" are one. Dates, times and numbers of no
    proper form aren't in it."""
    found = (number.replace(",", "") if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", number) else number for number in _VALUE.findall(_plain(text)))
    return [number for number in found if re.fullmatch(r"\d+(?:[./]\d+)?", number)]
