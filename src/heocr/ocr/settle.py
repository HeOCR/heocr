"""Small things in a line that a line model gets wrong and Tesseract's reading of the same line tells (``settle``).

A line model reads what it sees, sign by sign. It can take a round samekh for a zero, miss a space, a slash or the bar between
two fields, turn a plus into a minus, and it doesn't know which way a number and its unit stand in a Hebrew line. Tesseract has
read the same line, its words are known, and heocr has put them in order by their places. Near a figure the model gives the
digits and Tesseract what stands around them. Each rule works only where the rest of the word or words is the same in both."""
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
_SIGNS = "<>≤≥"
_SIGN = re.compile("[<>≤≥]")
SURE = 60.0  # Tesseract's confidence in a word whose signs are taken
_FIGURE = re.compile(r"(\D*)(\d(?:.*\d)?)(\D*)", re.S)
_LEAD = re.compile(r"(?:[א-ת]{1,4}-)?[+\-±]?[₪$€£]?")
_TAIL = re.compile(r"[%°]?[₪$€£]?[+-]?")
_NO_SIGNS = str.maketrans("", "", "*+-±%₪$€£")
_SIGN_MARKS = "*+-±"
_PLUS = re.compile(r"\+\d|\d\+")
_AFTER = re.compile(r"(?<![\w.,])(\d[\d.,]*\d|\d)\+(?![\w+])")  # "58.40+" is how "+58.40" looks in a Hebrew line
_ZONE = re.compile(r"([A-Za-z]+)[+-](\d[\d:]*)")  # "UTC+3"
_DEGREES = re.compile(r"""([*+±-]*)(\d+(?:\.\d+)?)([°"'*]+)([CF])([+±-]*)""")  # "7°C", and Tesseract's '7"C+' of "+7°C"
_FORMS = [re.compile(form) for form in (r"\d+", r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", r"\d+\.\d+", r"\d{1,2}([./-])\d{1,2}\1\d{2,4}", r"\d{1,2}:\d\d(?::\d\d)?", r"\d{1,2}(?:\.\d{1,2}){2,}",
                                        r"\d+(?:[/-]\d+)+", r"\d{1,2}[:.]\d\d-\d{1,2}[:.]\d\d")]
_SIGNED = re.compile(r"(?<![\w.,)])[+-]\d[\d.,]*\d|(?<![\w.,)])[+-]\d")
_SEEN_ROUND = re.compile(r"(?:(?<=[א-ת])|(?<=[א-ת][\"'״׳]))[0oO](?=[\s,.;:)\]|!?]|$)|(?<!\w)[oO](?=[\"'״׳]?[א-ת])|(?<=[א-ת])[oO](?=[א-ת])")
_ZERO = re.compile(r"(?:[א-ת]{1,4}-)?[+-]?0(?:[.,]\d+)?\W{0,2}")
_PREFIX = re.compile(r"[א-ת]{1,4}-(?=[^א-ת]+$)")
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


def signed(text: str) -> list[str]:
    """The numbers of a line that have a plus or a minus before them."""
    return _SIGNED.findall(_AFTER.sub(r"+\1", _plain(text).replace("−", "-")))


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
        if same != digits and _right_form(same) and (not _right_form(digits) or len(same) > len(digits) or ":" in same and len(same) == len(digits)):
            digits = same
    own = set(before + after) & set("+-±")
    if set(lead + tail) & set("+-±"):  # a sign has one place, and the model may have seen a plus as a star or a minus
        before, after = before.translate(_NO_SIGNS), after.translate(_NO_SIGNS)
        if tail and own == set(tail) & set("+-±"):  # "17.05-" is how "-17.05" looks in a Hebrew line
            lead, tail = "".join(own) + lead, "".join(c for c in tail if c not in own)
    if lead:
        after = after.translate(_NO_SIGNS)
        before = "".join(c for c in before if c in "(\"'") + lead
    if tail:
        after = tail + "".join(c for c in after if c in ")\"'")
    return before + digits + after


def _temperature(core: str, known: str) -> str | None:
    """A temperature with one sign before it. Tesseract is unsure of the whole word because of the degree sign, so its confidence says
    nothing about the plus or minus. A plus that either of them has is one: the model takes it for a minus, and not the other way round."""
    ours, theirs = _DEGREES.fullmatch(core), _DEGREES.fullmatch(known)
    if not ours or not theirs or ours[2] != theirs[2] or ours[4] != theirs[4]:
        return None
    signs = ours[1] + ours[5] + theirs[1] + theirs[5]
    return next((sign for sign in "±+-" if sign in signs), "") + ours[2] + "°" + ours[4]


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
    if degrees := _temperature(core, known):
        return token if degrees == core else _as_written(before + degrees + after, token)
    if known.startswith(("+", "-")) and core == known[1:] + known[0] and known[1:2].isdigit():  # the same sign, and Tesseract has it before the number
        return _as_written(before + known + after, token)
    if _PLUS.search(known) and not _LATIN.search(core + known) and not _HEBREW.search(core):
        # The model saw few plus signs in training: for one it writes a star, a minus, a 4 or nothing. So the sign and how many digits
        # there are come from Tesseract, however sure it is, and only the digits themselves from the model.
        if core[0] == known[0] == "(":
            before, core, known = before + "(", core[1:], known[1:]
        if core[-1:] == known[-1:] == ")":
            core, known, after = core[:-1], known[:-1], ")" + after
        new = _figure(core, known) if len(re.sub(r"\D", "", core)) == len(re.sub(r"\D", "", known)) else known
        return token if new is None or new == core else _as_written(before + new + after, token)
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
    elif (zone := _ZONE.fullmatch(known)) and core.startswith(zone[1]) and core.endswith(zone[2]):  # "UTC--4", "UTC43"
        new = known
    elif set(known) & set("+±-") and known.strip(_SIGN_MARKS) == core.strip(_SIGN_MARKS) and re.search(r"\d", core) and _LATIN.search(core):  # "+7°C"
        new = known
    elif _LATIN.search(core) and re.search(r"\d", core) and _alnum(core) == _alnum(known) and len(known) >= len(core) and not _HEBREW.search(core + known):  # "UTC+3"
        new = known
    elif re.search(r"\d", core) and re.search(r"\d", known):
        new = _figure(core, known)
    return token if new is None or new == core else _as_written(before + new + after, token)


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
    known = [word for word in _plain(first).split() if word]
    words = _measures(text.split(), known)
    plus = {re.sub(r"\D", "", word) for word in known if _PLUS.search(word)}
    for i in range(len(words) - 2, -1, -1):  # "* 54" for "+54"
        if plus and not words[i].strip(_SIGN_MARKS) and re.sub(r"\D", "", words[i + 1]) in plus:
            words[i:i + 2] = [words[i] + words[i + 1]]
    out = []

    def key(word: str) -> str:  # a word is the same whatever sign was seen on it
        return _core(word).strip(_SIGN_MARKS) or _core(word)

    for kind, a0, a1, b0, b1 in SequenceMatcher(None, list(map(key, known)), list(map(key, words)), autojunk=False).get_opcodes():
        theirs, ours = known[a0:a1], words[b0:b1]
        if kind == "delete" and theirs == ["|"] and out and b0 < len(words) and not out[-1].endswith(":"):  # after a label it is the field's frame
            out.append("|")
        elif kind == "delete" and theirs == ["+"] and sure.get("+", 100.0) >= SURE and out and out[-1][-1:].isdigit() and words[b0:] and words[b0][:1].isdigit():  # "3 + 5"
            out.append("+")
        elif kind == "replace":
            i = 0
            for token in ours:
                if theirs[i:i + 1] == ["+"] and (token == "4" or not token.strip(_SIGN_MARKS)) and len(ours) == len(theirs):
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
                    out.append(_word(token, theirs[i], sure.get(theirs[i], 100.0)) if i < len(theirs) and len(ours) == len(theirs) else token)
                    i += 1
        else:
            out.extend(_word(token, other, sure.get(other, 100.0)) for token, other in zip(ours, theirs)) if kind == "equal" else out.extend(ours)
    return samekh(" ".join(out) if out != text.split() else text, first)
