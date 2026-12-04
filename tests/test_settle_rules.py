"""General rules of the step that settles the line reader's text with Tesseract's reading, on some thousand made-up lines with a fixed
seed. One word of each line is a number, a code, a grade, a unit or the like, and one or both of the readings have a typical mistake
in it: a character taken for another, left out or added."""
from __future__ import annotations

import random
import re
import unittest
from collections import Counter

from heocr.ocr.crnn import LineReading, figures_differ, ordered_as

LINES = 6000
HEBREW, LATIN = "אבגדהוזחטיכלמנסעפצקרשת", "ABCDEFGHKLMNPRSTXZ"
MIXED_UP = [("0", "O"), ("1", "l"), ("4", "+"), ("8", "&"), ("0", "ס"), ("1", "ו"), ("5", "S"), ("6", "8"), ("3", "8"), ("7", "1"), ("+", "-"), (".", ","), (".", ""),
            (",", ""), (":", "."), ("/", ""), ("-", ""), ("#", "4"), ("°", "9"), ("@", "Q"), ("+", "*"), ("-", "--")]


class Lines:
    def __init__(self, seed: int):
        self.random = random.Random(seed)
        r, d = self.random, self.digits
        self.kinds = [
            lambda: d(r.randint(1, 5)), lambda: f"{r.randint(1, 99)},{d(3)}", lambda: f"{r.randint(0, 999)}.{d(2)}", lambda: r.choice("+-") + d(r.randint(1, 3)),
            lambda: f"{r.choice('+-')}{r.randint(1, 9)},{d(3)}.{d(2)}", lambda: f"{r.randint(1, 99)}%", lambda: f"{r.randint(1, 28)}.{r.randint(1, 12)}.{d(4)}",
            lambda: f"{r.randint(0, 23):02d}:{r.randint(0, 59):02d}", lambda: f"{r.randint(1, 9)}/{r.randint(1, 9)}", lambda: self.latin(r.randint(1, 3)) + d(r.randint(1, 3)),
            lambda: self.latin(1) + d(1) + self.latin(1), lambda: self.latin(r.randint(1, 2)) + r.choice(["+", "++", "-", "#"]), lambda: f"{r.choice(['', '+', '-'])}{r.randint(1, 40)}°C",
            lambda: "₪" + d(3), lambda: f"{self.latin(2)}-{d(4)}", lambda: f"0{d(1)}-{d(7)}", lambda: f"{d(2)}-{d(2)}", lambda: f"ב-{d(2)}", lambda: "#" + d(2),
            lambda: f"{d(2)} {r.choice(['inch', 'kg', 'bar', 'GB', 'mm'])}", lambda: f"{self.latin(3).lower()}{d(2)}@mail.co.il", lambda: r.choice(["MP3", "B12", "CO2", "R&D", "C++", "H2O"]),
            lambda: self.hebrew(3) + d(1), lambda: self.hebrew(1) + d(2), lambda: d(1) + self.hebrew(1), lambda: f"דירה {d(1)}", lambda: f"{self.hebrew(2)}-{d(2)}"]

    def digits(self, n: int) -> str:
        return "".join(self.random.choice("0123456789") for _ in range(n))

    def latin(self, n: int) -> str:
        return "".join(self.random.choice(LATIN) for _ in range(n))

    def hebrew(self, n: int | None = None) -> str:
        return "".join(self.random.choice(HEBREW) for _ in range(n or self.random.randint(2, 6)))

    def misread(self, word: str) -> str:
        r, chance = self.random, self.random.random()
        if chance < 0.45:
            choice = [(a, b) for a, b in MIXED_UP if a in word] + [(b, a) for a, b in MIXED_UP if b and b in word]
            if choice:
                a, b = r.choice(choice)
                at = r.choice([m.start() for m in re.finditer(re.escape(a), word)])
                return word[:at] + b + word[at + len(a):]
        at = r.randrange(len(word))
        if chance < 0.7 and len(word) > 1:
            return word[:at] + word[at + 1:]
        return word[:at] + (r.choice("0148+-.") if chance < 0.85 else r.choice("0123456789")) + word[at:]

    def __iter__(self):
        """The reader's line, Tesseract's, its confidence, and the line's Hebrew words that nobody misread."""
        for _ in range(LINES):
            words, special = [self.hebrew() for _ in range(self.random.randint(1, 3))], self.random.choice(self.kinds)()
            at, who = self.random.randrange(len(words) + 1), self.random.random()
            lines = [" ".join([*words[:at], *([word] if word else []), *words[at:]])
                     for word in (special, self.misread(special), self.misread(special))]
            reader, tesseract = (lines[0], lines[0]) if who < 0.2 else (lines[1], lines[0]) if who < 0.6 else (lines[0], lines[1]) if who < 0.8 else (lines[1], lines[2])
            yield reader, tesseract, self.random.choice((95.0, 20.0)), words


def digits(text: str, *others: str) -> Counter:
    """The digits of a line. Noughts don't count where one of the readings has one in or beside a Hebrew word: there it is a round samekh, or a
    speck."""
    beside = any(re.search("0(?=-?[א-ת])|(?<=[א-ת])-?0", line) for line in (text, *others))
    return Counter(re.findall("[1-9]" if beside else r"\d", text))


def signed(text: str) -> Counter:
    """The plus and minus signs before numbers. Two signs are one, the one beside the number: "--8" is "-8"."""
    return Counter(re.findall(r"(?<![\w)#*+-])(?<!\d[.,])[+-]*([+-])(?=\d)", text))


def plain(text: str) -> str:
    """The line as it may stand where both readings are the same: a nought beside Hebrew letters as a samekh, a doubled sign as one, and a star
    before a temperature as the plus it can only be."""
    return re.sub(r"\*(?=\d+°)", "+", re.sub(r"([+-])\1+(?=\d)", r"\1", re.sub(r"0(?=[א-ת])|(?<=[א-ת])0", "ס", text)))


class SettleRulesTest(unittest.TestCase):
    def setUp(self):
        self.broken: dict[str, list] = {}

    def rule(self, name: str, holds: bool, *case) -> None:
        if not holds:
            self.broken.setdefault(name, []).append(case)

    def test_what_holds_for_every_line(self):
        for reader, tesseract, sure, words in Lines(20261204):
            reading = ordered_as(LineReading(reader), tesseract, [(word, sure) for word in tesseract.split()])
            text, case = reading.text, (reader, tesseract, sure, reading.text)
            recorded = bool(figures_differ(tesseract, text) or any(reading.signs))
            if reader == tesseract:
                self.rule("what both read stays", text == reader or plain(text) == plain(reader), *case)
                self.rule("what both read is not recorded as a difference", not recorded or text != reader, *case)
                continue
            if not recorded:
                look_alike = set("OולlI1סoSs") & set(reader)  # a letter settled as Tesseract's digit
                self.rule("no digit of the reader's goes in silence", not digits(reader, tesseract) - digits(text, reader, tesseract), *case)
                self.rule("no digit of Tesseract's goes in silence", not digits(tesseract, reader) - digits(text, reader, tesseract), *case)
                self.rule("no digit comes in silence", bool(look_alike) or not digits(text, reader, tesseract) - digits(reader, tesseract), *case)
                self.rule("no plus or minus changes in silence", bool(look_alike) or signed(reader) == signed(tesseract), *case)
            self.rule("nothing comes that neither has", not set(text) - set(reader) - set(tesseract) - {" "} - (set("ס") if set("0oO") & set(reader) else set()) - (set("+") if re.search(r"--|\*\d", reader) and "-" not in tesseract else set()), *case)
            self.rule("no plus without one, or a double minus", "+" not in text or "+" in reader + tesseract or bool(re.search(r"--|-\d|\d4|4\d|ד|\*", reader)), *case)
            kept = [word for word in text.split() if word in words]
            self.rule("the Hebrew words keep their order", kept == [word for word in words if word in kept] or len(set(words)) < len(words), *case)
        self.assertEqual({name: (len(cases), cases[:3]) for name, cases in self.broken.items()}, {})


if __name__ == "__main__":
    unittest.main()
