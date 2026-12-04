"""Generate OCR pairs for polarity settlement: ``python -m tests.synth.sign_settlement [count]``."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
import random
import re

from heocr.ocr.crnn import LineReading, number_reading, ordered_as

POLARITIES = ("", "+", "-", "±")
FORMS = ("prefix", "spaced prefix", "suffix", "spaced suffix")
FAMILIES = ("temperature", "number", "range", "tolerance", "unit", "rtl")


def _print(sign, value, unit, placement):
    gap = " " if placement.startswith("spaced") and sign else ""
    glyph = "−" if sign == "-" and placement.startswith("spaced") else sign
    return glyph + gap + value + unit if placement.endswith("prefix") else value + unit + gap + glyph


def cases(count):
    variants = list(product(FAMILIES, POLARITIES, POLARITIES, FORMS, FORMS, (0., 20., 59., 100.)))
    rng = random.Random(397)
    rng.shuffle(variants)
    for index in range(count):
        family, a, b, form_a, form_b, confidence = variants[index % len(variants)]
        value = f"{rng.randrange(2, 49)}.{rng.randrange(1, 10)}"
        unit = rng.choice(("°C", "°F")) if family == "temperature" else rng.choice(("kg", "m/s", "%", "קג")) if family == "unit" else ""
        def line(sign, placement):
            field = _print(sign, value, unit, placement)
            if family == "range":
                return f"טווח: {field} – +91.8"
            if family == "tolerance":
                return f"מדידה: 91.8 mm  {field}"
            if family == "rtl":
                return f"במדידה: ({field}) נצפתה סטייה"
            return f"Observed: {field}" if family == "temperature" else f"נמדד: {field} ביחידה"
        yield family, line(a, form_a), line(b, form_b), confidence, value, unit, (a or b) if not (a and b) or a == b else "", a != b


def check(case):
    family, first, second, confidence, magnitude, unit, wanted, warn = case
    words = [(word, confidence) for word in first.split()]
    output = ordered_as(LineReading(second, confidence=1 - confidence / 100), first, words)
    glyph = "[+−±-]"
    parsed = re.search(rf"({glyph})?\s*(?<!\d){re.escape(magnitude)}(?!\d)(?:{re.escape(unit)})?\s*({glyph})?", output.text)
    seen = {mark.replace("−", "-") for mark in (parsed.groups() if parsed else ()) if mark}
    if parsed is None or seen != set(wanted) or family == "range" and "– +91.8" not in output.text:
        raise AssertionError((case, output.text, seen))
    if bool(any(output.polarity)) != warn:
        raise AssertionError((case, output.polarity))
    if warn:
        evidence = number_reading(words, first, output, (0, 0, 1, 1))
        if not evidence.get("sign_disagreement") or magnitude not in evidence["first"] or magnitude not in evidence["second"]:
            raise AssertionError((case, evidence))
    return family


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("count", type=int, nargs="?", default=160_000)
    args = parser.parse_args()
    print(dict(sorted(Counter(check(case) for case in cases(args.count)).items())))
