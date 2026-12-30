"""Check legacy Hebrew per PDF font, before the ordinary line and table builders."""

from __future__ import annotations

import re
from collections import defaultdict

from heocr import repairs
from heocr.legacy_hebrew import CODES, MAC_SYMBOLS, MAPPINGS, convincing, suspect
from heocr.pdf.lines import Atom, visual_words

_MIN_AGREE = 3
_MAX_CROPS = 12
_MAX_PAGE_CROPS = 24


def _words(atoms, mapping):
    # Unlike the stream, these positions don't depend on how the author
    # stored the line. The rightmost printed letter starts a Hebrew word.
    for group in visual_words(atoms):
        logical = group[::-1]
        text = "".join(mapping.get(a.text[0], " ") for a in logical)
        for match in re.finditer("[א-ת]+", text):
            yield match[0], logical[match.start():match.end()]


def check(atoms: list[Atom], read_word) -> dict:
    """Stage all substitutions. One unresolved font sends the page to OCR."""
    if not any(a.text[:1] in CODES for a in atoms):
        return {}
    fonts = defaultdict(list)
    for atom in atoms:
        if atom.text:
            fonts[atom.run[1]].append(atom)
    pending = []
    unclassified = []
    attempted = 0
    evidence = []
    for font, group in fonts.items():
        original = "".join(a.text[0] for a in group)
        name = suspect(original)
        if not name:
            unclassified.append(original)
            continue
        mapping = MAPPINGS[name]
        result = {"alphabet": name, "checked": 0, "agreed": 0}
        evidence.append(result)
        if not font or re.search("[A-Za-z]{2}|[א-ת]", original):
            continue
        words = list(_words(group, mapping))
        if not convincing([w for w, _ in words]):
            continue
        seen = set()
        for word, crop in words:
            if attempted >= _MAX_PAGE_CROPS:
                break
            if not 4 <= len(word) <= 10 or word in seen:
                continue
            seen.add(word)
            reading = read_word(crop)
            if reading is None:
                break
            attempted += 1
            result["checked"] += 1
            if re.sub("[\u0591-\u05bd\u05bf\u05c1\u05c2\u05c7]", "", reading.strip()) == word:
                result["agreed"] += 1
            if result["agreed"] >= _MIN_AGREE or result["checked"] >= _MAX_CROPS:
                break
        if result["agreed"] < _MIN_AGREE:
            continue
        if name == "hebrew/mac_roman" and sum(original.count(c) for c in "†Æ¨¢∫") >= 3:
            mapping = mapping | MAC_SYMBOLS
        pending.append((group, mapping))
    if not evidence:
        return {}
    # A short heading or a widely tracked word in another font may be too
    # short for the initial detector. Never borrow the body's mapping for it.
    for name in {entry["alphabet"] for entry in evidence}:
        mapping = MAPPINGS[name]
        for original in unclassified:
            if len(set(original).intersection(mapping)) >= 4 and all(
                c in mapping or not c.isalpha() or (name == "hebrew/mac_roman" and c in MAC_SYMBOLS) for c in original
            ):
                evidence.append({"alphabet": name, "checked": 0, "agreed": 0})
                break
    if len(pending) != len(evidence):
        return {"legacy_fonts": evidence, "legacy_layer_unusable": True}
    changed = 0
    for group, mapping in pending:
        for a in group:
            if not a.repaired and a.text[0] in mapping:
                a.layer_text = f"U+{ord(a.text[0]):04X}"
                a.text = mapping[a.text[0]] + a.text[1:]
                a.repaired = repairs.LEGACY_HEBREW.rule_id
                changed += 1
    return {"legacy_fonts": evidence, "legacy_chars": changed}
