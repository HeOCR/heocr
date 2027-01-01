"""Check legacy Hebrew per PDF font, before the ordinary line and table builders."""

from __future__ import annotations

import re
from collections import defaultdict

from heocr import repairs
from heocr.legacy_hebrew import CODES, LETTERS, MAC_SYMBOLS, MAPPINGS, convincing, suspect
from heocr.pdf.lines import Atom, visual_words

_MIN_AGREE = 3
_MAX_CROPS = 12
_MAX_PAGE_CROPS = 24
_MIN_VERIFIED_SHARE = 0.90


def _words(atoms, mapping):
    # Unlike the stream, these positions don't depend on how the author
    # stored the line. The rightmost printed letter starts a Hebrew word.
    for group in visual_words(atoms):
        logical = group[::-1]
        text = "".join(mapping.get(a.text[0], " ") for a in logical)
        for match in re.finditer("[א-ת]+", text):
            yield match[0], logical[match.start():match.end()]


def _unread_companions(fonts, unresolved, pending):
    # Keep a visible layer only if native Hebrew and a separately verified
    # body survive. A small, uncheckable label must not replace either with
    # a guess from page OCR. Count encoded letters, not spaces or native text.
    verified = sum(a.text[0] in mapping and mapping[a.text[0]] in LETTERS
                   for font, mapping in pending.items() for a in fonts[font] if not a.repaired)
    missing = defaultdict(list)
    for font, mapping in unresolved.items():
        for a in fonts[font]:
            if not font or a.repaired or re.search("[a-zA-Zא-ת]", a.text):
                return []
            if a.text[0] in mapping:
                missing[a.run].append(a)
    count = sum(map(len, missing.values()))
    if not count or verified < _MIN_VERIFIED_SHARE * (verified + count):
        return []
    boxes = []
    for run in missing.values():
        boxes.append([min(a.x0 for a in run), min(a.y0 for a in run), max(a.x1 for a in run), max(a.y1 for a in run)])
        for a in run:
            a.text = " "  # preserve separation between the surviving words
    return boxes


def check(atoms: list[Atom], read_word, *, visible: bool = True, rotated=()) -> dict:
    """Stage substitutions by font before deciding whether the layer can be used."""
    if not any(a.text[:1] in CODES for a in atoms):
        return {}
    fonts = defaultdict(list)
    for atom in atoms:
        if atom.text:
            fonts[atom.run[1]].append(atom)
    pending = {}
    unclassified = {}
    unresolved = {}
    native = False
    attempted = 0
    evidence = []
    for font, group in fonts.items():
        original = "".join(a.text[0] for a in group)
        name = suspect(original)
        if not name:
            unclassified[font] = original
            if font and re.search("[א-ת]{2}", original):
                native = True
            continue
        mapping = MAPPINGS[name]
        unresolved[font] = mapping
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
        del unresolved[font]
        pending[font] = mapping
    if not evidence:
        return {}
    # A short heading or a widely tracked word in another font may be too
    # short for the initial detector. Never borrow the body's mapping for it.
    for name in dict.fromkeys(entry["alphabet"] for entry in evidence):
        mapping = MAPPINGS[name]
        for font, original in unclassified.items():
            if len(set(original).intersection(mapping)) >= 4 and all(
                c in mapping or not c.isalpha() or (name == "hebrew/mac_roman" and c in MAC_SYMBOLS) for c in original
            ):
                if font not in unresolved:
                    unresolved[font] = mapping
                    evidence.append({"alphabet": name, "checked": 0, "agreed": 0})
    info: dict = {"legacy_fonts": evidence}
    if unresolved:
        # A negative crop check still vetoes a partial reading.
        boxes = []
        if visible and native and pending and all(not e["checked"] or e["agreed"] >= _MIN_AGREE for e in evidence):
            # Sideways labels can use the very same font objects. Include
            # them in the decision, never as evidence from upright crops.
            for a in rotated:
                fonts[a.run[1]].append(a)
            boxes = _unread_companions(fonts, unresolved, pending)
        if not boxes:
            return {**info, "legacy_layer_unusable": True}
        info["legacy_unread_boxes"] = boxes
    changed = 0
    for font, mapping in pending.items():
        for a in fonts[font]:
            if not a.repaired and a.text[0] in mapping:
                a.layer_text = f"U+{ord(a.text[0]):04X}"
                a.text = mapping[a.text[0]] + a.text[1:]
                a.repaired = repairs.LEGACY_HEBREW.rule_id
                changed += 1
    return {**info, "legacy_chars": changed}
