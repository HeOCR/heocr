"""Logical marked content whose synthetic PDFium boxes give the wrong order."""

from __future__ import annotations

from collections import defaultdict
import ctypes
from dataclasses import replace
import re

from heocr.pdf.lines import BuiltLine, logical_text

_INTEGER = re.compile(r"(?<!\S)([0-9]{3,6})([,;:])(?=\s|$)")
_WORD = re.compile("[א-ת]{3,}")


def declaration(raw, obj) -> str | None:
    """A single, short, explicitly encoded ActualText. Ignore ambiguous nested replacements."""
    count = raw.FPDFPageObj_CountMarks(obj)
    if not 0 < count <= 16 or not hasattr(raw, "FPDFPageObjMark_GetParamBlobValue"):
        return None
    text = None
    for index in range(count):
        mark = raw.FPDFPageObj_GetMark(obj, index)
        if raw.FPDFPageObjMark_GetParamValueType(mark, b"ActualText") == raw.FPDF_OBJECT_UNKNOWN:
            continue
        if text is not None:
            return None
        buf = (ctypes.c_ubyte * 512)()
        length = ctypes.c_ulong()
        if not raw.FPDFPageObjMark_GetParamBlobValue(mark, b"ActualText", buf, len(buf), ctypes.byref(length)):
            return None
        if not 2 < length.value <= len(buf) or bytes(buf[:2]) != b"\xfe\xff":
            return None
        try:
            text = bytes(buf[2:length.value]).decode("utf-16-be")
        except UnicodeDecodeError:
            return None
    return text


def _edge_space(text: str, declared: str, visual: str) -> str:
    """A final space can fall outside the line, leaving the comma against the next word."""
    label = declared.removesuffix(" ")
    if label == declared or visual != label[::-1] or len(re.findall("[0-9]+", text)) != 1:
        return text
    # Require the entire Hebrew label, punctuation included, and a single
    # backwards integer. A bare number or a partial declaration is ambiguous.
    match = re.fullmatch(r"([א-ת]{2,}(?: [א-ת]{2,})+ )([0-9]{3,6})([,;:])", label)
    if not match:
        return text
    prefix, number, sep = match.groups()
    shown = prefix + number[::-1] + sep
    if shown not in text or label in text:
        return text
    return text.replace(shown, label, 1)


def restore(line: BuiltLine) -> str:
    """Use a logical replacement only where its relation to the line is unambiguous."""
    text = line.text
    if (line.direction != "rtl" or not any(a.actual_text for a in line.atoms)
            or not re.search("[א-ת]", text) or any(c.isalpha() and not "א" <= c <= "ת" for c in text)
            or any(a.repaired or a.unsure_digit for a in line.atoms)):
        return text
    runs = defaultdict(list)
    other = []
    for atom in line.atoms:
        if atom.actual_text:
            runs[atom.run].append(atom)
        else:
            other.append(atom)
    for atoms in runs.values():
        declared = atoms[0].actual_text
        if not declared or declared in text:
            continue
        if len(atoms) == len(declared) - 1 and declared.endswith(" ") and not any(a.invisible for a in atoms):
            visual = "".join(a.text for a in sorted(atoms, key=lambda a: a.cx))
            repaired = _edge_space(text, declared, visual)
            if repaired != text:
                return repaired
        if len(atoms) != len(declared):
            continue
        visual = "".join(a.text for a in sorted(atoms, key=lambda a: a.cx))
        if atoms[0].invisible and visual == declared and len(runs) == 1 and other:
            # Some producers lay a second, logical copy over the real glyphs.
            # Never reverse a word on its spelling alone. The independently
            # positioned letters must reproduce the entire declaration.
            if (not any(a.invisible for a in other)
                    and min(a.x0 for a in other) <= min(a.x0 for a in atoms)
                    and max(a.x1 for a in other) >= max(a.x1 for a in atoms)
                    and any(w[::-1] in text and w[::-1] not in declared for w in _WORD.findall(declared))
                    and logical_text([replace(a) for a in other])[0] == declared):
                return declared
        elif not atoms[0].invisible and visual == declared[::-1]:
            # PDFium distributed the whole declaration backwards, including
            # punctuation. Inverse bidi would leave the digits in that order.
            # A single isolated integer excludes dates, phones and ranges.
            match = _INTEGER.search(declared)
            if match and len(re.findall("[0-9]+", declared)) == 1 and len(re.findall("[0-9]+", text)) == 1:
                number, sep = match.groups()
                shown = _INTEGER.search(text)
                if shown and shown.groups() == (number[::-1], sep):
                    return text[:shown.start(1)] + number + text[shown.end(1):]
    return text
