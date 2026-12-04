"""Keep each name with the office printed below it in a two-column signature block."""

from dataclasses import replace
import re

from heocr.ocr.beside import _pieces
from heocr.ocr.tesseract import OcrLine, OcrWord


_HEBREW_WORD = re.compile(r"[א-ת][א-ת־׳״'.\"-]*\Z")
_OFFICE = re.compile(
    r"^(?:(?:ממלאת? מקום|סגן|סגנית) )?"
    r"(?:ראש|שרת?|נשיאת?|יושבת? ראש|מנהלת?|מנכ[״\"׳']?ל(?:ית)?|ממונה|יו[״\"׳']?ר) [א-ת]"
)


def _span(words: list[OcrWord]) -> tuple[float, float]:
    return min(w.bbox[0] for w in words), max(w.bbox[2] for w in words)


def _bands(line: OcrLine, min_gap: float) -> tuple[list[OcrWord], list[OcrWord]] | None:
    if (len(line.words) < 4 or len(line.confidences) != len(line.words)
            or line.text != " ".join(w.text for w in line.words)
            or not all(_HEBREW_WORD.fullmatch(w.text) for w in line.words)):
        return None
    by_x = sorted(line.words, key=lambda w: w.bbox[0])
    # A second large gap would leave three pieces with no clear pairing.
    cuts = [i for i, (left, right) in enumerate(zip(by_x, by_x[1:]), 1)
            if right.bbox[0] - left.bbox[2] >= min_gap]
    if len(cuts) != 1:
        return None
    edge = by_x[cuts[0]].bbox[0]
    return ([w for w in line.words if w.bbox[0] >= edge], [w for w in line.words if w.bbox[0] < edge])


def _signature_rows(name_row: OcrLine, office_row: OcrLine, width: int):
    height = (name_row.bbox[3] - name_row.bbox[1] + office_row.bbox[3] - office_row.bbox[1]) / 2
    pitch = office_row.bbox[1] - name_row.bbox[1]
    if height <= 0 or not .85 * height <= pitch <= 2.7 * height:
        return None
    gap = max(3.4 * height, .068 * width)
    names, offices = _bands(name_row, gap), _bands(office_row, gap)
    if names is None or offices is None:
        return None
    for name, office in zip(names, offices, strict=True):
        if (not 2 <= len(name) <= 4 or not 2 <= len(office) <= 7
                or _OFFICE.match(" ".join(w.text for w in name))
                or not _OFFICE.match(" ".join(w.text for w in office))):
            return None
        a, b = _span(name)
        c, d = _span(office)
        if abs((a + b) - (c + d)) > max(3 * height, .4 * (d - c)):
            return None
    # Both rows must share the gap. A wide shift can otherwise make a label
    # from one column look like the office under the other signer.
    right_edge = min(_span(names[0])[0], _span(offices[0])[0])
    left_edge = max(_span(names[1])[1], _span(offices[1])[1])
    if right_edge - left_edge < .75 * gap:
        return None
    return names, offices


def order_signatories(lines: list[OcrLine], width: int) -> list[OcrLine] | None:
    """Split two rows that OCR read across into one name-and-office paragraph per signer."""
    ordered = []
    i = 0
    while i < len(lines):
        pair = _signature_rows(lines[i], lines[i + 1], width) if i + 1 < len(lines) else None
        if pair is None:
            ordered.append(lines[i])
            i += 1
            continue
        names, offices = (_pieces(line, bands) for line, bands in zip(lines[i:i + 2], pair, strict=True))
        for column, (name, office) in enumerate(zip(names, offices, strict=True)):
            paragraph = (f"signatories.{i}", str(column))
            ordered.extend((replace(name, paragraph=paragraph), replace(office, paragraph=paragraph)))
        i += 2
    return ordered if len(ordered) != len(lines) else None
