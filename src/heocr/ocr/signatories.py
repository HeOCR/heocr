"""Keep each name with the role printed below it in a signature block."""

from dataclasses import replace
import re
from statistics import median

from heocr.ocr.beside import _pieces
from heocr.ocr.tesseract import OcrLine, OcrWord


_HEBREW_WORD = re.compile(r"[א-ת][א-ת־׳״'.\"-]*\Z")
_OFFICE = re.compile(
    r"^(?:(?:ממלאת? מקום|סגן|סגנית) )?"
    r"(?:ראש|שרת?|נשיאת?|יושבת? ראש|מנהלת?|מנכ[״\"׳']?ל(?:ית)?|ממונה|יו[״\"׳']?ר) [א-ת]"
)
_CAPTION = re.compile(r"^חתימת [א-ת]")


def _span(words: list[OcrWord]) -> tuple[float, float]:
    return min(w.bbox[0] for w in words), max(w.bbox[2] for w in words)


def _bands(line: OcrLine, min_gap: float) -> list[list[OcrWord]] | None:
    if (len(line.words) < 2 or len(line.confidences) != len(line.words)
            or line.text != " ".join(w.text for w in line.words)
            or not all(_HEBREW_WORD.fullmatch(w.text) for w in line.words)):
        return None
    by_x = sorted(line.words, key=lambda w: w.bbox[0])
    cuts = [i for i, (left, right) in enumerate(zip(by_x, by_x[1:]), 1)
            if right.bbox[0] - left.bbox[2] >= min_gap]
    if not 1 <= len(cuts) <= 2:
        return None
    edges = [0, *cuts, len(by_x)]
    bands = []
    for a, b in reversed(list(zip(edges, edges[1:]))):
        chosen = {id(w) for w in by_x[a:b]}
        bands.append([w for w in line.words if id(w) in chosen])
    return bands


def _signature_rows(name_row: OcrLine, office_row: OcrLine, width: int, captions_only: bool):
    height = (name_row.bbox[3] - name_row.bbox[1] + office_row.bbox[3] - office_row.bbox[1]) / 2
    pitch = office_row.bbox[1] - name_row.bbox[1]
    if height <= 0 or pitch <= 0:
        return None
    gap = max(3.4 * height, .068 * width)
    names, offices = _bands(name_row, gap), _bands(office_row, gap)
    if names is None or offices is None or len(names) != len(offices):
        return None
    explicit = all(_CAPTION.match(" ".join(w.text for w in office)) for office in offices)
    if not explicit and (captions_only or len(names) != 2):
        return None
    # A detector adds crop margins to each piece. Word boxes give the pitch
    # a reliable scale even when the two crop rows overlap on a tilted scan.
    if explicit:
        height = median(w.bbox[3] - w.bbox[1] for line in (name_row, office_row) for w in line.words)
    if not .85 * height <= pitch <= (3.4 if explicit else 2.7) * height:
        return None
    for name, office in zip(names, offices, strict=True):
        name_text = " ".join(w.text for w in name)
        office_text = " ".join(w.text for w in office)
        if (not (1 if explicit else 2) <= len(name) <= 4 or not 2 <= len(office) <= 7
                or _OFFICE.match(name_text) or _CAPTION.match(name_text)
                or not (explicit or _OFFICE.match(office_text))):
            return None
        a, b = _span(name)
        c, d = _span(office)
        aligned_edges = explicit and min(abs(a - c), abs(b - d)) <= .65 * height
        if not aligned_edges and abs((a + b) - (c + d)) > max(3 * height, .4 * (d - c)):
            return None
    # Both rows must share the gap. A wide shift can otherwise make a label
    # from one column look like the office under the other signer.
    bands = [(min(_span(name)[0], _span(office)[0]), max(_span(name)[1], _span(office)[1]))
             for name, office in zip(names, offices, strict=True)]
    if any(right[0] - left[1] < .75 * gap for right, left in zip(bands, bands[1:])):
        return None
    return names, offices


def order_signatories(lines: list[OcrLine], width: int, *, captions_only: bool = False) -> list[OcrLine] | None:
    """Split two rows that OCR read across into one name-and-office paragraph per signer."""
    ordered = []
    i = 0
    while i < len(lines):
        pair = _signature_rows(lines[i], lines[i + 1], width, captions_only) if i + 1 < len(lines) else None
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
