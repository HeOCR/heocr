"""Output text forms: how Hebrew text is spelled in the record (``extract(text_form=...)``).

``as_read`` (the default) keeps the text exactly as the readers wrote it.

``nfc`` applies Unicode NFC and spells every Hebrew presentation form (U+FB1D–U+FB4F) and Yiddish
ligature (U+05F0–U+05F2) as plain letters and marks. NFC already decomposes the canonical presentation
forms (letters with dagesh, shin dots and so on); the compatibility-only ones are mapped here: the wide
letters U+FB21–U+FB28 to their base letters, U+FB20 to ayin, U+FB29 to '+' and U+FB4F to alef lamed. The
ligatures become the letter sequences (וו, וי, יי), the one form every reader can emit.

``unicode`` does everything ``nfc`` does and writes the Hebrew signs for ASCII look-alikes in Hebrew
context: an apostrophe or U+2019 right after a Hebrew letter (and its marks) becomes geresh U+05F3; a
double quote or U+201D with a Hebrew letter on both sides becomes gershayim U+05F4; a hyphen-minus with a
Hebrew letter on both sides becomes maqaf U+05BE. A colon stays a colon: it cannot be told from a verse
end, so it is never made sof pasuq U+05C3. No reader produces teamim, so none are added or changed.

``apply_with_map`` also returns an index map, one new boundary for every old boundary 0..len(old), so
character offsets into the text (word spans, bidi runs, note references) can follow a change of length.
"""

from __future__ import annotations

import re
import unicodedata

AS_READ = "as_read"
NFC = "nfc"
UNICODE = "unicode"
FORMS = (AS_READ, NFC, UNICODE)

# Presentation forms with only a compatibility decomposition, which NFC leaves alone.
_COMPAT = {
    "\uFB20": "\u05E2",  # alternative ayin
    "\uFB21": "\u05D0", "\uFB22": "\u05D3", "\uFB23": "\u05D4", "\uFB24": "\u05DB",  # wide letters
    "\uFB25": "\u05DC", "\uFB26": "\u05DD", "\uFB27": "\u05E8", "\uFB28": "\u05EA",
    "\uFB29": "+",  # alternative plus sign
    "\uFB4F": "\u05D0\u05DC",  # alef lamed ligature
}
_LIGATURES = {"\u05F0": "\u05D5\u05D5", "\u05F1": "\u05D5\u05D9", "\u05F2": "\u05D9\u05D9"}

_LETTER = "\u05D0-\u05EA"
_MARKS = "".join(chr(c) for c in range(0x0591, 0x05C8) if unicodedata.category(chr(c)) == "Mn") + "\uFB1E"
_MARK_CLASS = f"[{re.escape(_MARKS)}]"
_AFTER_LETTER = re.compile(f"[{_LETTER}]{_MARK_CLASS}*\\Z")
_STARTS_LETTER = re.compile(f"[{_LETTER}]")
_GERSHAYIM = re.compile(f"([{_LETTER}]{_MARK_CLASS}*)[\"\u201D](?=[{_LETTER}])")
_MAQAF = re.compile(f"([{_LETTER}]{_MARK_CLASS}*)-(?=[{_LETTER}])")


def check(form: str) -> str:
    """Return ``form`` if it is a known text form, else raise ``ValueError``."""
    if form not in FORMS:
        raise ValueError(f"text_form must be one of {', '.join(repr(f) for f in FORMS)}")
    return form


def apply(text: str, form: str) -> str:
    """Return ``text`` in ``form``."""
    return apply_with_map(text, form)[0]


def apply_with_map(text: str, form: str) -> tuple[str, list[int]]:
    """Return ``text`` in ``form`` and the map from each old boundary 0..len(text) to a new one.

    The map is non-decreasing and maps 0 to 0 and len(text) to the new length. Boundaries between
    clusters (a character and the marks after it) map exactly; NFC only reorders marks inside a cluster.
    """
    check(form)
    if form == AS_READ:
        return text, list(range(len(text) + 1))
    spelled, first = _spell_letters(text)
    normal, second = _nfc(spelled)
    if form == UNICODE:
        normal = _signs(normal)  # one character for one: the map does not change
    return normal, [second[i] for i in first]


def _spell_letters(text: str) -> tuple[str, list[int]]:
    parts, index, size = [], [], 0
    for char in text:
        index.append(size)
        if char in _COMPAT:
            piece = _COMPAT[char]
        elif "\uFB1D" <= char <= "\uFB4F":
            piece = unicodedata.normalize("NFD", char)
        else:
            piece = char
        piece = "".join(_LIGATURES.get(c, c) for c in piece)
        parts.append(piece)
        size += len(piece)
    index.append(size)
    return "".join(parts), index


def _clusters(text: str) -> list[str]:
    out: list[str] = []
    for char in text:
        if out and unicodedata.combining(char):
            out[-1] += char
        else:
            out.append(char)
    return out


def _nfc(text: str) -> tuple[str, list[int]]:
    if unicodedata.is_normalized("NFC", text):
        return text, list(range(len(text) + 1))
    # Segments that normalize on their own: clusters, joined where NFC acts across them (Hangul jamo).
    segments: list[str] = []
    for cluster in _clusters(text):
        if segments:
            last = segments[-1]
            joined = unicodedata.normalize("NFC", last + cluster)
            if joined != unicodedata.normalize("NFC", last) + unicodedata.normalize("NFC", cluster):
                segments[-1] = last + cluster
                continue
        segments.append(cluster)
    parts, index, size = [], [], 0
    for segment in segments:
        new = unicodedata.normalize("NFC", segment)
        # Inside a segment only the start and end are exact; inner boundaries are clamped in order.
        index.extend(size + min(i, len(new)) for i in range(len(segment)))
        parts.append(new)
        size += len(new)
    index.append(size)
    return "".join(parts), index


def _geresh(text: str) -> str:
    """An apostrophe (or right single quote) after a Hebrew letter as a geresh, unless it closes a quotation that a single
    quote opened ('שלום'), or is one of two written for gershayim (צה''ל), which stay as they are: one character for one."""
    chars, quoted = list(text), False
    for i, char in enumerate(text):
        if char not in "'\u2018\u2019":
            continue
        after = _AFTER_LETTER.search(text, 0, i) is not None
        letter_next = _STARTS_LETTER.match(text, i + 1) is not None
        if char == "\u2018" or not after:
            quoted = quoted or letter_next  # a quotation opens
            continue
        if "'" in text[i - 1:i] + text[i + 1:i + 2]:
            continue
        if quoted and not letter_next:
            quoted = False  # it closes the quotation
            continue
        chars[i] = "\u05F3"
    return "".join(chars)


def _signs(text: str) -> str:
    text = _geresh(text)
    text = _GERSHAYIM.sub("\\1\u05F4", text)
    return _MAQAF.sub("\\1\u05BE", text)


_SCORE_KEYS = ("letter_confidences", "letter_margins", "letter_blank_confidences")


def apply_to_document(doc, form: str) -> None:
    """Write every block, line and cell text of ``doc`` in ``form``, moving the offsets that point into it.

    Moved with the text: line words (and their per-letter scores), number boxes, bidi runs, note
    references and list label spans. Block labels and second readings of cells are written in the same
    form. ``as_read`` changes nothing and records nothing.
    """
    check(form)
    if form == AS_READ:
        return
    seen: set[int] = set()
    for block in [*doc.blocks, *(doc._plain_blocks or ())]:
        if id(block) in seen:
            continue
        seen.add(id(block))
        block.text, index = apply_with_map(block.text, form)
        if block.label:
            block.label = apply(block.label, form)
        if block.links:
            block.links = _move_spans(block.links, index)
        block.note_refs = _move_refs(block.note_refs, index)
        block.bidi_runs = _move_spans(block.bidi_runs, index)
        for line in block.lines or ():
            if id(line) not in seen:
                seen.add(id(line))
                _line(line, form)
        for row in block.cells or ():
            for cell in row:
                if id(cell) not in seen:
                    seen.add(id(cell))
                    _cell(cell, form)
    doc.options["text_form"] = form


def _line(line, form: str) -> None:
    if line.words and line._word_source is not None and line._word_source != line.text:
        line._align_words()  # carry pending scores to the current text first
    old = line.text
    line.text, index = apply_with_map(old, form)
    line.number_boxes = _move_boxes(line.number_boxes, old, line.text, index)
    if line.words:
        line.words = [_move_word(word, line.text, index, form) for word in line.words]
    if line._word_source is not None:
        line._word_source = line.text


def _cell(cell, form: str) -> None:
    old = cell.text
    cell.text, index = apply_with_map(old, form)
    cell.number_boxes = _move_boxes(cell.number_boxes, old, cell.text, index)
    cell.bidi_runs = _move_spans(cell.bidi_runs, index)
    if cell.links:
        cell.links = _move_spans(cell.links, index)
    cell.note_refs = _move_refs(cell.note_refs, index)
    cell.list_label_spans = _move_spans(cell.list_label_spans, index)
    if cell.readings:
        cell.readings = [{**r, "text": apply(r["text"], form)} if isinstance(r.get("text"), str) else r
                         for r in cell.readings]


def _moves(start, end, index: list[int]) -> bool:
    return type(start) is int and type(end) is int and 0 <= start <= end < len(index)


def _move_spans(spans, index: list[int]):
    if not spans:
        return spans
    moved = []
    for span in spans:
        start, end = span.get("start"), span.get("end")
        if not _moves(start, end, index):
            moved.append(span)
        elif index[start] < index[end]:
            moved.append({**span, "start": index[start], "end": index[end]})
    return moved


def _move_refs(refs, index: list[int]):
    if not refs:
        return refs
    return [{**ref, "offset": index[offset]} if type(offset := ref.get("offset")) is int and 0 <= offset < len(index)
            else ref for ref in refs]


def _move_boxes(boxes, old: str, new: str, index: list[int]):
    if not boxes:
        return boxes
    moved = []
    for item in boxes:
        start, end = item.get("start"), item.get("end")
        if _moves(start, end, index) and old[start:end] == item.get("text"):
            if index[start] < index[end]:
                moved.append({**item, "start": index[start], "end": index[end], "text": new[index[start]:index[end]]})
        else:
            moved.append(item)  # already stale: the record drops it as before
    return moved


def _move_word(word: dict, new: str, index: list[int], form: str) -> dict:
    start, end = word.get("start"), word.get("end")
    if not _moves(start, end, index):
        return word
    out = {**word, "start": index[start], "end": index[end], "text": new[index[start]:index[end]]}
    size = index[end] - index[start]
    for key in _SCORE_KEYS:
        values = word.get(key)
        if isinstance(values, list) and len(values) == end - start:
            out[key] = _move_scores(values, [index[i] - index[start] for i in range(start, end + 1)], size)
    if isinstance(word.get("alternative"), str):
        alternative = apply(word["alternative"], form)
        if alternative == out["text"]:
            del out["alternative"]
        else:
            out["alternative"] = alternative
    return out


def _move_scores(values: list, bounds: list[int], size: int) -> list:
    """Per-letter scores for the new letters: the lowest of the old letters each one came from."""
    if size == 0:
        return []
    new: list = [None] * size
    for i, value in enumerate(values):
        first, stop = bounds[i], bounds[i + 1]
        targets = range(first, stop) if first < stop else [min(max(first - 1, 0), size - 1)]
        for j in targets:
            new[j] = value if new[j] is None else min(new[j], value)
    for j in range(size):  # no gaps in a non-decreasing map, but stay safe
        if new[j] is None:
            new[j] = new[j - 1] if j else min(values)
    return new
