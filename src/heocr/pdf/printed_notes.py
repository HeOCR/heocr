"""Tie an entire sequence of raised calls to printed notes below a proved PDF rule."""

from collections import Counter, defaultdict
from dataclasses import replace
import re

from heocr.contract import Block, Document, time_up
from heocr.pdf.footnote_links import _Link, _on_line, _points_at
from heocr.pdf.footnote_zone import PrintedNotes, _text_layer

_LABEL = re.compile(r"([1-9][0-9]{0,2}) *(?=[א-ת])")
_CALL = re.compile(r"(?<=[א-ת][א-ת])\.?([1-9][0-9]{0,2})(?=$|[ ,.;:!?])")
_END = re.compile(r"[.!?][״\u201d'\")\]]*$")


def _notes(blocks: list[Block], proof: PrintedNotes, keys: dict[int, str]):
    """Split a shared block at each proved label, keeping continuation lines with their note."""
    notes = [b for b in blocks if b.role == "footnote"]
    if not notes or any(b.kind != "text" or b.source != "text_layer" or not b.lines or b.label or
                        b.text != "\n".join(line.text for line in b.lines) for b in notes):
        return None
    lines = [line for b in notes for line in b.lines]
    if [id(line) for line in lines] != [id(line) for line in proof.lines]:
        return None
    edge = max(line.bbox[2] for line in lines)
    labels = []
    result = {}
    last = None
    for block in notes:
        parts = []
        for line in block.lines:
            number = proof.starts.get(id(line))
            if number is not None:
                label = _LABEL.match(line.text)
                if (not label or label[1] != str(number) or edge - line.bbox[2] > 4
                        or (last is not None and not _END.search(last.text.rstrip()))):
                    return None
                labels.append(number)
                line = replace(line, text=line.text[label.end():])
            elif not labels or re.match(r"\s*[0-9*]", line.text):
                return None
            if number is not None or not parts:
                parts.append((keys[labels[-1]], []))
            parts[-1][1].append(line)
            last = line
        result[id(block)] = []
        for i, (key, pieces) in enumerate(parts):
            box = [fn(line.bbox[j] for line in pieces) for j, fn in enumerate((min, min, max, max))]
            result[id(block)].append(replace(block, note_id=key, text="\n".join(line.text for line in pieces),
                                             lines=pieces, bbox=box, flags=[*block.flags, "pdf_raised_note"],
                                             checks=None if i else block.checks, repairs=[] if i else block.repairs))
    return result if labels == list(keys) and _END.search(last.text.rstrip()) else None


def _confirmed(proof: PrintedNotes, links: list[_Link]) -> bool:
    """Any numeric links must agree in both directions, down to the actual glyph and label line."""
    if len(links) != 2 * len(proof.calls):
        return False
    starts = {proof.starts[id(line)]: line for line in proof.lines if id(line) in proof.starts}
    for number in proof.calls:
        pair = [link for link in links if link.label == str(number.value)]
        if len(pair) != 2:
            return False
        call, back = sorted(pair, key=lambda link: link.box[1])
        left, top, right, bottom = call.box
        if not (left - 1 <= (number.x0 + number.x1) / 2 <= right + 1 and top - 1 <= number.y <= bottom + 1
                and _on_line(back, starts[number.value]) and _points_at(call, back) and _points_at(back, call)):
            return False
    return True


def _page(blocks: list[Block], proof: PrintedNotes, links: list[_Link]):
    labels = list(proof.starts.values())
    if not labels or labels != list(range(labels[0], labels[0] + len(labels))):
        return None
    if Counter(n.value for n in proof.calls) != Counter(labels):
        return None
    if links and not _confirmed(proof, links):
        return None
    if any(b.note_refs or b.note_id or b.cells or b.bidi_runs or b.fields for b in blocks):
        return None
    keys = {n: f"pdf-{blocks[0].page + 1}-{n}" for n in labels}
    result = _notes(blocks, proof, keys)
    if not result:
        return None
    # A unique numeral in the body, inside the same line as the raised glyph.
    # In particular, never detach a digit from a year, a quantity or an exponent.
    body = [b for b in blocks if b.role == "body"]
    occurrences = Counter(m[0] for b in body for m in re.finditer(r"[0-9]+", b.text))
    if not links and any(occurrences[str(n)] != 1 for n in keys):
        return None
    calls = {n.value: n for n in proof.calls}
    found = []
    for block in body:
        if not _text_layer(block):
            continue
        lines, refs = [], []
        offset = 0
        for line in block.lines:
            start = 0
            text = ""
            x0, y0, x1, y1 = line.bbox
            for match in _CALL.finditer(line.text):
                n = calls.get(int(match[1]))
                if n is None:
                    continue
                # A bare digit at the end of a line can also be a detached label.
                if not links and match.end() == len(line.text) and not match[0].startswith("."):
                    return None
                if re.search(r"(?:^|\s)(?:[מק]מ|סמ|(?:קילו|סנטי|מילי)?מטר)$", line.text[:match.start()]):
                    return None
                if not (x0 - 1 <= n.x0 <= n.x1 <= x1 + 1 and y0 - 1 <= n.y <= y1):
                    continue
                if re.findall(r"[0-9]+", line.text).count(match[1]) != 1:
                    return None
                text += line.text[start:match.start(1)]
                refs.append({"kind": "footnote", "id": keys[n.value], "offset": offset + len(text)})
                found.append(n.value)
                start = match.end()
            text += line.text[start:]
            lines.append(replace(line, text=text) if start else line)
            offset += len(text) + 1
        if refs:
            result[id(block)] = [replace(block, lines=lines, text="\n".join(line.text for line in lines),
                                         note_refs=refs, flags=[*block.flags, "pdf_raised_note"])]
    return result if found == labels else None


def attach(doc: Document, evidence: dict[int, PrintedNotes], links: dict[int, list[_Link]]) -> None:
    grouped = defaultdict(list)
    for b in doc.blocks:
        if b.page in evidence and b.page in links:
            grouped[b.page].append(b)
    changes = {}
    for page, blocks in grouped.items():
        if time_up(doc):
            break
        changes.update(_page(blocks, evidence[page], links[page]) or {})
    if changes:
        if doc._plain_blocks is None:
            doc._plain_blocks = tuple(doc.blocks)
        doc.blocks[:] = [part for b in doc.blocks for part in changes.get(id(b), [b])]
