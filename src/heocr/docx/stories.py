"""Additional Word stories and their relationships in the DOCX package."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from heocr.contract import Block, Document


@dataclass
class Stories:
    xml: dict[str, str] = field(default_factory=dict)
    relationships: list[str] = field(default_factory=list)
    overrides: list[str] = field(default_factory=list)
    placed: set[int] = field(default_factory=set)

    def add(self, kind: str, content: str) -> str:
        index = len(self.xml) + 1
        rid = f"rId{index + 2}"  # styles and settings have the first two
        name = "footnotes.xml" if kind == "footnotes" else f"{kind}{index}.xml"
        self.xml["word/" + name] = content
        self.relationships.append(
            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/{kind}" Target="{name}"/>'
        )
        self.overrides.append(
            f'<Override PartName="/word/{name}" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.{kind}+xml"/>'
        )
        return rid


@dataclass
class Margins:
    header: list[Block] = field(default_factory=list)
    footer: list[Block] = field(default_factory=list)
    number: int | None = None
    number_role: str | None = None


def margins(doc: Document, body: list[Block]) -> dict[int, Margins]:
    """Only page-bound text goes to the margins. Never infer a page by proximity."""
    pages = {b.page for b in body if b.page is not None and (b.text or b.cells or b.label)}
    out: dict[int, Margins] = defaultdict(Margins)
    for block in doc.blocks:
        if (block.role in ("header", "footer") and block.page in pages and block.kind != "figure"
                and (block.text or block.label or block.cells) and not block.note_id):
            getattr(out[block.page], block.role).append(block)

    # A number alone could be a year or an identifier. Require one numeric
    # line per page on the same side and an uninterrupted printed sequence.
    order = sorted(pages)
    if len(order) >= 2 and order[-1] - order[0] == len(order) - 1 and pages == out.keys():
        candidates = []
        for role in ("header", "footer"):
            values = []
            for page in order:
                labels = [line for b in getattr(out[page], role) if not b.label
                          for line in b.text.split("\n") if re.fullmatch(r"[1-9][0-9]{0,4}", line)]
                if len(labels) != 1:
                    break
                values.append(int(labels[0]))
            if len(values) == len(order) and all(v == values[0] + i for i, v in enumerate(values)):
                candidates.append((role, values))
        if len(candidates) == 1:
            role, values = candidates[0]
            for page, value in zip(order, values):
                out[page].number = value
                out[page].number_role = role
    return dict(out)


@dataclass
class Note:
    number: int  # package key, independent of the displayed mark
    blocks: list[Block]
    mark: str = ""  # empty for automatic Word numbering


def linked_notes(doc: Document, body: list[Block]) -> dict[str, Note]:
    """One explicit call and one contiguous note per key. Never match printed digits."""
    calls = defaultdict(list)
    for b in body:
        if b.kind == "figure":
            continue
        owners = [c for row in b.cells for c in row if "merged_above" not in c.flags] if b.cells else [b]
        for owner in owners:
            for ref in owner.note_refs or ():
                if ref.get("kind") == "footnote" and ref.get("id"):
                    calls[ref["id"]].append((owner, ref["offset"]))

    groups = defaultdict(list)
    ambiguous = set()
    last = None
    for b in doc.blocks:
        key = b.note_id if b.role == "footnote" else None
        if key:
            if key != last and key in groups:
                ambiguous.add(key)
            if b.kind != "figure" and (b.text or b.label or b.cells):
                groups[key].append(b)
        last = key

    notes = {}
    # Native DOCX keys can start at zero or have gaps. Preserve valid positive
    # ones, and give non-numeric IDs a fresh key clear of the separator stories.
    reserved = {int(k) for k in calls if re.fullmatch("[1-9][0-9]{0,8}", k)}
    spare = 1
    for key, refs in calls.items():
        if len(refs) != 1 or key in ambiguous or not groups.get(key):
            continue
        owner, offset = refs[0]
        if not 0 <= offset <= len(owner.text):
            continue
        blocks = groups[key]
        first = blocks[0]
        mark = ""
        if m := re.fullmatch(r"pdf-[0-9]+-([0-9]+|[*]+|[ivxlc]+)", key):
            mark = m[1]
        elif re.fullmatch(r"\*+|[0-9]+", first.label or ""):
            mark = first.label
        elif m := re.match(r"\*+", first.text.lstrip()):
            mark = m[0]
        elif m := re.match(r"\*+", owner.text[offset:]):
            mark = m[0]
        elif re.fullmatch(r"\*+", key):
            mark = key
        if re.fullmatch("[1-9][0-9]{0,8}", key):
            number = int(key)
        else:
            while spare in reserved:
                spare += 1
            number = spare
            spare += 1
        notes[key] = Note(number, blocks, mark)
    return {key: notes[key] for key in groups if key in notes}
