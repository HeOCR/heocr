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
        name = f"{kind}{index}.xml"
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
