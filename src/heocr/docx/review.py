"""Show existing scan warnings in Word without writing any extra text."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from heocr.contract import Block

DEFAULT_CELL_WARNINGS = frozenset({"table_cell_figures_differ"})
CELL_WARNINGS = DEFAULT_CELL_WARNINGS | frozenset({
    "number_disagreement", "number_readers_differ", "ocr_empty_with_ink",
    "table_cell_garbled",
    "table_cell_sign_unconfirmed", "table_cell_unconfirmed",
})

# The same units as the line reader's number_reading. Do not import the OCR
# runtime just to export a document. A date or amount is a single unit.
_FIGURE = re.compile(r"\d(?:[\d.,:/]*\d)?")


def disputed(blocks: list[Block], body: list[Block]) -> frozenset[str]:
    """Only a number traceable to one spot before and after paragraph joining.

    The joined paragraph may span pages and carries only its first block's
    checks. Read the evidence on the original blocks, never on the copies.
    """
    candidates = set()
    for b in blocks:
        if b.source != "ocr" or b.kind != "text" or b.role != "body" or "number_readers_differ" not in b.flags:
            continue
        kept_numbers = set()
        for entry in (b.checks or {}).get("number_readings") or ():
            if not isinstance(entry, dict) or entry.get("second_model") != "crnn" or not isinstance(entry.get("used"), bool):
                continue
            kept = entry.get("second" if entry["used"] else "first")
            if isinstance(kept, str):
                kept_numbers.update(kept.split())
        candidates.update(kept_numbers.intersection(_FIGURE.findall(b.text)))
    if not candidates:
        return frozenset()

    def unique(items: list[Block]) -> set[str]:
        seen, eligible = set(), set()
        for b in items:
            if b.source != "ocr" or b.kind != "text" or b.role != "body":
                continue
            for m in _FIGURE.finditer(b.text):
                value = m[0]
                if value not in candidates:
                    continue
                # Check the whole paragraph before it splits into script runs.
                # A piece of an identifier or URL can look isolated in a run.
                left = b.text[m.start() - 1] if m.start() else " "
                right = b.text[m.end()] if m.end() < len(b.text) else " "
                if value in seen:
                    eligible.discard(value)
                elif (left.isspace() or left in "([") and (right.isspace() or right in ".,:;!?%)]"):
                    eligible.add(value)
                seen.add(value)
        return eligible

    return frozenset(unique(blocks) & unique(body))


def pieces(text: str, review: frozenset[str]) -> Iterator[tuple[str, bool]]:
    """Split within an already directed run. Never infer direction from bare digits."""
    start = 0
    if review:
        for match in _FIGURE.finditer(text):
            if match[0] not in review:
                continue
            if start < match.start():
                yield text[start:match.start()], False
            yield match[0], True
            start = match.end()
    if start < len(text):
        yield text[start:], False
