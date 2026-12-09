"""Record the visible saved result of native Word pagination fields."""

from dataclasses import dataclass, field

from heocr.contract import CachedField


@dataclass
class _Field:
    instruction: str = ""
    result: list[str] = field(default_factory=list)
    separated: bool = False
    ambiguous: bool = False


def cached_fields(events: list[tuple[str, str]]) -> list[CachedField]:
    """Accept complete, unnested fields whose result was emitted by the reader."""
    found: list[CachedField] = []
    active: list[_Field] = []
    for event, text in events:
        if event == "begin":
            if active:
                active[-1].ambiguous = True
            active.append(_Field(ambiguous=bool(active)))
        elif active:
            current = active[-1]
            if event == "instruction" and not current.separated:
                current.instruction += text
            elif event == "separate":
                current.ambiguous |= current.separated
                current.separated = True
            elif event == "text" and current.separated:
                current.result.append(text)
            elif event == "end":
                active.pop()
                words = current.instruction.split(maxsplit=1)
                kind = words[0].upper() if words else ""
                if current.separated and not current.ambiguous and kind in ("PAGE", "NUMPAGES"):
                    value = "".join(current.result)
                    if value.strip():
                        found.append({"kind": kind, "value": value})
    return found
