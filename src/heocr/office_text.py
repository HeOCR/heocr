"""Utilities for preserving logical text offsets while assembling Office records."""

from dataclasses import dataclass, field
from typing import Iterable

from heocr import repairs
from heocr.contract import BidiRun, Block, ListLabelSpan, NoteReference


@dataclass
class OfficeText:
    parts: list[str] = field(default_factory=list)
    length: int = 0
    bidi_runs: list[BidiRun] = field(default_factory=list)
    note_refs: list[NoteReference] = field(default_factory=list)
    list_label_spans: list[ListLabelSpan] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "".join(self.parts)

    def append(
        self, text: str, runs: Iterable[BidiRun] = (), refs: Iterable[NoteReference] = (),
        *, list_label_spans: Iterable[ListLabelSpan] = (),
    ) -> None:
        self.parts.append(text)
        self.bidi_runs.extend({**run, "start": run["start"] + self.length, "end": run["end"] + self.length} for run in runs)
        self.note_refs.extend({**ref, "offset": ref["offset"] + self.length} for ref in refs)
        self.list_label_spans.extend(
            {"start": span["start"] + self.length, "end": span["end"] + self.length} for span in list_label_spans
        )
        self.length += len(text)

    def append_paragraph(self, block: Block) -> None:
        if self.parts:
            self.append("\n")
        if block.label:
            start = self.length
            self.append(block.label + ("" if "label_suffix_nothing" in block.flags else " "))
            self.list_label_spans.append({"start": start, "end": self.length})
        self.append(block.text, block.bidi_runs or (), block.note_refs or ())

    def remove_direction_marks(self) -> list[dict]:
        original = self.text
        text, changes = repairs.direction_marks(original)
        if not changes:
            return []
        positions = {offset for run in self.bidi_runs for offset in (run["start"], run["end"])}
        positions.update(ref["offset"] for ref in self.note_refs)
        positions.update(pos for span in self.list_label_spans for pos in (span["start"], span["end"]))
        marks = [chr(int(label[2:], 16)) for label, _ in changes]
        offsets = {}
        previous = removed = 0
        for pos in sorted(positions):
            removed += sum(original.count(mark, previous, pos) for mark in marks)
            offsets[pos] = pos - removed
            previous = pos
        self.bidi_runs = [
            {**run, "start": offsets[run["start"]], "end": offsets[run["end"]]}
            for run in self.bidi_runs if offsets[run["start"]] < offsets[run["end"]]
        ]
        self.note_refs = [{**ref, "offset": offsets[ref["offset"]]} for ref in self.note_refs]
        self.list_label_spans = [
            {"start": offsets[span["start"]], "end": offsets[span["end"]]}
            for span in self.list_label_spans if offsets[span["start"]] < offsets[span["end"]]
        ]
        self.parts = [text]
        self.length = len(text)
        return repairs.record(repairs.DIRECTION_MARKS, changes)
