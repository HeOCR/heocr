"""Summarize one or both DEV halves from per-page route observations."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from score import KINDS

MODERN = "modern-documents"
CHOICES = (*KINDS, "unavailable")


def summarize(rows):
    if not rows:
        raise ValueError("no page observations")
    page_ids = set()
    doc_halves = {}
    matrix = {kind: dict.fromkeys(CHOICES, 0) for kind in KINDS}
    revised = {kind: dict.fromkeys(CHOICES, 0) for kind in KINDS}
    counts = Counter()
    switched = set()
    revised_switched = set()
    seconds = []
    for row in rows:
        ident = row["id"]
        if ident in page_ids:
            raise ValueError("page IDs must be unique")
        page_ids.add(ident)
        half, doc, kind = row["half"], row["doc"], row["kind"]
        if half not in ("A", "B") or doc_halves.setdefault(doc, half) != half:
            raise ValueError("a physical document must belong to one half")
        chosen = row["route"]["domain"] if row["healthy"] else "unavailable"
        candidate = row["candidate"] if row["healthy"] else "unavailable"
        matrix[kind][chosen] += 1
        revised[kind][candidate] += 1
        counts[row["source"]] += 1
        if kind == MODERN:
            if chosen in KINDS and chosen != MODERN:
                switched.add(doc)
            if candidate in KINDS and candidate != MODERN:
                revised_switched.add(doc)
        if "seconds" in row:
            seconds.append(row["seconds"])
    return {
        "pages": len(page_ids),
        "documents": len(doc_halves),
        "source_counts": counts,
        "baseline": matrix,
        "candidate": revised,
        "ordinary_documents_switched": [len(switched), len(revised_switched)],
        "baseline_wall_seconds_per_page_median": median(seconds) if seconds else None,
        "baseline_wall_seconds_per_page_sum": sum(seconds),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()
    data = []
    for path in args.inputs:
        with path.open(encoding="utf-8") as stream:
            data.extend(json.loads(line) for line in stream if line.strip())
    print(json.dumps(summarize(data), indent=2))


if __name__ == "__main__":
    main()
