"""Compare four OCR arms given identical official-layout raster inputs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


ARMS = ("Main", "Branch", "Plain HeOCR", "Rivok Full")


def page_kind(row):
    kind = row["kind"]
    if kind.startswith("columns"):
        return "Two columns"
    if kind.endswith("-notes"):
        return "Margin notes"
    if kind == "mixed-table":
        return "Prose with table"
    if kind == "table":
        return "Table"
    if kind == "ordinary":
        return "Cover / contents" if row["id"][0].endswith(":1") else "One column"
    return kind


def load(path):
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        case = tuple(row["id"])
        if case in rows:
            raise ValueError(f"{path}: duplicate case {case}")
        rows[case] = row
    return rows


def paired(paths):
    inputs = [load(path) for path in paths]
    if not inputs[0] or any(set(arm) != set(inputs[0]) for arm in inputs[1:]):
        raise ValueError("All arms must cover the same nonempty set of raster cases")
    for case in sorted(inputs[0]):
        rows = tuple(arm[case] for arm in inputs)
        for field in ("raster_sha256", "kind", "media", "characters", "adjacent_total"):
            if len({r[field] for r in rows}) != 1:
                raise ValueError(f"{case}: arms disagree on {field}")
        yield rows


def table(cases):
    groups = defaultdict(list)
    for rows in cases:
        main = rows[0]
        groups[main["media"], "All"].append(rows)
        groups[main["media"], page_kind(main)].append(rows)
        if main["media"] != "digital":
            groups["All scans", "All"].append(rows)
    print("| Medium | Page kind | Pages | Renders | " + " | ".join(ARMS) + " |")
    print("|---|---|---:|---:|" + "---:|" * len(ARMS))
    for (media, kind), rows in sorted(groups.items()):
        scores = []
        for arm in zip(*rows, strict=True):
            total = sum(r["characters"] for r in arm)
            pairs = sum(r["adjacent_total"] for r in arm)
            cer = sum(r["edits"] for r in arm) / total if total else 0
            bag = sum(r["bag_edits"] for r in arm) / total if total else 0
            adj = f'{sum(r["adjacent_correct"] for r in arm) / pairs:.1%}' if pairs else "—"
            scores.append(f"{cer:.2%} / {bag:.2%} / {adj}")
        pages = len({r[0]["id"][0] for r in rows})
        print(f"| {media} | {kind} | {pages} | {len(rows)} | " + " | ".join(scores) + " |")


def audit(cases):
    print("page\tdpi\tlight filter\tmedium\tkind\tordered edit delta\tunordered edit delta"
          "\tadjacent delta\tmain text relation\tadjacent delta vs main\tbranch flags")
    for main, branch, plain, _ in cases:
        edits = branch["edits"] - plain["edits"]
        adj = branch["adjacent_correct"] - plain["adjacent_correct"]
        if edits <= 0 and adj >= 0:
            continue
        bag = branch["bag_edits"] - plain["bag_edits"]
        relation = ("identical" if branch["plain_sha256"] == main["plain_sha256"]
                    else "fewer edits" if branch["edits"] < main["edits"]
                    else "more edits" if branch["edits"] > main["edits"] else "equal edits")
        main_adj = branch["adjacent_correct"] - main["adjacent_correct"]
        print("\t".join(map(str, [*branch["id"], branch["media"], branch["kind"],
                                  edits, bag, adj, relation, main_adj, ", ".join(branch["flags"])])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs=4, metavar="RUN", help="Main, branch, plain HeOCR, Rivok Full")
    parser.add_argument("--audit", action="store_true", help="List each ordered-edit or adjacency regression")
    args = parser.parse_args()
    (audit if args.audit else table)(paired(args.runs))


if __name__ == "__main__":
    main()
