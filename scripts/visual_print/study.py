"""Run the frozen pixel router on one DEV half, without reading OCR text."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from heocr.ocr import print_kind
from imagined import adversarial
from prepare import open_page


def visualize_decisions(rows, predict):
    by_document = defaultdict(list)
    ids = set()
    for row in rows:
        if row["kind"] not in (*print_kind.KINDS, "modern-literature") or row["id"] in ids:
            raise ValueError("unexpected print kind or duplicate study page")
        ids.add(row["id"])
        by_document[row["doc"]].append(row)
    decisions = []
    for doc, pages in sorted(by_document.items()):
        pages.sort(key=lambda row: (row.get("archive_leaf", row.get("pdf_page", 0)), row["id"]))
        kinds = {row["kind"] for row in pages}
        if len(kinds) != 1:
            raise ValueError("a study document must have one source kind")
        expected = kinds.pop()
        started = perf_counter()
        available = []
        for row in pages:
            path = Path(row["path"])
            if not path.is_file():
                continue
            with path.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != row["source_sha256"]:
                    continue
            available.append(path)
        choice, reason, strips, votes = "unavailable", "input_not_available", [], {}
        if len(available) == len(pages):
            try:
                images = (open_page(available[i], pages[i]["source"]) for i in print_kind.page_indexes(len(pages)))
                choice, reason, strips, votes = print_kind.decide(images, predict)
            except (ImportError, OSError, ValueError):
                reason = "decode_or_inference_failed"
        decisions.append({"doc": doc, "expected": expected, "choice": choice, "reason": reason,
                          "pages": [row["id"] for row in pages], "strips": strips, "votes": votes,
                          "seconds": perf_counter()-started})
    return decisions


def summarize(decisions):
    matrix = defaultdict(Counter)
    for result in decisions:
        matrix[result["expected"]][result["choice"]] += 1
    modern = matrix["modern-documents"]
    return {
        "documents": len(decisions),
        "pages": sum(len(result["pages"]) for result in decisions),
        "document_choice": matrix,
        "ordinary_switched": modern["old-print"] + modern["pointed"],
        "ordinary_unavailable": modern["unavailable"],
        "pointed_found": matrix["pointed"]["pointed"],
        "old_print_found": matrix["old-print"]["old-print"],
        "median_route_seconds": median(result["seconds"] for result in decisions) if decisions else None,
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--classifier",type=Path,required=True)
    p.add_argument("--sha256",required=True)
    p.add_argument("--inputs",type=Path)
    p.add_argument("--half",choices=("A","B"))
    p.add_argument("--fonts",type=Path,help="run 30 invented mixed-print checks from these pinned fonts")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    predict=print_kind.predictor(args.classifier,args.sha256)
    output={"classifier_sha256":args.sha256}
    if args.inputs:
        rows=[json.loads(l) for l in args.inputs.open() if l.strip()]
        if not args.half or {r["half"] for r in rows}!={args.half}:
            p.error("study input must contain only the named half")
        decisions=visualize_decisions(rows,predict)
        output.update(half=args.half,summary=summarize(decisions),decisions=decisions)
    if args.fonts:
        cases=[]
        for label,image in adversarial(args.fonts):
            choice,reason,strips,_=print_kind.decide([image],predict)
            cases.append({"case":label,"choice":choice,"reason":reason,"strips":strips})
        output["mixed_cases"]={"total":len(cases),"switched":sum(row["choice"]!="modern-documents" for row in cases),
                               "cases":cases}
    args.output.write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps({key:value for key,value in output.items() if key!="decisions"},indent=2))


if __name__=="__main__":
    main()
