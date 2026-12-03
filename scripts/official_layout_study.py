"""Run a document-disjoint official-print development study against PYTHONPATH."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path

from magazine_study import character_errors, geometry_score, record_lines


CONTROLS = frozenset(("ordinary", "table", "mixed-table"))


def score_reference(reference, text, records):
    quality = reference.get("text_quality", ())
    order_scored = "unreliable_left_note_order" not in quality
    character_scored = order_scored and "ocr_text_layer" not in quality
    errors = character_errors("\n".join(b["text"] for b in reference["blocks"]), text) if character_scored else (0, 0, 0)
    order = geometry_score(reference, records, 1)[0] if order_scored else (0, 0, 0)
    return {
        "edits": errors[0], "bag_edits": errors[1], "characters": errors[2],
        "character_scored": character_scored, "order_scored": order_scored,
        "adjacent_correct": order[0], "adjacent_seen": order[1], "adjacent_total": order[2],
    }


def run_one(case):
    import heocr
    from PIL import ImageFilter
    import pypdfium2 as pdfium

    source, reference, dpi, light_scan, retain_text = case
    pdf = pdfium.PdfDocument(source)
    page = pdf[reference["page"] - 1]
    if any(abs(a - b) > .08 for a, b in zip(page.get_size(), reference["size"], strict=True)):
        raise ValueError(f"Page size no longer matches the reference for {reference['id']}")
    image = page.render(scale=dpi / 72).to_pil().convert("L")
    page.close()
    pdf.close()
    if light_scan:
        image = image.filter(ImageFilter.GaussianBlur(.38 * dpi / 150))
        image = image.point(lambda value: 12 + round(value * .94))

    png = BytesIO()
    image.save(png, "PNG", dpi=(dpi, dpi), compress_level=1)
    document = heocr.extract(png.getvalue())
    if (not document.pages or "ocr_failed" in document.pages[0].flags
            or document.components.get("tesseract:lang") != "heocr_modern_measured"):
        raise RuntimeError("A page did not run with the pinned default modern model")
    records = list(record_lines(document))
    text = document.text
    result = {
        "id": [reference["id"], dpi, light_scan], "kind": reference["kind"],
        **score_reference(reference, text, records),
        "flags": document.pages[0].flags,
        "record_sha256": hashlib.sha256(json.dumps(document.to_dict(), sort_keys=True).encode()).hexdigest(),
        "plain_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    if retain_text:
        result["text"] = text
        result["lines"] = records
    return result


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups["all"].append(row)
        groups[row["kind"]].append(row)
        groups["controls" if row["kind"] in CONTROLS else "layout"].append(row)
    print("kind\trasters\torder rasters\tcharacter rasters\tordered CER\tbag CER\tadjacent pairs")
    for kind, group in groups.items():
        def sum_of(key):
            return sum(row[key] for row in group)

        def rate(n, d):
            return f"{n / d:.2%}" if d else "—"

        character_scored = sum(row.get("character_scored", True) for row in group)
        order_scored = sum(row.get("order_scored", True) for row in group)
        print(f"{kind}\t{len(group)}\t{order_scored}\t{character_scored}\t{rate(sum_of('edits'),sum_of('characters'))}"
              f"\t{rate(sum_of('bag_edits'),sum_of('characters'))}"
              f"\t{rate(sum_of('adjacent_correct'),sum_of('adjacent_total'))}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary", type=Path)
    p.add_argument("--compare", nargs=2, type=Path)
    p.add_argument("--controls-only", action="store_true")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--truth", type=Path)
    p.add_argument("--pdfs", type=Path)
    p.add_argument("--split", choices=("open", "closed"))
    p.add_argument("--jobs", "--workers", choices=range(1, 17), type=int, default=1)
    p.add_argument("--dpi", choices=(150, 300), type=int, action="append")
    p.add_argument("--digital-only", action="store_true")
    p.add_argument("--keep-open-text", action="store_true")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    if a.summary:
        summarize(json.loads(line) for line in a.summary.read_text().splitlines())
        return
    if a.compare:
        before, after = [[json.loads(line) for line in file.read_text().splitlines()] for file in a.compare]
        if [case["id"] for case in before] != [case["id"] for case in after]:
            p.error("The compared results do not contain the same cases in the same order.")
        for field in ("record_sha256", "plain_sha256"):
            for kind in ("ordinary", "table", "mixed-table"):
                exact = [a[field] == b[field] for a, b in zip(before, after, strict=True) if a["kind"] == kind]
                if exact:
                    print(f"{field}: {sum(exact)}/{len(exact)} {kind} rasters unchanged")
        return
    if not (a.manifest and a.truth and a.pdfs and a.split):
        p.error("--manifest, --truth, --pdfs and --split are required")
    if a.keep_open_text and a.split == "closed":
        p.error("Closed OCR results must not be retained as text")
    sources = {d["id"]: d for d in json.loads(a.manifest.read_text())["documents"] if d["split"] == a.split}
    refs = [r for r in json.loads(a.truth.read_text())["pages"]
            if r["document"] in sources and (not a.controls_only or r["kind"] in CONTROLS)]
    if any(ref["reading_order"] != [block["id"] for block in ref["blocks"]] for ref in refs):
        p.error("Reference blocks must follow the documented reading order")
    paths = {}
    for ref in refs[:a.limit]:
        doc = sources[ref["document"]]
        if doc["id"] not in paths:
            path = a.pdfs / (doc["id"] + ".pdf")
            if hashlib.sha256(path.read_bytes()).hexdigest() != doc["sha256"]:
                p.error(f"{doc['id']} PDF differs from the screened manifest")
            paths[doc["id"]] = path
    cases = [(paths[ref["document"]], ref, dpi, scan, a.keep_open_text)
             for ref in refs[:a.limit]
             for dpi in (a.dpi or (150, 300))
             for scan in ((False,) if a.digital_only else (False, True))]
    if not cases:
        p.error("No selected references")
    if a.jobs == 1:
        for case in cases:
            print(json.dumps(run_one(case), ensure_ascii=False), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            for outcome in pool.map(run_one, cases):
                print(json.dumps(outcome, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
