"""Run the magazine development comparison against the HeOCR on PYTHONPATH.

Requires RapidFuzz for character edits and Tesseract with the HeOCR default
model installed. Images are generated in memory. JSONL is written to stdout
and can be summarized by case family with --summary.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import sys
import unicodedata
from unittest.mock import patch

sys.path.append(str(Path(__file__).resolve().parents[1] / "tests" / "synth"))
from magazine import SPLITS, add_font_args, page, variants


def chars(text):
    # A line break and a space separate words equivalently. Preserve punctuation
    # and bullet errors, but ignore Unicode bidi controls added by OCR.
    return " ".join("".join(c for c in text if unicodedata.category(c) != "Cf").split())


def character_errors(reference, output):
    from rapidfuzz.distance import Levenshtein

    expected, actual = chars(reference), chars(output)
    a, b = Counter(expected), Counter(actual)
    # Minimum edits when characters can be freely reordered; replacements cost
    # one, as in Levenshtein. This is a bag-of-characters error, not ordinary CER.
    return [Levenshtein.distance(expected, actual),
            max(sum((a - b).values()), sum((b - a).values())), len(expected)]


def geometry_score(gold, readings, scale):
    """Count adjacent reference lines placed in order and seen at all.

    Multiple gold lines covered by the same OCR line are tied. An absent
    reference line cannot earn an ordered adjacency. This avoids giving a
    higher score just because a bad reader lost difficult lines.
    """
    hits = defaultdict(list)
    for rank, (box, _) in enumerate(readings):
        if not box:
            continue
        x0, y0, x1, y1 = (v * scale for v in box)
        for block in gold["blocks"]:
            l, t, r, b = block["bbox"]
            ox, oy = min(x1, r) - max(x0, l), min(y1, b) - max(y0, t)
            if ox > .38 * min(r - l, x1 - x0) and oy > .42 * min(b - t, y1 - y0):
                hits[block["id"]].append(rank)
    pairs = list(zip(gold["reading_order"], gold["reading_order"][1:]))
    good = sum(bool(hits[a] and hits[b] and max(hits[a]) < min(hits[b])) for a, b in pairs)
    seen = sum(bool(hits[a] and hits[b]) for a, b in pairs)
    return [good, seen, len(pairs)], hits


def record_lines(doc):
    for block in doc.blocks:
        if block.kind == "table":
            for row in block.cells:
                for cell in row:
                    if cell.text:
                        yield cell.bbox, cell.text
        elif block.lines and len(block.lines) == len(block.text.split("\n")):
            yield from ((line.bbox, text) for line, text in zip(block.lines, block.text.split("\n")))
        elif block.text:
            yield block.bbox, block.text


def run_one(case):
    import heocr
    from heocr.ocr.tesseract import Tesseract
    from heocr.pdf import reader

    split, index, dpi, scan, fonts, ablate, whole_page = case
    image, gold = page(index, fonts, dpi, scan, ordinary=split == "ordinary")
    stream = io.BytesIO()
    image.save(stream, format="PNG", dpi=(dpi, dpi), compress_level=1)
    recognition = []
    table_input = []
    tess_read = Tesseract._in_reading_order
    find_rows = reader.table_rows

    def trace_tess(engine, result, psm, raster=None, markup=()):
        if (psm == 3 and raster and raster.width >= image.width * .95 and raster.height >= image.height * .95):
            recognition.append((image.width / raster.width, [(line.bbox[:], line.text) for line in result.lines]))
        return tess_read(engine, result, psm, raster, markup)

    def trace_rows(lines, scale, rtl, **options):
        found = [] if ablate else find_rows(lines, scale, rtl, **options)
        table_input.append((dpi / (72 * scale), [(line.bbox[:], line.text) for line in lines], len(found)))
        return found

    with patch.object(Tesseract, "_in_reading_order", trace_tess), patch.object(reader, "table_rows", trace_rows):
        doc = heocr.extract(stream.getvalue(), **({"ocr_photo_pieces": False} if whole_page else {}))
    if not doc.pages or any(flag == "ocr_failed" for flag in doc.pages[0].flags):
        raise RuntimeError(f"OCR failed for {split} {index} {dpi}: {doc.unread}")
    if doc.components.get("tesseract:lang") != "heocr_modern_measured":
        raise RuntimeError("Install the pinned HeOCR default model before running the study")

    reference = "\n".join(block["text"] for block in gold["blocks"])
    final = list(record_lines(doc))
    order, hits = geometry_score(gold, final, dpi / 72)
    # A whole-page attempt is not a trace of the piece route if the latter won.
    raw_scale, raw = recognition[0] if recognition else (1, [])
    row_scale, row_lines, tables = table_input[0] if table_input else (1, [], 0)
    joined = doc.text
    doc._join_paragraphs = False
    unjoined = doc.text
    doc._join_paragraphs = True
    bucket = defaultdict(Counter)
    for block in gold["blocks"]:
        ranks = hits[block["id"]]
        group = bucket[block["kind"]]
        group["total"] += 1
        group["present"] += bool(ranks)
        candidates = [final[i][1] for i in ranks]
        if block["kind"] == "box":
            edits, _, size = character_errors(block["text"], " ".join(candidates))
            group["character_errors"] += edits
            group["reference_characters"] += size
        if block["kind"] == "bullet":
            group["spurious"] += any("₪" in s or "@" in s for s in candidates)
            group["marked"] += any(any(mark in s for mark in "■●•") for s in candidates)
            group["no_marker"] += bool(candidates) and not any(
                any(mark in s for mark in "■●•₪@") for s in candidates)
            marker = block["text"][0]
            bucket[marker]["total"] += 1
            bucket[marker]["spurious"] += any("₪" in s or "@" in s for s in candidates)
            bucket[marker]["normalized"] += any(chars(s).startswith("•") for s in candidates)
    return {
        "id": [index, dpi, scan], "family": gold["family"],
        "engine": doc.components, "flags": doc.pages[0].flags,
        "whole_page_trace": bool(recognition and table_input),
        "reverse_type_lines": doc.pages[0].signals.get("ocr_reverse_type_lines", 0),
        "caption_blocks": sum("ocr_picture_caption" in block.flags for block in doc.blocks),
        "errors": {name: character_errors(reference, output) for name, output in (
            ("tesseract", "\n".join(t for _, t in raw)), ("table_input", "\n".join(t for _, t in row_lines)),
            ("unjoined", unjoined), ("plain", joined))},
        "order": {"tesseract": geometry_score(gold, raw, raw_scale)[0],
                  "table_input": geometry_score(gold, row_lines, row_scale)[0], "record": order},
        "paragraph_char_changes": chars(joined) != chars(unjoined),
        "paragraph_spacing_changes": joined != unjoined,
        "unruled": tables, "ruled": "ocr_tables" in doc.pages[0].flags,
        "kinds": bucket,
        "record_sha256": hashlib.sha256(json.dumps(doc.to_dict(), sort_keys=True).encode()).hexdigest(),
        "plain_sha256": hashlib.sha256(joined.encode()).hexdigest(),
    }


def summarize(rows):
    by_family = defaultdict(list)
    for row in rows:
        by_family[row["family"]].append(row)
        by_family["all"].append(row)
    for family, group in sorted(by_family.items()):
        def sum_stage(section, stage):
            eligible = group
            if stage == "tesseract":
                eligible = [row for row in group if row["whole_page_trace"] and "ocr_photo_pieces" not in row["flags"]]
            return [sum(values) for values in zip(*(row[section][stage] for row in eligible))]

        errors = {name: sum_stage("errors", name) for name in group[0]["errors"]}
        order = {name: sum_stage("order", name) for name in group[0]["order"]}
        kinds = defaultdict(Counter)
        for row in group:
            for kind, counts in row["kinds"].items():
                kinds[kind].update(counts)
        print(json.dumps({"family": family, "cases": len(group), "errors": errors, "order": order,
                          "unruled": sum(bool(row["unruled"]) for row in group),
                          "ruled": sum(row["ruled"] for row in group), "kinds": kinds,
                          "reverse_type_lines": sum(row.get("reverse_type_lines", 0) for row in group),
                          "caption_blocks": sum(row.get("caption_blocks", 0) for row in group),
                          "paragraph_char_changes": sum(row["paragraph_char_changes"] for row in group),
                          "paragraph_spacing_changes": sum(row["paragraph_spacing_changes"] for row in group)},
                         ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=argparse.FileType())
    parser.add_argument("--compare", nargs=2, type=argparse.FileType(), metavar=("BEFORE", "AFTER"))
    known, _ = parser.parse_known_args()
    if known.summary:
        summarize(json.loads(line) for line in known.summary)
        return
    if known.compare:
        before, after = ([json.loads(line) for line in stream] for stream in known.compare)
        if [row["id"] for row in before] != [row["id"] for row in after]:
            raise ValueError("comparison inputs contain different pages")
        print({key: sum(a[key] == b[key] for a, b in zip(before, after))
               for key in ("record_sha256", "plain_sha256")}, "identical of", len(before))
        return
    add_font_args(parser)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--all-variants", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--disable-unruled", action="store_true", help="ablate the table-row stage for attribution")
    parser.add_argument("--whole-page", action="store_true", help="force the whole-page Tesseract route")
    args = parser.parse_args()
    cases = [(args.split, i, dpi, scan, args.font, args.disable_unruled, args.whole_page)
             for i in SPLITS[args.split][:args.limit] for dpi, scan in variants(i, args.all_variants)]
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for outcome in workers.map(run_one, cases):
            print(json.dumps(outcome, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
