"""Prepare hash-verified, CLEAN-gated pixels plus invented strips for training."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageOps
from heocr.ocr.print_kind import KINDS, crops
from imagined import strip


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def open_page(path, source, page_number=1):
    if source in ("gazette", "pointed-book"):
        import pypdfium2

        with pypdfium2.PdfDocument(path) as doc:
            page = doc[page_number - 1]
            try:
                preview = page.render(scale=1.7)
                try:
                    return preview.to_pil().copy()
                finally:
                    preview.close()
            finally:
                page.close()
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("L")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, help="prepared JSONL rows with id, kind, source, path and source_sha256")
    p.add_argument("--gate", type=Path, help="the official gate output directory for actual source bytes")
    p.add_argument("--roster", type=Path, nargs="+", help="frozen development rosters to exclude")
    p.add_argument("--fonts", type=Path, help="make an invented-only archive with these OFL fonts")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--synthetic-per-class", type=int, default=0)
    args=p.parse_args()
    if args.synthetic_per_class:
        if not args.fonts or args.sources or args.gate or args.roster or args.synthetic_per_class < 1:
            p.error("provide only fonts and a positive count for a drawn crop archive")
        records, study = [], []
    else:
        if not args.sources or not args.gate or not args.roster or args.fonts:
            p.error("public scans need source rows, gate output and frozen study rosters")
        gate = args.gate / 'train'
        with (gate / 'keep.jsonl').open() as kept, (gate / 'exposure-tags.jsonl').open() as exclusions:
            approved = {r['id'] for r in map(json.loads, kept)}
            denied = {r['id'] for r in map(json.loads, exclusions)
                      if any(t.startswith(('eval_reservation:', 'wiki_hold:', 'pdfd_t_reservation:')) for t in r['exposure_tags'])}
        study = [r for roster in args.roster for r in json.loads(roster.read_bytes())['rows']]
        with args.sources.open() as source:
            records = [r for r in map(json.loads, source) if r['id'] in approved - denied]
    study_hashes={r["source_sha256"] for r in study}
    study_urls={r["locator"] for r in study if "locator" in r}
    study_books = {r['doc'] for r in study}
    study_works = {work for r in study for work in r.get('pby_work_ids', ())}
    pixels, labels, groups, manifest = [], [], [], []

    def add(image, kind, group):
        pixels.append(np.asarray(image, dtype=np.uint8))
        labels.append(KINDS.index(kind))
        groups.append(group)

    used=set()
    for row in records:
        path=Path(row["path"])
        sha=digest(path)
        book = row["book"]
        if (sha != row["source_sha256"] or sha in study_hashes or row["actual_url"] in study_urls
                or book in study_books or study_works.intersection(row.get('pby_work_ids', ()))):
            raise ValueError("source does not match its gate pin or crosses into the study set")
        media_key = sha, row.get("pdf_page", 1)
        if media_key in used:
            continue
        used.add(media_key)
        found=crops(open_page(path,row["source"],media_key[1]))
        for cut in found:
            add(cut, row["kind"], book)
        if found:
            manifest.append({**{k:row[k] for k in ("id","kind","source","actual_url","source_sha256","licence")},
                             "book":book,"pdf_page":row.get("pdf_page"),"strips":len(found)})
    if args.synthetic_per_class:
        add_invented(args.fonts, args.synthetic_per_class, add)

    args.output.mkdir(parents=True,exist_ok=True)
    file=args.output/"crops.npz"
    save_crops(file, pixels, labels, groups)
    (args.output/"sources.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("crop archive",digest(file),"counts",dict(Counter(KINDS[k] for k in labels)),flush=True)


def save_crops(path, pixels, labels, groups):
    np.savez_compressed(path, pixels=np.stack(pixels), labels=np.asarray(labels, dtype=np.int64), groups=groups)


def add_invented(fonts, per_class, add):
    for kind in KINDS:
        index = 0
        added = 0
        while added < per_class:
            rng=random.Random(f"visual-print-train-20261203:{kind}:{index}")
            index += 1
            found = crops(strip(fonts, KINDS.index(kind), rng))
            if found:
                add(found[0], kind, 'drawn')
                added += 1
            if index > 4 * per_class:
                raise ValueError(f"too few usable invented strips for {kind}")


if __name__=="__main__":
    main()
