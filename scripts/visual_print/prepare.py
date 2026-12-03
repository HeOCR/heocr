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
from heocr.ocr.print_kind import HEIGHT, KINDS, WIDTH, crops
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
    p.add_argument("--sources", type=Path, required=True, help="prepared JSONL rows with id, kind, source, path and source_sha256")
    p.add_argument("--gate", type=Path, required=True, help="the official gate output directory for actual source bytes")
    p.add_argument("--roster", type=Path, required=True, help="the frozen first-round source roster to exclude")
    p.add_argument("--fonts", type=Path, required=True, help="hocrsyngen's pinned OFL font directory")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--synthetic-per-class", type=int, default=750)
    args=p.parse_args()
    gate=args.gate/"train"
    approved={r["id"] for r in map(json.loads,(gate/"keep.jsonl").open())}
    denied={r["id"] for r in map(json.loads,(gate/"exposure-tags.jsonl").open())
            if any(t.startswith(("eval_reservation:","wiki_hold:","pdfd_t_reservation:")) for t in r["exposure_tags"])}
    study=json.loads(args.roster.read_bytes())["rows"]
    study_hashes={r["source_sha256"] for r in study}
    study_urls={r["locator"] for r in study if "locator" in r}
    records=[r for r in map(json.loads,args.sources.open()) if r["id"] in approved-denied]
    pixels, labels, real, manifest = [], [], [], []
    def add(image, kind, is_real):
        gray=image.convert("L").resize((WIDTH,HEIGHT),Image.Resampling.BILINEAR)
        pixels.append(np.asarray(gray,dtype=np.uint8))
        labels.append(KINDS.index(kind))
        real.append(is_real)

    used=set()
    for row in records:
        path=Path(row["path"])
        sha=digest(path)
        if sha!=row["source_sha256"] or sha in study_hashes or row["actual_url"] in study_urls:
            raise ValueError("source does not match its gate pin or crosses into the study set")
        media_key = sha, row.get("pdf_page", 1)
        if media_key in used:
            continue
        used.add(media_key)
        found=crops(open_page(path,row["source"],media_key[1]))
        for cut in found:
            add(cut,row["kind"],True)
        if found:
            manifest.append({**{k:row[k] for k in ("id","kind","source","actual_url","source_sha256","licence")},
                             "pdf_page":row.get("pdf_page"),"strips":len(found)})
    for kind in KINDS:
        for index in range(args.synthetic_per_class):
            rng=random.Random(f"visual-print-train-20261203:{kind}:{index}")
            add(strip(args.fonts,KINDS.index(kind),rng),kind,False)

    args.output.mkdir(parents=True,exist_ok=True)
    file=args.output/"crops.npz"
    np.savez_compressed(file,pixels=np.stack(pixels),labels=np.asarray(labels,dtype=np.int64),
                        real=np.asarray(real,dtype=np.bool_))
    (args.output/"sources.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("crop archive",digest(file),"counts",dict(Counter((KINDS[k],flag) for k,flag in zip(labels,real))),flush=True)


if __name__=="__main__":
    main()
