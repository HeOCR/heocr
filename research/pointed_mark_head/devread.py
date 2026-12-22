"""Read the two registered pointed DEV panels (193 Bible photo lines, 300 liturgical lines) with one arm of the mark-head
study and write units-<arm>-<panel>.jsonl ({id, work, page, ref, hyp}), as heocr-pointed's rescore-v2/devread.py does
(reader alone, convention fixed per panel, no alternatives). Selection only.
  python devread.py ARM OUT_DIR READER.onnx READER_SHA --panels DIR [--head HEAD.npz HEAD_SHA] [--legal] [--thresholds JSON]
DIR holds pointed-liturgical-dev-v1.tar and pointed-bible-photo-dev-v1.tar (evaluation's DEV panels; not in this repository)."""
import argparse, hashlib, io, json, sys, tarfile, time
from pathlib import Path
from PIL import Image

import heocr
from heocr.ocr.crnn import CrnnReader
from heocr.ocr.mark_head import MarkHead

PANELS = [("pointed-liturgical-dev-v1", "liturgical", "manifest.jsonl", lambda r: r["source_id"], lambda r: str(r["page"])),
          ("pointed-bible-photo-dev-v1", "biblical", "lines.jsonl", lambda r: "tanakh-idf-photos-dev", lambda r: r["page"])]


def load(tar, man):
    with tarfile.open(tar) as t:
        rows = [json.loads(l) for l in t.extractfile(man).read().splitlines()]
        imgs = {Path(m.name).stem: Image.open(io.BytesIO(t.extractfile(m).read())).convert("L") for m in t if m.name.endswith(".png")}
    return rows, imgs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm"); p.add_argument("out"); p.add_argument("reader"); p.add_argument("reader_sha")
    p.add_argument("--panels", required=True); p.add_argument("--head", nargs=2); p.add_argument("--legal", action="store_true"); p.add_argument("--thresholds")
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    head = MarkHead(a.head[0], a.head[1], thresholds=json.loads(a.thresholds) if a.thresholds else None) if a.head else None
    record = {"arm": a.arm, "heocr": heocr.__version__, "reader": a.reader_sha, "legal_marks": a.legal,
              "head": a.head[1] if a.head else None, "thresholds": head.thresholds if head else None, "files": {}}
    for name, conv, man, work, page in PANELS:
        tar = Path(a.panels) / f"{name}.tar"
        rows, imgs = load(tar, man)
        assert len(rows) == len(imgs) and all(r["id"] in imgs for r in rows), name
        reader = CrnnReader(a.reader, a.reader_sha, convention=conv, mark_head=head, legal_marks=a.legal)
        units, t0 = [], time.time()
        for i in range(0, len(rows), 16):
            rr = rows[i:i + 16]
            for r, z in zip(rr, reader.read_many([imgs[r["id"]] for r in rr], alternatives=False)):
                units.append({"id": r["id"], "work": work(r), "page": page(r), "ref": r["text"], "hyp": z.text if z else ""})
        f = out / f"units-{a.arm}-{name}.jsonl"
        f.write_text("".join(json.dumps(u, ensure_ascii=False) + "\n" for u in units), encoding="utf-8")
        record["files"][f.name] = {"sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "units": len(units), "panel": name,
                                   "panel_tar_sha256": hashlib.sha256(tar.read_bytes()).hexdigest(), "seconds": round(time.time() - t0, 1)}
        print(f.name, len(units), record["files"][f.name]["seconds"], "s", flush=True)
    (out / f"RECORD-{a.arm}.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
