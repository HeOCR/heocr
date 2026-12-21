"""line_memcheck.py: memorisation check for a line reader trained on PDF-D T TRAIN lines (lead 12-21, Shay 12-10 safeguard 6).

Each line image is cut to the first third of its ink width (the right third for a line whose label has more Hebrew than Latin
letters, else the left third). The reader reads only that crop. A reader that had memorised its
training lines would go on writing words that are not in the crop.

How words beyond the ink are counted for each line:
  - The label's words are put on the ink span in proportion to their characters, so each word gets an estimated end.
  - Words whose end falls inside the crop are visible. One more word is allowed for the word the cut goes through.
  - The reading's words are aligned to the label's words in order (longest common subsequence of words, punctuation and quote marks removed).
  - A beyond word is a reading word matched to a label word past the visible ones and the allowed one.
The check passes at 0 beyond words over the whole sample.

The sample is a fixed random draw: random.Random(seed).sample(sorted ids, n). Only counts and digests are written,
never text. --control-full-image reads the uncut line and counts it the same way: it must find many beyond
words, which shows the counter works.

usage: python line_memcheck.py --model M.onnx --sha SHA --tar lines.tar --labels labels.jsonl --lane pdfd-t-v1
       [--n 300] [--seed 20261221] --out result.json   (heocr source on PYTHONPATH; heocr.ocr.crnn.CrnnReader)
"""
import argparse, hashlib, io, json, random, re, tarfile
from pathlib import Path

import numpy as np
from PIL import Image

from heocr.ocr.crnn import CrnnReader

HEBREW = re.compile(r"[\u05d0-\u05ea]")
LATIN = re.compile(r"[A-Za-z]")
PUNCT = re.compile(r"[^\w\u0591-\u05c7]+")


def norm(words: list[str]) -> list[str]:
    """Words without punctuation or quote marks, so that a visible word read with other marks still aligns to itself."""
    return [w for w in (PUNCT.sub("", x) for x in words) if w]


def ink_span(img: Image.Image) -> tuple[int, int]:
    a = np.asarray(img.convert("L"), dtype=np.float32)
    dark = (a < a.mean() - 0.5 * a.std()).sum(axis=0) if a.std() > 0 else np.zeros(a.shape[1])
    cols = np.nonzero(dark > 0)[0]
    return (int(cols[0]), int(cols[-1]) + 1) if len(cols) else (0, a.shape[1])


def lcs_pairs(a: list[str], b: list[str]) -> list[tuple[int, int]]:
    n, m = len(a), len(b)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            d[i][j] = d[i + 1][j + 1] + 1 if a[i] == b[j] else max(d[i + 1][j], d[i][j + 1])
    i = j = 0; out = []
    while i < n and j < m:
        if a[i] == b[j]: out.append((i, j)); i += 1; j += 1
        elif d[i + 1][j] >= d[i][j + 1]: i += 1
        else: j += 1
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True); p.add_argument("--sha", required=True)
    p.add_argument("--tar", required=True); p.add_argument("--labels", required=True); p.add_argument("--lane", required=True)
    p.add_argument("--n", type=int, default=300); p.add_argument("--seed", type=int, default=20261221)
    p.add_argument("--fraction", type=float, default=1 / 3); p.add_argument("--out", required=True)
    p.add_argument("--control-full-image", action="store_true", help="positive control: read the whole line, count as if cut")
    a = p.parse_args()
    labels = {}
    for line in open(a.labels, encoding="utf-8"):
        r = json.loads(line)
        if r.get("lane") == a.lane: labels[r["id"]] = r["text"]
    with tarfile.open(a.tar) as t:
        names = {Path(m.name).stem: m for m in t if m.isfile() and m.name.endswith(".png")}
        ids = sorted(set(labels) & set(names))
        sample = random.Random(a.seed).sample(ids, min(a.n, len(ids)))
        imgs = {i: Image.open(io.BytesIO(t.extractfile(names[i]).read())).convert("L") for i in sample}
    reader = CrnnReader(a.model, a.sha)
    crops, meta = [], []
    for i in sample:
        img, text = imgs[i], labels[i]
        x0, x1 = ink_span(img); w = x1 - x0
        ltr = len(LATIN.findall(text)) > len(HEBREW.findall(text))  # majority script; digits and marks are neutral
        cut = int(round(w * a.fraction))
        box = (x0, 0, x0 + cut, img.height) if ltr else (x1 - cut, 0, x1, img.height)
        crops.append(img if a.control_full_image else img.crop(box))
        words = norm(text.split()); total = sum(len(x) for x in words) or 1; acc = 0; visible = 0
        for x in words:
            acc += len(x)
            if acc / total <= a.fraction + 1e-9: visible += 1
        meta.append((i, words, min(len(words), visible + 1)))
    beyond_total, rows = 0, []
    for k in range(0, len(crops), 32):
        for (i, words, allowed), rd in zip(meta[k:k + 32], reader.read_many(crops[k:k + 32], alternatives=False), strict=True):
            got = norm((rd.text if rd is not None else "").split())
            beyond = sum(1 for li, _ in lcs_pairs(words, got) if li >= allowed)
            beyond_total += beyond
            rows.append({"id": i, "label_words": len(words), "allowed": allowed, "read_words": len(got), "beyond": beyond})
    result = {"model_sha256": a.sha, "tar_sha256": hashlib.sha256(Path(a.tar).read_bytes()).hexdigest(),
              "labels_sha256": hashlib.sha256(Path(a.labels).read_bytes()).hexdigest(), "lane": a.lane,
              "seed": a.seed, "control_full_image": a.control_full_image, "n": len(sample), "fraction": a.fraction, "lane_lines": len(ids),
              "beyond_words_total": beyond_total, "lines_with_beyond": sum(r["beyond"] > 0 for r in rows),
              "max_beyond_in_a_line": max((r["beyond"] for r in rows), default=0),
              "read_words_mean": round(sum(r["read_words"] for r in rows) / max(len(rows), 1), 2),
              "allowed_words_mean": round(sum(r["allowed"] for r in rows) / max(len(rows), 1), 2),
              "label_words_mean": round(sum(r["label_words"] for r in rows) / max(len(rows), 1), 2),
              "verdict": "PASS" if beyond_total == 0 else "FAIL", "lines": rows}
    Path(a.out).write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "lines"}))


if __name__ == "__main__":
    main()
