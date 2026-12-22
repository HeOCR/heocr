"""Letters and marks, scored apart, on the pointed DEV panels (selection only; mark-head study, heocr-markhead 2026-12-22).

letters CER   edit distance over Hebrew letters and spaces (marks, teamim, punctuation and signs removed) / reference length
base CER      the same over every non-mark character (punctuation and signs kept)
marks P/R     on letters aligned between reference and reading (difflib on the letter strings): a mark counts once per
              letter, by kind (dagesh incl. mappiq/shuruk dot, vowel, shin/sin dot, rafe); meteg and teamim are left out,
              the vav's holam is a holam, qamats qatan is its own vowel
invented      reading marks on aligned letters the reference leaves bare, per 100 such letters
Deltas against a baseline arm: paired bootstrap over pages (2,000 draws, seed 20261222), 95% interval.
  python metrics.py UNITS_DIR BASELINE ARM [ARM...]  -> table on stdout, metrics.json in UNITS_DIR"""
import collections, difflib, json, random, sys, unicodedata
from pathlib import Path

from heocr.ocr.mark_head import DAGESH, DOTS, LETTERS, RAFE, VOWELS, letter_marks

PANELS = ("pointed-bible-photo-dev-v1", "pointed-liturgical-dev-v1")
KINDS = {"dagesh": {DAGESH}, "vowel": set(VOWELS[1:]), "dot": set(DOTS[1:]), "rafe": {RAFE}}


def kind(mark):
    return next(k for k, v in KINDS.items() if mark in v)


def edit(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def line_counts(ref, hyp):
    r, h = letter_marks(ref), letter_marks(hyp)
    c = collections.Counter()
    rl = "".join(b for b, _ in r if b in LETTERS or b == " ").split()
    hl = "".join(b for b, _ in h if b in LETTERS or b == " ").split()
    rl, hl = " ".join(rl), " ".join(hl)
    c["letters_err"], c["letters_ref"] = edit(rl, hl), len(rl)
    rb, hb = "".join(b for b, _ in r), "".join(b for b, _ in h)
    c["base_err"], c["base_ref"] = edit(rb, hb), len(rb)
    rlet = [(b, m) for b, m in r if b in LETTERS]
    hlet = [(b, m) for b, m in h if b in LETTERS]
    sm = difflib.SequenceMatcher(None, [b for b, _ in rlet], [b for b, _ in hlet], autojunk=False)
    for i, j, n in sm.get_matching_blocks():
        for k in range(n):
            rm, hm = rlet[i + k][1], hlet[j + k][1]
            c["aligned"] += 1
            for m in rm & hm:
                c["tp"] += 1; c["tp_" + kind(m)] += 1
            for m in hm - rm:
                c["fp"] += 1; c["fp_" + kind(m)] += 1
            for m in rm - hm:
                c["fn"] += 1; c["fn_" + kind(m)] += 1
            if not rm:
                c["bare"] += 1; c["invented"] += len(hm)
    c["ref_marks"] = sum(len(m) for _, m in rlet)
    return c


def summary(c):
    s = {"letters_cer": 100 * c["letters_err"] / max(1, c["letters_ref"]), "base_cer": 100 * c["base_err"] / max(1, c["base_ref"]),
         "mark_p": c["tp"] / max(1, c["tp"] + c["fp"]), "mark_r": c["tp"] / max(1, c["tp"] + c["fn"]),
         "invented_per100": 100 * c["invented"] / max(1, c["bare"])}
    s["mark_f1"] = 2 * s["mark_p"] * s["mark_r"] / max(1e-9, s["mark_p"] + s["mark_r"])
    for k in KINDS:
        tp, fp, fn = c["tp_" + k], c["fp_" + k], c["fn_" + k]
        s[k + "_p"], s[k + "_r"] = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return s


def load(units_dir, arm, panel):
    rows = [json.loads(l) for l in (Path(units_dir) / f"units-{arm}-{panel}.jsonl").read_text(encoding="utf-8").splitlines()]
    return {r["id"]: r for r in rows}


def by_page(units):
    pages = collections.defaultdict(collections.Counter)
    for u in units.values():
        pages[u["page"]] += line_counts(u["ref"], u["hyp"])
    return pages


def main():
    units_dir, base, *arms = sys.argv[1:]
    out = {}
    keys = ("letters_cer", "base_cer", "mark_p", "mark_r", "mark_f1", "invented_per100", "dagesh_r", "vowel_p", "vowel_r", "dot_r")
    for panel in PANELS:
        b = by_page(load(units_dir, base, panel))
        out[panel] = {}
        print(f"\n### {panel} (baseline {base}; deltas are arm − baseline, 95% page bootstrap)\n")
        print("| arm | letters CER | base CER | mark P | mark R | mark F1 | invented /100 bare | dagesh R | vowel P | vowel R | dot R |")
        print("|---|" + "---|" * len(keys))
        for arm in [base, *arms]:
            a = by_page(load(units_dir, arm, panel))
            assert a.keys() == b.keys()
            tot = summary(sum(a.values(), collections.Counter()))
            row = {"value": tot}
            if arm != base:
                rng = random.Random(20261222)
                pages = sorted(a)
                draws = collections.defaultdict(list)
                for _ in range(2000):
                    pick = [rng.choice(pages) for _ in pages]
                    sa = summary(sum((a[p] for p in pick), collections.Counter()))
                    sb = summary(sum((b[p] for p in pick), collections.Counter()))
                    for k in keys:
                        draws[k].append(sa[k] - sb[k])
                bt = summary(sum(b.values(), collections.Counter()))
                row["delta"] = {k: [tot[k] - bt[k], sorted(draws[k])[50], sorted(draws[k])[1949]] for k in keys}
            out[panel][arm] = row
            cells = []
            for k in keys:
                v = tot[k]
                txt = f"{v:.2f}" if k.endswith("cer") or k.startswith("invented") else f"{v:.3f}"
                if arm != base:
                    d, lo, hi = row["delta"][k]
                    txt += f" ({d:+.3f} [{lo:+.3f}, {hi:+.3f}])" if not (k.endswith("cer") or k.startswith("invented")) else f" ({d:+.2f} [{lo:+.2f}, {hi:+.2f}])"
                cells.append(txt)
            print(f"| {arm} | " + " | ".join(cells) + " |")
    (Path(units_dir) / "metrics.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
