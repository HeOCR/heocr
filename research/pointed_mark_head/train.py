"""Per-letter niqqud mark head on a frozen pointed line reader (HeOCR mark-head arm, heocr-markhead 2026-12-22).

The reader's letters stay its own CTC path. For every non-mark symbol of that path (mark frames count as blank) the head
sees a window of frames (reader trunk + the reader's own blank/mark log-probabilities) and predicts dagesh, one vowel,
shin/sin dot, rafe and meteg. Targets come from matching the decoded symbols to the label's symbols (difflib on the
visual strings); unmatched symbols carry no loss, so training sees exactly what inference sees.

Rows: hi-res screened pointed rows (stage 2 selected-new 7225b3ab on pointed-full.tar; stage 1 admitted-new f8a09c52 on
synth.tar / photo-train.tar / printed-liturgical-train.tar), the print mix's pointed lane (pt, lines_n.tar) and real
unpointed print lines (lines.tar), all from extras-markhead.tar's pinned lists. No DEV or TEST panel is on the pod.
  python markhead_train.py --in IN --keep KEEP --work WORK --base BASE.onnx [--variants ctx2,ctx0] ...
"""
import argparse, collections, difflib, hashlib, io, json, math, os, random, re, sys, tarfile, time, types
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper as oh
from PIL import Image, ImageFilter
from bidi.algorithm import get_display

try:
    from heocr.ocr import mark_head as MH
except ImportError:   # on the pod: a byte copy of src/heocr/ocr/mark_head.py next to this file, without the package
    _models = types.ModuleType("heocr.models")
    _models.pin_sha256 = lambda s: s if isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s) else None
    sys.modules.setdefault("heocr", types.ModuleType("heocr"))
    sys.modules["heocr.models"] = _models
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import mark_head as MH  # noqa: E402

FEATURE = "/norm/LayerNormalization_output_0"
_CLUSTER = re.compile(r"[א-ת][\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7]+")
CONVENTIONS = ("modern", "biblical", "liturgical")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(text):
    import unicodedata
    return _CLUSTER.sub(lambda m: unicodedata.normalize("NFD", m[0]), text)


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- base graph
def prepare_base(src, dst):
    model = onnx.load(src)
    names = {o for n in model.graph.node for o in n.output}
    assert FEATURE in names, "reader has no trunk tensor"
    model.graph.output.append(oh.make_tensor_value_info(FEATURE, TensorProto.FLOAT, ["batch", "frames", "trunk"]))
    meta = {p.key: p for p in model.metadata_props}
    if "heocr.crnn.trunk_output" in meta:
        meta["heocr.crnn.trunk_output"].value = FEATURE
    else:
        model.metadata_props.append(onnx.StringStringEntryProto(key="heocr.crnn.trunk_output", value=FEATURE))
    onnx.checker.check_model(model)
    onnx.save(model, dst)
    return {p.key: p.value for p in model.metadata_props}


# ---------------------------------------------------------------- image views
def degrade(image, rng):
    """A phone-like copy: lower resolution, blur, JPEG, lower contrast (each by chance; at least one)."""
    w, h = image.size
    done = False
    while not done:
        if rng.random() < .7:
            s = rng.uniform(.35, .8)
            image = image.resize((max(8, int(w * s)), max(8, int(h * s))), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BILINEAR)
            done = True
        if rng.random() < .5:
            image = image.filter(ImageFilter.GaussianBlur(rng.uniform(.3, 1.2) * h / 48))
            done = True
        if rng.random() < .3:
            k = rng.uniform(.55, .9)
            image = image.point(lambda v: int(255 - (255 - v) * k))
            done = True
        if rng.random() < .6:
            buf = io.BytesIO()
            image.save(buf, "JPEG", quality=rng.randint(30, 75))
            image = Image.open(io.BytesIO(buf.getvalue())).convert("L")
            done = True
    return image


def input_width(w, h, target):
    return min(2048, max(4, (((w * target + h - 1) // h) + 3) // 4 * 4))


def begin_worker(path, alphabet):
    global SESSION, HEIGHT, RESAMPLE, ALPHABET, COLUMNS, CODE
    o = ort.SessionOptions(); o.intra_op_num_threads = 1; o.inter_op_num_threads = 1
    SESSION = ort.InferenceSession(str(path), sess_options=o, providers=["CPUExecutionProvider"])
    meta = SESSION.get_modelmeta().custom_metadata_map
    HEIGHT = SESSION.get_inputs()[0].shape[2]
    RESAMPLE = Image.Resampling.LANCZOS if meta.get("heocr.crnn.resample") == "lanczos" else Image.Resampling.BILINEAR
    ALPHABET = tuple(alphabet)
    COLUMNS = MH.mark_columns(ALPHABET)
    CODE = {c: i + 1 for i, c in enumerate(ALPHABET)}


def run_reader(image, tag):
    width = input_width(*image.size, HEIGHT)
    pixels = 1.0 - np.asarray(image.resize((width, HEIGHT), RESAMPLE), dtype=np.float32) / 255.0
    names = SESSION.get_inputs()
    feeds = {names[0].name: pixels[None, None]}
    if len(names) > 1:
        feeds[names[1].name] = np.asarray([tag], dtype=np.int64)
    logits, trunk = SESSION.run(None, feeds)
    return logits[0, :width // 4], trunk[0, :width // 4]


def truth_symbols(text):
    """The label as the reader writes it (visual order), each non-mark symbol with the marks written before it."""
    out, pending = [], set()
    for ch in get_display(text, base_dir="R"):
        if ch in MH.FLAT_MARKS:
            pending.add(MH.HOLAM if ch == MH.HOLAM_VAV else ch)
        elif ch in MH.OUT_OF_SCOPE:
            continue
        else:
            out.append((ch, frozenset(pending)))
            pending = set()
    return out


def targets_for(symbols_hyp, truth, stats):
    """[L, 5] int targets (dagesh, vowel, dot, rafe, meteg); -1 = no loss."""
    t = np.full((len(symbols_hyp), 5), -1, dtype=np.int8)
    m = difflib.SequenceMatcher(None, symbols_hyp, [c for c, _ in truth], autojunk=False)
    matched = 0
    for a, b, size in m.get_matching_blocks():
        for k in range(size):
            ch, marks = truth[b + k]
            if ch not in MH.LETTERS:
                continue
            matched += 1
            vowels = [v for v in MH.VOWELS[1:] if v in marks]
            if len(vowels) > 1:
                stats["multi_vowel"] += 1
            t[a + k, 0] = int(MH.DAGESH in marks)
            t[a + k, 1] = MH.VOWELS.index(vowels[0]) if vowels else 0
            t[a + k, 2] = (MH.DOTS.index(next((d for d in MH.DOTS[1:] if d in marks), ""))) if ch == "ש" else -1
            t[a + k, 3] = int(MH.RAFE in marks)
            t[a + k, 4] = int(MH.METEG in marks)
    stats["letters"] += sum(c in MH.LETTERS for c, _ in truth)
    stats["matched"] += matched
    return t, matched


def feature(job):
    """One view of one row -> compact head inputs and targets (or None when the line does not match its label)."""
    key, data, text, tag, view = job
    stats = collections.Counter()
    image = Image.open(io.BytesIO(data)).convert("L")
    if view:
        image = degrade(image, random.Random(digest((key + str(view)).encode())))
    logits, trunk = run_reader(image, tag)
    inputs = MH.head_inputs(trunk, logits, ALPHABET, COLUMNS)
    hyp = [ALPHABET[tok - 1] for tok, _, _ in inputs["runs"]]
    truth = truth_symbols(text)
    t, matched = targets_for(hyp, truth, stats)
    letters = sum(c in MH.LETTERS for c, _ in truth)
    if not inputs["runs"] or letters == 0 and not hyp or letters and matched < .5 * letters:
        return key, None, dict(stats, rejected=1)
    flat = "".join(ALPHABET[tok - 1] for tok in logits.argmax(-1) if tok)
    return key, (inputs["frames"].astype(np.float16), inputs["index"].astype(np.int16), inputs["offset"].astype(np.int8),
                 inputs["symbols"].astype(np.int8), t, tag), dict(stats, kept=1, flat_marks=sum(c in MH.FLAT_MARKS for c in flat))


# ---------------------------------------------------------------- rows
def tar_members(path):
    archive = tarfile.open(path)
    members = {m.name.removeprefix("./"): m for m in archive if m.isfile()}
    return archive, members


def rows(inp, a):
    """Yield (key, image bytes, text, convention tag, views, lane, record) for every row, verifying image shas."""
    rng = random.Random(a.seed)
    # stage 2 rows (12f1 after the hi-res screen) on pointed-full.tar
    sel = [json.loads(x) for x in (inp / "selected-new.jsonl").read_text().splitlines()]
    archive, members = tar_members(inp / "pointed-full.tar")
    for r in sel:
        data = archive.extractfile(members["crops/" + r["crop_sha256"] + ".png"]).read()
        assert digest(data) == r["crop_sha256"] and digest(r["text"].encode()) == r["label_sha256"]
        views = a.views_real if r["convention"] != "modern" else a.views_s2_modern
        yield r["id"], data, canonical(r["text"]), CONVENTIONS.index(r["convention"]), views, "s2-" + r["convention"], r
    archive.close()
    # stage 1 rows (5b7a admitted after the hi-res screen)
    admitted = {r["id"]: r for r in map(json.loads, (inp / "admitted-new.jsonl").read_text().splitlines())}
    for lane, (path, ledger) in {"modern": ("synth.tar", "manifest.jsonl"), "biblical": ("photo-train.tar", "lines.jsonl"),
                                 "liturgical": ("printed-liturgical-train.tar", "manifest.jsonl")}.items():
        archive, members = tar_members(inp / path)
        ledger_rows = [json.loads(x) for x in archive.extractfile(members[ledger]).read().splitlines()]
        ledger_rows = [r for r in ledger_rows if r["id"] in admitted]
        if lane == "modern":
            rng.shuffle(ledger_rows)
            ledger_rows = ledger_rows[:a.synth]
        for r in ledger_rows:
            want = admitted[r["id"]]
            if lane == "modern":
                text, member, image = r["label"], r["image"], r["image_sha256"]
            elif lane == "biblical":
                text, member, image = r["text_points"], r["crop_file"], r["crop_sha256"]
            else:
                text, image, member = r["text"], r["image_sha256"], "images/" + r["id"] + ".png"
            assert image == want["image_sha256"] and want["convention"] == lane
            data = archive.extractfile(members[member.removeprefix("./")]).read()
            assert digest(data) == image
            views = a.views_s1_modern if lane == "modern" else a.views_real
            yield r["id"], data, canonical(text), CONVENTIONS.index(lane), views, "s1-" + lane, {"id": r["id"], "image_sha256": image, "label_sha256": digest(text.encode())}
        archive.close()
    # print-mix rows: the pointed lane and real unpointed lines (extra-rows.jsonl, built from the screened labels)
    extra = [json.loads(x) for x in (inp / "extra-rows.jsonl").read_text().splitlines()]
    by_tar = collections.defaultdict(list)
    for r in extra:
        by_tar[r["tar"]].append(r)
    for tar, items in sorted(by_tar.items()):
        archive = tarfile.open(inp / tar)
        index = {Path(m.name).name: m for m in archive if m.isfile() and m.name.endswith(".png")}
        for r in items:
            data = archive.extractfile(index[r["id"] + ".png"]).read()
            assert digest(data) == r["image_sha256"] and digest(r["text"].encode()) == r["label_sha256"]
            views = a.views_pt if r["lane"] == "pt" else a.views_unpointed
            yield r["id"], data, canonical(r["text"]), 0, views, "print-" + r["lane"], r
        archive.close()


# ---------------------------------------------------------------- torch head
def torch_head(din, layers, hidden=128, pools=4, heads=4, ff=256):
    import torch
    from torch import nn

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1, self.norm2 = nn.LayerNorm(hidden), nn.LayerNorm(hidden)
            self.qkv, self.out = nn.Linear(hidden, 3 * hidden), nn.Linear(hidden, hidden)
            self.ff1, self.ff2 = nn.Linear(hidden, ff), nn.Linear(ff, hidden)

        def forward(self, x, keep):
            b, n, _ = x.shape
            size = hidden // heads
            q, k, v = self.qkv(self.norm1(x)).chunk(3, -1)
            q, k, v = (t.view(b, n, heads, size).transpose(1, 2) for t in (q, k, v))
            att = (q @ k.transpose(-1, -2)) / math.sqrt(size)
            att = att.masked_fill(~keep[:, None, None, :], -1e9).softmax(-1)
            x = x + self.out((att @ v).transpose(1, 2).reshape(b, n, hidden))
            return x + self.ff2(self.ff1(self.norm2(x)).relu())

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.frame = nn.Linear(din, hidden)
            self.offset = nn.Parameter(torch.zeros(MH.REL_HIGH - MH.REL_LOW + 1, hidden))
            self.attend = nn.Parameter(torch.randn(pools, hidden) * .05)
            self.pool = nn.Linear(pools * hidden + hidden, hidden)
            self.symbol = nn.Embedding(MH.SYMBOLS, hidden)
            self.layers = nn.ModuleList(Layer() for _ in range(layers))
            self.norm = nn.LayerNorm(hidden)
            self.out = nn.Linear(hidden, sum(n for _, n in MH.HEADS))
            self.register_buffer("position", torch.from_numpy(MH.positions(1024, hidden)), persistent=False)

        def forward(self, frames, index, offset, symbols, keep):
            h = self.frame(frames).relu()
            valid = index >= 0
            g = h[index.clamp(min=0)] + self.offset[offset]
            s = (g.relu() @ self.attend.T).masked_fill(~valid[..., None], -1e9)
            alpha = s.softmax(2)
            pooled = torch.einsum("blkp,blkh->blph", alpha, g).flatten(2)
            peak = g.masked_fill(~valid[..., None], -1e9).amax(2)
            x = self.pool(torch.cat([pooled, peak], -1)).relu() + self.symbol(symbols) + self.position[:symbols.shape[1]]
            for layer in self.layers:
                x = layer(x, keep)
            return self.out(self.norm(x))

    return Head()


def to_numpy_weights(head, layers):
    w = {k: v.detach().cpu().float().numpy() for k, v in head.state_dict().items()}
    out = {"frame.weight": w["frame.weight"], "frame.bias": w["frame.bias"], "offset": w["offset"], "attend": w["attend"],
           "pool.weight": w["pool.weight"], "pool.bias": w["pool.bias"], "symbol": w["symbol.weight"],
           "norm.weight": w["norm.weight"], "norm.bias": w["norm.bias"], "out.weight": w["out.weight"], "out.bias": w["out.bias"]}
    for n in range(layers):
        for part in ("norm1", "norm2", "qkv", "out", "ff1", "ff2"):
            for kind in ("weight", "bias"):
                out[f"layer{n}.{part}.{kind}"] = w[f"layers.{n}.{part}.{kind}"]
    return out


class Store:
    """Line features on disk (fp16 memmap) with per-line metadata in memory."""

    def __init__(self, path, din):
        self.path, self.din = path, din
        self.file = open(path, "wb")
        self.lines, self.at = [], 0

    def add(self, key, lane, weight, item):
        frames, index, offset, symbols, targets, tag = item
        self.file.write(frames.tobytes())
        self.lines.append(dict(key=key, lane=lane, weight=weight, start=self.at, frames=len(frames), index=index,
                               offset=offset, symbols=symbols, targets=targets, tag=tag))
        self.at += len(frames)

    def close(self):
        self.file.close()
        self.data = np.memmap(self.path, dtype=np.float16, mode="r", shape=(self.at, self.din))


def batches(lines, budget, rng):
    order = list(range(len(lines)))
    rng.shuffle(order)
    batch, frames = [], 0
    for i in order:
        if batch and frames + lines[i]["frames"] > budget:
            yield batch
            batch, frames = [], 0
        batch.append(lines[i])
        frames += lines[i]["frames"]
    if batch:
        yield batch


def collate(store, batch, device):
    import torch
    lengths = [len(x["symbols"]) for x in batch]
    width = max(lengths)
    k = MH.WINDOW
    index = np.full((len(batch), width, k), -1, dtype=np.int64)
    offset = np.zeros((len(batch), width, k), dtype=np.int64)
    symbols = np.zeros((len(batch), width), dtype=np.int64)
    targets = np.full((len(batch), width, 5), -1, dtype=np.int64)
    weights = np.zeros((len(batch), width), dtype=np.float32)
    chunks, base = [], 0
    for b, x in enumerate(batch):
        n = len(x["symbols"])
        chunks.append(np.asarray(store.data[x["start"]:x["start"] + x["frames"]]))
        idx = x["index"].astype(np.int64)
        index[b, :n] = np.where(idx >= 0, idx + base, -1)
        offset[b, :n] = x["offset"]
        symbols[b, :n] = x["symbols"]
        targets[b, :n] = x["targets"]
        weights[b, :n] = x["weight"]
        base += x["frames"]
    t = lambda v: torch.from_numpy(v).to(device)
    keep = t(np.arange(width)[None, :] < np.array(lengths)[:, None])
    return (torch.from_numpy(np.concatenate(chunks)).to(device).float(), t(index), t(offset), t(symbols), keep,
            t(targets), t(weights))


def loss_fn(logits, targets, weights):
    import torch
    import torch.nn.functional as F
    total, start = 0.0, 0
    scale = {"dagesh": 1., "vowel": 1., "dot": .5, "rafe": .3, "meteg": .3}
    for h, (name, size) in enumerate(MH.HEADS):
        part = logits[..., start:start + size].reshape(-1, size)
        target = targets[..., h].reshape(-1)
        w = weights.reshape(-1)
        ok = target >= 0
        if ok.any():
            ce = F.cross_entropy(part[ok], target[ok], reduction="none")
            total = total + scale[name] * (ce * w[ok]).sum() / w[ok].sum()
        start += size
    return total


def evaluate(head, store, lines, device, thresholds):
    """TRAIN-split validation: mark precision/recall on matched letters at the given thresholds (not DEV)."""
    import torch
    tp = fp = fn = 0
    per = collections.Counter()
    head.eval()
    with torch.no_grad():
        for batch in batches(lines, 30000, random.Random(0)):
            frames, index, offset, symbols, keep, targets, _ = collate(store, batch, device)
            probs = {n: p.softmax(-1).cpu().numpy() for n, p in zip([n for n, _ in MH.HEADS], head(frames, index, offset, symbols, keep).split([s for _, s in MH.HEADS], -1))}
            tg = targets.cpu().numpy()
            sy = symbols.cpu().numpy()
            for b in range(len(batch)):
                for i in range(len(batch[b]["symbols"])):
                    if tg[b, i, 1] < 0:
                        continue
                    letter = MH.LETTERS[sy[b, i] - 1] if 1 <= sy[b, i] <= len(MH.LETTERS) else ""
                    got, _ = MH.choose(letter, {n: probs[n][b, i] for n in probs}, thresholds)
                    want = set()
                    if tg[b, i, 0] == 1: want.add(MH.DAGESH)
                    if tg[b, i, 1] > 0: want.add(MH.VOWELS[tg[b, i, 1]])
                    if tg[b, i, 2] > 0: want.add(MH.DOTS[tg[b, i, 2]])
                    if tg[b, i, 3] == 1: want.add(MH.RAFE)
                    if tg[b, i, 4] == 1: want.add(MH.METEG)
                    got = set(got) - {MH.METEG}; want -= {MH.METEG}
                    tp += len(got & want); fp += len(got - want); fn += len(want - got)
                    per[batch[b]["lane"] + ":tp"] += len(got & want); per[batch[b]["lane"] + ":fp"] += len(got - want); per[batch[b]["lane"] + ":fn"] += len(want - got)
    head.train()
    lanes = {}
    for key in {k.rsplit(":", 1)[0] for k in per}:
        t_, f_, n_ = per[key + ":tp"], per[key + ":fp"], per[key + ":fn"]
        lanes[key] = dict(precision=round(t_ / max(1, t_ + f_), 4), recall=round(t_ / max(1, t_ + n_), 4), marks=t_ + n_)
    return dict(precision=round(tp / max(1, tp + fp), 4), recall=round(tp / max(1, tp + fn), 4), lanes=lanes)


def train_variant(name, layers, store, train, val, a, meta, keep):
    import torch
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    head = torch_head(store.din, layers).to(device)
    steps_per_epoch = sum(1 for _ in batches(train, a.frames_per_batch, random.Random(0)))
    total = steps_per_epoch * a.epochs
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=.05)
    rng = random.Random(a.seed)
    step = 0
    say(name, "layers", layers, "params", sum(p.numel() for p in head.parameters()), "steps", total)
    history = []
    for epoch in range(a.epochs):
        for batch in batches(train, a.frames_per_batch, rng):
            frames, index, offset, symbols, keep_, targets, weights = collate(store, batch, device)
            loss = loss_fn(head(frames, index, offset, symbols, keep_), targets, weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.)
            opt.step(); sched.step(); step += 1
            if step % 200 == 0:
                say(name, "epoch", epoch, "step", step, "of", total, "loss", round(float(loss), 4))
        v = evaluate(head, store, val, device, {n: .5 for n, _ in MH.HEADS})
        history.append(dict(epoch=epoch, **v))
        say(name, "val", json.dumps(v))
    weights = to_numpy_weights(head, layers)
    info = dict(meta, layers=layers, heads=4, history=history, variant=name)
    blob = json.dumps(info, ensure_ascii=False, sort_keys=True).encode()
    path = keep / f"markhead-{name}.npz"
    np.savez(path, meta=np.frombuffer(blob, dtype=np.uint8), **weights)
    # parity: numpy forward of the heocr module vs torch on validation lines
    diffs = []
    head.eval()
    with torch.no_grad():
        for x in val[:40]:
            frames = np.asarray(store.data[x["start"]:x["start"] + x["frames"]], dtype=np.float32)
            inputs = {"frames": frames, "index": x["index"].astype(np.int64), "offset": x["offset"].astype(np.int64),
                      "symbols": x["symbols"].astype(np.int64)}
            got = MH.forward(weights, inputs, layers, 4)
            f, i, o, s, k, _, _ = collate(store, [x], device)
            want = head(f, i, o, s, k)[0].cpu().numpy()
            diffs.append(float(np.abs(got - want).max()))
    loaded = MH.MarkHead(path, sha(path))
    assert loaded.layers == layers
    say(name, "parity max", max(diffs))
    assert max(diffs) < 2e-3, "numpy forward differs from torch"
    return dict(path=path.name, sha256=sha(path), parity_max=max(diffs), final=history[-1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", required=True); p.add_argument("--keep", required=True); p.add_argument("--work", required=True)
    p.add_argument("--base", required=True); p.add_argument("--seed", type=int, default=20261222)
    p.add_argument("--synth", type=int, default=16000)
    p.add_argument("--views-real", type=int, default=3); p.add_argument("--views-s2-modern", type=int, default=2)
    p.add_argument("--views-s1-modern", type=int, default=1); p.add_argument("--views-pt", type=int, default=1)
    p.add_argument("--views-unpointed", type=int, default=1)
    p.add_argument("--epochs", type=int, default=6); p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--frames-per-batch", type=int, default=12000)
    p.add_argument("--variants", default="ctx2:2,ctx0:0")
    p.add_argument("--workers", type=int, default=0)
    a = p.parse_args()
    inp, keep, work = Path(a.inp), Path(a.keep), Path(a.work)
    keep.mkdir(parents=True, exist_ok=True); work.mkdir(parents=True, exist_ok=True)
    base_sha = sha(a.base)
    reader = keep / "reader-with-trunk.onnx"
    meta = prepare_base(a.base, reader)
    alphabet = json.loads(meta["heocr.crnn.alphabet"])
    say("base", base_sha, "->", sha(reader), "height", meta.get("heocr.crnn.height"), "resample", meta.get("heocr.crnn.resample", "bilinear"))
    # the trunk output must not change the letters: compare argmax paths on random input
    o = ort.SessionOptions(); o.intra_op_num_threads = 2
    s0 = ort.InferenceSession(a.base, o, providers=["CPUExecutionProvider"]); s1 = ort.InferenceSession(str(reader), o, providers=["CPUExecutionProvider"])
    h = s0.get_inputs()[0].shape[2]; rg = np.random.default_rng(1); agree = []
    for tag, wd in enumerate((128, 352, 704)):
        x = (rg.uniform(0, 1, (1, 1, h, wd)) ** 3).astype(np.float32)
        feeds = {"image": x, "convention": np.array([tag], np.int64)}
        z0 = s0.run(None, feeds)[0]; z1 = s1.run(None, feeds)[0]
        agree.append(float((z0.argmax(-1) == z1.argmax(-1)).mean()))
    say("trunk graph argmax agreement on noise", agree)
    workers = a.workers or max(1, min(30, len(os.sched_getaffinity(0)) - 1))
    columns = MH.mark_columns(alphabet)
    din = None
    store = None
    used = open(keep / "rows-used.jsonl", "w")
    stats = collections.Counter(); lanes = collections.Counter()
    weights = {"s2-modern": 1., "s2-biblical": 1., "s2-liturgical": .55, "s1-modern": .7, "s1-biblical": 1., "s1-liturgical": .55,
               "print-pt": .7, "print-unpointed": .5}

    def jobs():
        for key, data, text, tag, views, lane, record in rows(inp, a):
            used.write(json.dumps({"id": key, "lane": lane, "views": views, "image_sha256": record.get("image_sha256") or record.get("crop_sha256"),
                                   "label_sha256": record.get("label_sha256")}) + "\n")
            for view in range(views):
                yield key + "#" + str(view), data, text, tag, view, lane

    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=get_context("fork"), initializer=begin_worker, initargs=(reader, alphabet)) as pool:
        pending = collections.deque()
        it = jobs()
        lane_of = {}
        def submit():
            for key, data, text, tag, view, lane in it:
                lane_of[key] = lane
                pending.append(pool.submit(feature, (key, data, text, tag, view)))
                if len(pending) >= 4 * workers:
                    return True
            return False
        more = submit()
        while pending:
            key, item, st = pending.popleft().result()
            stats.update(st)
            lane = lane_of.pop(key)
            if item is not None:
                if store is None:
                    din = item[0].shape[1]; store = Store(work / "frames.f16", din)
                store.add(key, lane, weights[lane], item)
                lanes[lane] += 1
                if len(store.lines) % 5000 == 0:
                    say("features", len(store.lines), dict(lanes), round(time.time() - t0), "s")
            if more and len(pending) < 2 * workers:
                more = submit()
    used.close()
    store.close()
    say("features done", len(store.lines), "frames", store.at, dict(stats), dict(lanes))
    val_keys = lambda x: int(digest(x["key"].split("#")[0].encode())[:4], 16) % 100 < 3
    val = [x for x in store.lines if val_keys(x) and x["key"].endswith("#0")]
    train = [x for x in store.lines if not val_keys(x)]
    record = dict(base=base_sha, reader_with_trunk=sha(reader), alphabet=alphabet, trunk=FEATURE, schema=MH.SCHEMA,
                  vowels=list(MH.VOWELS), dots=list(MH.DOTS), reader_sha256=sha(reader), mark_head_py=sha(Path(MH.__file__)),
                  thresholds={n: .5 for n, _ in MH.HEADS}, rows=dict(lanes), stats=dict(stats), train_lines=len(train), val_lines=len(val),
                  seed=a.seed, args=vars(a), selection="fixed recipe; TRAIN-split validation only; no DEV on the pod")
    results = {}
    for spec in a.variants.split(","):
        name, layers = spec.split(":")
        results[name] = train_variant(name, int(layers), store, train, val, a, record, keep)
    record["variants"] = results
    (keep / "markhead-result.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n")
    say("completed", json.dumps(results))


if __name__ == "__main__":
    main()
