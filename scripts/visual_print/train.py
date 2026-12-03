"""Train the small visual print classifier on a CLEAN-gated crop archive."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageFilter
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from heocr.ocr.print_kind import HEIGHT, KINDS, MAX_MODEL_BYTES, WIDTH, ink_plane
from prepare import add_invented


class PrintNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        incoming = 1
        for outgoing in (16, 24, 40, 56):
            layers.extend((nn.Conv2d(incoming, outgoing, 3, stride=2, padding=1, bias=False),
                           nn.BatchNorm2d(outgoing), nn.ReLU(inplace=True)))
            incoming = outgoing
        self.features = nn.Sequential(*layers)
        self.classify = nn.Sequential(nn.AvgPool2d((5, 6)), nn.Flatten(),
                                      nn.Linear(56 * 4 * 6, 64), nn.ReLU(), nn.Dropout(.15), nn.Linear(64, len(KINDS)))

    def forward(self, strips):
        return self.classify(self.features(strips))


def augment(raw, rng):
    image = Image.fromarray(np.rint(255.0 * (1.0 - ink_plane(raw))).astype(np.uint8))
    if rng.random() < .8:
        image = image.rotate(rng.uniform(-5, 5), resample=Image.Resampling.BILINEAR, fillcolor=255)
    if rng.random() < .75:
        scale = rng.uniform(.23, .5) if rng.random() < .55 else rng.uniform(.5, 1)
        small = (round(WIDTH * scale), round(HEIGHT * scale))
        image = image.resize(small, Image.Resampling.BILINEAR).resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
    if rng.random() < .55:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(.45, 2.8)))
    pixels = np.asarray(image, dtype=np.float32)
    ink = 255.0 - pixels
    foreground = rng.uniform(.50, 1.16) * ink
    x = np.linspace(-1, 1, WIDTH, dtype=np.float32)
    y = np.linspace(-1, 1, HEIGHT, dtype=np.float32)
    paper = rng.uniform(190, 255) + rng.uniform(-28, 28) * x[None, :] + rng.uniform(-19, 19) * y[:, None]
    if rng.random() < .45:
        paper = paper - rng.uniform(8, 56) * np.exp(-((x - rng.uniform(-.9, .9)) / rng.uniform(.1, .5)) ** 2)[None, :]
    noise = np.random.default_rng(rng.randrange(1 << 32)).normal(0, rng.uniform(0, 5.5), pixels.shape)
    view = ink_plane(np.clip(paper - foreground + noise, 0, 255).astype(np.uint8))
    # Scanning orientation is independent of the print class. The visual
    # preflight runs before the OCR reader's existing orientation fix.
    if rng.random() < .30:
        view = view[::-1, ::-1].copy()
    return view[None]


class Views(Dataset):
    def __init__(self, scans, drawn, examples, epoch, seed):
        self.scans, self.drawn = scans, drawn
        self.examples, self.epoch, self.seed = examples, epoch, seed

    def __len__(self):
        return self.examples

    def __getitem__(self, index):
        rng = random.Random(self.seed + 10000019 * self.epoch + index)
        kind, source = divmod(index % (2 * len(KINDS)), 2)
        if source and self.scans[kind]:
            book = rng.choice(self.scans[kind])
            image = rng.choice(book)
        else:
            image = rng.choice(self.drawn[kind])
        return augment(image, rng), kind


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    p.add_argument("--fonts", type=Path, required=True)
    p.add_argument("--drawn-per-class", type=int, default=520)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--examples", type=int, default=6000)
    p.add_argument("--seed", type=int, default=20261203)
    p.add_argument("--workers", type=int, choices=(0, 1, 2, 3), default=3)
    p.add_argument("--smoke", action="store_true", help="allow a synthetic-only plumbing check")
    args = p.parse_args()
    if args.examples < 6 or args.examples % 6 or args.epochs < 1 or args.drawn_per_class < 1:
        p.error("each epoch needs a positive multiple of six views and invented bases per class")
    if not args.smoke and args.examples * args.epochs < 60_000:
        p.error("training needs at least 60,000 views")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("the GPU pod has no available CUDA device")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    with np.load(args.input, allow_pickle=False) as archive:
        pixels, labels, groups = (archive[k] for k in ("pixels", "labels", "groups"))
    if pixels.shape != (len(labels), HEIGHT, WIDTH) or pixels.dtype != np.uint8 or not np.isin(labels, range(3)).all():
        raise ValueError("unexpected gated crop archive")
    counts = Counter(KINDS[int(label)] for label in labels)
    scans = [[pixels[(labels == k) & (groups == name)] for name in np.unique(groups[labels == k])]
             for k in range(len(KINDS))]
    if not args.smoke and any(counts[kind] < 12 or len(books) < 2 for kind, books in zip(KINDS, scans)):
        raise ValueError("each print class needs at least 12 real crops from at least two sources")
    drawn = [[] for _ in KINDS]

    def add(image, kind, _group):
        drawn[KINDS.index(kind)].append(np.asarray(image, dtype=np.uint8))

    add_invented(args.fonts, args.drawn_per_class, add)
    model = PrintNet().to(args.device)
    optim = torch.optim.AdamW(model.parameters(), lr=.0018, weight_decay=.012)
    for epoch in range(args.epochs):
        model.train()
        loader = DataLoader(Views(scans, drawn, args.examples, epoch, args.seed), batch_size=48, shuffle=True,
                            num_workers=args.workers, pin_memory=args.device == "cuda")
        loss_sum = 0.
        for batch, truth in loader:
            logits = model(batch.to(args.device))
            loss = nn.functional.cross_entropy(logits, truth.to(args.device), label_smoothing=.02)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            loss_sum += loss.detach().item()
        print(f"epoch {epoch + 1} of {args.epochs}, training loss {loss_sum / len(loader):.4f}", flush=True)
    model = model.cpu().eval()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "print-kind-v1.onnx"
    sample = torch.zeros(1, 1, HEIGHT, WIDTH)
    torch.onnx.export(model, sample, path, opset_version=17, dynamo=False, input_names=["strips"],
                      output_names=["logits"], dynamic_axes={"strips": {0: "count"}, "logits": {0: "count"}})
    raw = path.read_bytes()
    if len(raw) >= MAX_MODEL_BYTES:
        raise ValueError("export exceeds the size cap")
    import onnxruntime

    session = onnxruntime.InferenceSession(raw, providers=["CPUExecutionProvider"])
    reference = torch.randn(4, 1, HEIGHT, WIDTH)
    with torch.inference_mode():
        expected = model(reference).numpy()
    np.testing.assert_allclose(session.run(None, {"strips": reference.numpy()})[0], expected, atol=1e-4, rtol=1e-4)
    (args.out / "model.json").write_text(json.dumps({
        "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "seed": args.seed,
        "classes": KINDS, "epochs": args.epochs, "augmentation_views": args.examples * args.epochs,
        "real_crops": counts, "real_source_groups": {kind: len(group) for kind, group in zip(KINDS, scans)},
        "drawn_crops_per_kind": args.drawn_per_class, "views_per_kind_and_source": args.examples * args.epochs // 6,
        "device": torch.cuda.get_device_name(0) if args.device == "cuda" else args.device,
        "smoke": args.smoke,
    }, indent=2) + "\n")
    print("exported",len(raw),"bytes",flush=True)


if __name__ == "__main__":
    main()
