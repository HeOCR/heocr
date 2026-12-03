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

from heocr.ocr.print_kind import HEIGHT, KINDS, MAX_MODEL_BYTES, WIDTH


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
        self.classify = nn.Sequential(nn.AvgPool2d((2, 4)), nn.Flatten(),
                                      nn.Linear(56 * 3 * 6, 64), nn.ReLU(), nn.Dropout(.15), nn.Linear(64, len(KINDS)))

    def forward(self, strips):
        return self.classify(self.features(strips))


def augment(raw, rng):
    image = Image.fromarray(raw)
    if rng.random() < .8:
        image = image.rotate(rng.uniform(-3.1, 3.1), resample=Image.Resampling.BILINEAR, fillcolor=245)
    if rng.random() < .75:
        scale = rng.uniform(.42, 1)
        small = (round(WIDTH * scale), round(HEIGHT * scale))
        image = image.resize(small, Image.Resampling.BILINEAR).resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
    if rng.random() < .55:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(.15, 1.05)))
    pixels = np.asarray(image, dtype=np.float32)
    ink = 255.0 - pixels
    foreground = rng.uniform(.50, 1.16) * ink
    x = np.linspace(-1, 1, WIDTH, dtype=np.float32)
    y = np.linspace(-1, 1, HEIGHT, dtype=np.float32)
    paper = rng.uniform(190, 255) + rng.uniform(-28, 28) * x[None, :] + rng.uniform(-19, 19) * y[:, None]
    if rng.random() < .45:
        paper = paper - rng.uniform(8, 56) * np.exp(-((x - rng.uniform(-.9, .9)) / rng.uniform(.1, .5)) ** 2)[None, :]
    noise = np.random.default_rng(rng.randrange(1 << 32)).normal(0, rng.uniform(0, 5.5), pixels.shape)
    view = 1.0 - np.clip(paper - foreground + noise, 0, 255).astype(np.float32) / 255
    # Scanning orientation is independent of the print class. The visual
    # preflight runs before the OCR reader's existing orientation fix.
    if rng.random() < .30:
        view = view[::-1, ::-1].copy()
    return view[None]


class Views(Dataset):
    def __init__(self, data, examples, epoch, seed):
        self.pixels, self.labels, self.real = data
        self.examples, self.epoch, self.seed = examples, epoch, seed
        self.by_class = [[list(np.flatnonzero((self.labels == kind) & (self.real == real)))
                          for real in (False, True)] for kind in range(len(KINDS))]

    def __len__(self):
        return self.examples

    def __getitem__(self, index):
        rng = random.Random(self.seed + 10000019 * self.epoch + index)
        kind = index % len(KINDS)
        generated, real = self.by_class[kind]
        group = real if real and (not generated or rng.random() < .60) else generated
        return augment(self.pixels[rng.choice(group)], rng), kind


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--examples", type=int, default=4200)
    p.add_argument("--seed", type=int, default=20261203)
    p.add_argument("--workers", type=int, choices=(0, 1, 2, 3), default=3)
    p.add_argument("--smoke", action="store_true", help="allow a synthetic-only plumbing check")
    args = p.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("the GPU pod has no available CUDA device")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    with np.load(args.input, allow_pickle=False) as archive:
        arrays = tuple(archive[k] for k in ("pixels", "labels", "real"))
    pixels, labels, real = arrays
    if pixels.shape != (len(labels), HEIGHT, WIDTH) or pixels.dtype != np.uint8 or not np.isin(labels, range(3)).all():
        raise ValueError("unexpected gated crop archive")
    counts = Counter((KINDS[int(label)], bool(is_real)) for label, is_real in zip(labels, real))
    if not args.smoke and any(counts[kind, True] < 12 for kind in KINDS):
        raise ValueError("each print class needs at least 12 distinct real crops")
    if any(not (labels == kind).any() for kind in range(3)):
        raise ValueError("missing print class")
    model = PrintNet().to(args.device)
    optim = torch.optim.AdamW(model.parameters(), lr=.0018, weight_decay=.012)
    for epoch in range(args.epochs):
        model.train()
        loader = DataLoader(Views(arrays, args.examples, epoch, args.seed), batch_size=72, shuffle=True,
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
        "crops": {f"{kind}:{'real' if flag else 'generated'}": n for (kind, flag), n in counts.items()},
        "device": torch.cuda.get_device_name(0) if args.device == "cuda" else args.device,
        "smoke": args.smoke,
    }, indent=2) + "\n")
    print("exported",len(raw),"bytes",flush=True)


if __name__ == "__main__":
    main()
