"""Train the optional linear lattice model on local, authorized training data.

Each JSON line describes one deskewed sheet in 300 dpi pixel coordinates. See
docs/guide.md for fields. Keep development sheets and other views of them out.
SciPy is needed here only, never by the fitted reader.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import minimize
from scipy.special import expit

from heocr.pdf.numeric_lattice import SCHEMA, Token, direction_features, load, observations, projections


def _fit(rows, penalty):
    if not rows:
        raise ValueError("no supported training examples")
    features, y, weight = (np.asarray(v, dtype=float) for v in zip(*rows))
    if len(set(y)) != 2:
        raise ValueError("training requires both classes for each classifier")
    mean = features.mean(0)
    std = features.std(0) + 0.08
    x = np.column_stack([np.ones(len(y)), np.clip((features - mean) / std, -4, 4)])
    weight /= weight.mean()

    def objective(beta):
        logits = x @ beta
        loss = weight @ (np.logaddexp(0, logits) - y * logits)
        grad = x.T @ (weight * (expit(logits) - y))
        grad[1:] += penalty * beta[1:]
        return loss + 0.5 * penalty * (beta[1:] @ beta[1:]), grad

    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    if not fit.success:
        raise RuntimeError("lattice classifier did not converge")
    return {"mean": mean.tolist(), "std": std.tolist(), "beta": fit.x.tolist()}


def _examples(features, edges, height):
    for (lo, a), (hi, b) in zip(edges, edges[1:]):
        if not lo < hi or not (0 <= a <= 1 and 0 <= b <= 1):
            raise ValueError("expected ascending cuts with confidence in [0, 1]")
        if hi - lo < 0.55 * height or hi >= len(features) - 2 or lo < 2 or min(a, b) < 0.12:
            continue
        # Endpoints are separators. Sample the interior away from uncertain edges.
        for fraction in (0, 1, 0.5, 0.35, 0.65):
            position = round(lo + fraction * (hi - lo))
            yield features[position], int(fraction in (0, 1)), min(a, b)


def train(manifest: Path):
    axes = {"x": [], "y": []}
    direction = []
    seen = set()
    with manifest.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row.get("split") != "train" or type(row.get("rtl")) is not bool:
                raise ValueError("expected training sheets with boolean rtl labels")
            image = (manifest.parent / row["image"]).resolve()
            if image in seen:
                raise ValueError("duplicate training sheet")
            seen.add(image)
            with Image.open(image) as page:
                gray = page.convert("L")
            obs = observations([Token(*v) for v in row["words"]], *gray.size)
            if obs is None:
                raise ValueError("training sheet has too few numbers")
            tokens, numbers, h = obs
            direction.append((direction_features(tokens, numbers, h, *gray.size), row["rtl"], 1))
            for axis, features in zip(axes, projections(gray, numbers, h), strict=True):
                axes[axis].extend(_examples(features, row[axis], h))
    return {"schema": SCHEMA, "direction": _fit(direction, 3.0), **{k: _fit(v, 11.0) for k, v in axes.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.dumps(train(args.manifest), sort_keys=True, allow_nan=False).encode() + b"\n"
    with args.output.open("xb") as output:
        output.write(data)
    digest = sha256(data).hexdigest()
    load(args.output, digest)
    print(digest)


if __name__ == "__main__":
    main()
