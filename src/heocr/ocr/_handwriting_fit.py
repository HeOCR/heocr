"""A CTC update to the final projection of a frozen handwriting reader."""

from __future__ import annotations

import numpy as np


def adjusted(logprobs, features, change):
    """Softmax is invariant to the frame constant already subtracted by the base."""
    scores = logprobs + features @ change[:-1] + change[-1]
    scores -= scores.max(axis=1, keepdims=True)
    return scores - np.log(np.exp(scores).sum(axis=1, keepdims=True))


def _forward(emissions, symbols):
    # A path may stay, advance one, or skip a blank between *different* letters.
    # Start before frame zero in the first blank. Include this frame's emission.
    skip = (symbols[2:] != 0) & (symbols[2:] != symbols[:-2])
    previous = np.full(len(symbols), -np.inf)
    previous[0] = 0
    result = np.empty_like(emissions, dtype=np.float64)
    for row, frame in zip(result, emissions):
        row[0] = previous[0]
        np.logaddexp(previous[1:], previous[:-1], out=row[1:])
        np.logaddexp(row[2:], previous[:-2], out=row[2:], where=skip)
        row += frame
        previous = row
    return result


def _gradient(lp, target):
    """Derivative of the negative log probability per target character, wrt logits."""
    symbols = np.zeros(2 * len(target) + 1, dtype=np.intp)
    symbols[1::2] = target
    emissions = lp[:, symbols]
    left = _forward(emissions, symbols)
    total = np.logaddexp(*left[-1, -2:])
    if not np.isfinite(total):
        raise ValueError("Corrected text cannot be aligned to this line")
    right = _forward(emissions[::-1, ::-1], symbols[::-1])[::-1, ::-1]
    # Each direction includes the current frame. Sum the posterior over all
    # occurrences of the same letter (including every blank) before subtracting.
    posterior = np.exp(left + right - emissions - total)
    grad = np.exp(lp)
    np.subtract.at(grad, (np.arange(len(lp))[:, None], symbols), posterior)
    return grad / len(target)


def fit(lines):
    """One zero-initialized linear residual, including a bias row. No base gradients."""
    first, features, _ = lines[0]
    change = np.zeros((features.shape[1] + 1, first.shape[1]), dtype=np.float32)
    first_moment = np.zeros_like(change)
    second_moment = np.zeros_like(change)
    rng = np.random.default_rng(20261231)
    step = 0
    for _ in range(18):
        order = rng.permutation(len(lines))
        for start in range(0, len(lines), 8):
            batch = order[start:start + 8]
            grad = np.zeros_like(change)
            for i in batch:
                lp, x, target = lines[i]
                delta = _gradient(adjusted(lp, x, change), target)
                grad[:-1] += x.T @ delta
                grad[-1] += delta.sum(axis=0)
            grad /= len(batch)
            # Adam, with bias correction.
            step += 1
            first_moment += .1 * (grad - first_moment)
            second_moment += .001 * (grad * grad - second_moment)
            scale = np.sqrt(second_moment / (1 - .999 ** step)) + 1e-8
            change -= (.005 / (1 - .9 ** step)) * first_moment / scale
    if not np.isfinite(change).all():
        raise ValueError("Could not fit a finite handwriting update")
    return change
