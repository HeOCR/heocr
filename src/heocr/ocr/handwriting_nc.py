"""Opt-in non-commercial handwriting line reader: Mishkefet-v1 and its NC derivatives (heocr-reader-handwriting-nc).

Loaded only when the user asks for it (``--hw-nc``). The model files are a download, never bundled: they are licensed
CC BY-NC-SA 4.0 (non-commercial use only), unlike the rest of heocr. The default handwriting path stays HeOCR's own
Apache-2.0 reader (``heocr.ocr.handwriting_reader``).

A local NC bundle (``--hw-nc-bundle``) may instead be in that Apache reader's format (``HTR_FORMAT``): an HTR-VT CTC
model with its alphabet and priors, read by ``HandwritingLineReader`` under the NC licence, with none of the code below.

Model: Mishkefet-v1 by Itay Inbar, https://huggingface.co/itayinbar/Mishkefet-v1 (CC BY-NC-SA 4.0).

The code below is the line-reading part of the Mishkefet reference implementation
(https://github.com/itayinbarr/mishkefet-app, tools/model/reference.py, commit 95884b6), with its file paths made
explicit and its page functions left out. It is MIT licensed:

    MIT License

    Copyright (c) 2026 Itay Inbar

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

LINE_HEIGHT = 64
MIN_WIDTH = 16
MAX_WIDTH = 2560
BLANK = 0
SPACE = 38
TTA_SCALES = (1.0, 0.82, 1.22)
MANUSCRIPT_MIN_CONFIDENCE = 0.80
MANUSCRIPT_PRIOR_WEIGHT = 0.4

DECODE = dict(beam_width=12, top_k=8, lm_weight=0.4, length_bonus=0.6, word_weight=0.2)


# --------------------------------------------------------------------------
# Image primitives. All images are 2-D arrays, uint8 unless stated.
# --------------------------------------------------------------------------

def to_gray(rgb: np.ndarray) -> np.ndarray:
    """ITU-R 601 luma with PIL's fixed-point rounding."""
    if rgb.ndim == 2:
        return rgb.astype(np.uint8)
    r, g, b = (rgb[..., i].astype(np.uint32) for i in range(3))
    return ((r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16).astype(np.uint8)


def round_u8(x: np.ndarray) -> np.ndarray:
    """Round half away from zero, saturate to uint8 (OpenCV saturate_cast)."""
    return np.clip(np.floor(x + 0.5), 0, 255).astype(np.uint8)


def gaussian_kernel(ksize: int, sigma: float) -> np.ndarray:
    """OpenCV getGaussianKernel, including its fixed small-kernel tables."""
    if sigma <= 0:
        fixed = {1: [1.0], 3: [0.25, 0.5, 0.25], 5: [0.0625, 0.25, 0.375, 0.25, 0.0625],
                 7: [0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125]}
        if ksize in fixed:
            return np.array(fixed[ksize])
        sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8
    x = np.arange(ksize) - (ksize - 1) / 2
    k = np.exp(-(x * x) / (2 * sigma * sigma))
    return k / k.sum()


def _pad_index(n: int, r: int, mode: str) -> np.ndarray:
    """Source indices for a signal of length n padded by r on each side."""
    i = np.arange(-r, n + r)
    if n == 1:
        return np.zeros_like(i)
    if mode == "replicate":
        return np.clip(i, 0, n - 1)
    # reflect101: ... 2 1 | 0 1 2 ... n-1 | n-2 n-3 ...
    period = 2 * (n - 1)
    i = np.mod(i, period)
    return np.where(i >= n, period - i, i)


def convolve_sep(img: np.ndarray, kx: np.ndarray, ky: np.ndarray, border="reflect101") -> np.ndarray:
    """Separable correlation in float64, rows then columns."""
    a = img.astype(np.float64)
    rx, ry = len(kx) // 2, len(ky) // 2
    if rx:
        p = a[:, _pad_index(a.shape[1], rx, border)]
        out = np.zeros_like(a)
        for j, w in enumerate(kx):
            out += w * p[:, j : j + a.shape[1]]
        a = out
    if ry:
        p = a[_pad_index(a.shape[0], ry, border), :]
        out = np.zeros_like(a)
        for j, w in enumerate(ky):
            out += w * p[j : j + a.shape[0], :]
        a = out
    return a


def gaussian_ksize_u8(sigma: float) -> int:
    """OpenCV's kernel size for GaussianBlur(ksize=(0,0)) on 8-bit input."""
    return int(math.floor(sigma * 6 + 1 + 0.5)) | 1


def area_weights(n_src: int, n_dst: int, scale: float) -> np.ndarray:
    """(n_dst, n_src) box-filter weights: dst i covers src [i*scale, (i+1)*scale)."""
    w = np.zeros((n_dst, n_src))
    for i in range(n_dst):
        a, b = i * scale, min((i + 1) * scale, n_src)
        j0, j1 = int(math.floor(a)), int(math.ceil(b))
        for j in range(j0, min(j1, n_src)):
            w[i, j] = min(b, j + 1) - max(a, j)
    s = w.sum(axis=1, keepdims=True)
    return w / np.where(s > 0, s, 1)


def linear_weights(n_src: int, n_dst: int, scale: float) -> np.ndarray:
    """(n_dst, n_src) bilinear weights with half-pixel centres, edges clamped."""
    w = np.zeros((n_dst, n_src))
    for i in range(n_dst):
        f = (i + 0.5) * scale - 0.5
        j = int(math.floor(f))
        f -= j
        if j < 0:
            j, f = 0, 0.0
        if j >= n_src - 1:
            j, f = n_src - 1, 0.0
        w[i, j] += 1 - f
        if f:
            w[i, j + 1] += f
    return w


def resize(img: np.ndarray, new_w: int, new_h: int, mode: str, sx=None, sy=None) -> np.ndarray:
    """Area (shrinking) or linear (enlarging) resize to uint8.

    `sx`, `sy` override the source-per-destination scale, the way OpenCV uses
    1/fx rather than w/new_w when a resize is given as a factor."""
    h, w = img.shape
    sx = w / new_w if sx is None else sx
    sy = h / new_h if sy is None else sy
    make = area_weights if mode == "area" else linear_weights
    wx, wy = make(w, new_w, sx), make(h, new_h, sy)
    return round_u8(wy @ img.astype(np.float64) @ wx.T)


def bicubic_resize_x(gray: np.ndarray, new_w: int) -> np.ndarray:
    """Horizontal-only resize, PIL BICUBIC (a = -0.5, support widened when shrinking)."""
    h, w = gray.shape
    scale = w / new_w
    fscale = max(scale, 1.0)
    support = 2.0 * fscale

    def cubic(x):
        x = abs(x)
        if x < 1:
            return ((1.5 * x - 2.5) * x) * x + 1
        if x < 2:
            return ((-0.5 * x + 2.5) * x - 4) * x + 2
        return 0.0

    wt = np.zeros((new_w, w))
    for i in range(new_w):
        centre = (i + 0.5) * scale
        lo = max(int(centre - support + 0.5), 0)
        hi = min(int(centre + support + 0.5), w)
        ks = np.array([cubic((j - centre + 0.5) / fscale) for j in range(lo, hi)])
        if ks.sum():
            ks /= ks.sum()
        wt[i, lo:hi] = ks
    return round_u8(gray.astype(np.float64) @ wt.T)


def blur_large(gray: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur of an 8-bit image with OpenCV's kernel size, as uint8.

    Exact rather than approximated at reduced resolution: page binarization
    turned out to be sensitive to a level or two of background error, which
    moved line boxes."""
    k = gaussian_kernel(gaussian_ksize_u8(sigma), sigma)
    return round_u8(convolve_sep(gray, k, k))


def percentile(a: np.ndarray, q: float) -> float:
    """numpy's default (linear) percentile."""
    s = np.sort(a.ravel().astype(np.float64))
    pos = q / 100.0 * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))


# --------------------------------------------------------------------------
# Line preprocessing (hebocr.data.transforms.preprocess)
# --------------------------------------------------------------------------

def contrast_normalize(gray: np.ndarray) -> np.ndarray:
    blur = blur_large(gray, max(gray.shape[0] / 8, 3.0)).astype(np.float32)
    flat = gray.astype(np.float32) / np.maximum(blur, np.float32(1e-3))
    lo, hi = percentile(flat, 2), percentile(flat, 98)
    if hi - lo < 1e-6:
        return np.full_like(gray, 255)
    return np.clip((flat.astype(np.float64) - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def preprocess(gray: np.ndarray) -> np.ndarray:
    """uint8 line crop -> float32 (64, W), ink near 1."""
    g = contrast_normalize(gray)
    h, w = g.shape
    scale = LINE_HEIGHT / max(h, 1)
    new_w = max(MIN_WIDTH, min(int(round(w * scale)), MAX_WIDTH))
    g = resize(g, new_w, LINE_HEIGHT, "area" if scale < 1 else "linear")
    return (1.0 - g.astype(np.float32) / np.float32(255.0)).astype(np.float32)


# --------------------------------------------------------------------------
# Line straightening (spec/straighten.md)
# --------------------------------------------------------------------------

STRAIGHTEN_MIN_DEV = 0.15   # fraction of the crop height the centreline must wander to act
STRAIGHTEN_BAND = 2.5       # keep rows within this many ink standard deviations of the line


def otsu_threshold(values: np.ndarray) -> int:
    """Otsu's threshold over uint8 values (first maximum of the between-class variance)."""
    hist = np.bincount(values.ravel(), minlength=256).astype(np.float64)
    p = hist / max(hist.sum(), 1.0)
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (mu[-1] * omega - mu) ** 2 / (omega * (1 - omega))
    return int(np.argmax(np.nan_to_num(sb)))


def line_centerline(gray: np.ndarray):
    """(f, sigma): a weighted quadratic through the ink's vertical centre per column,
    refitted twice without columns far from it (pieces of neighbouring lines);
    sigma is the ink's spread around it. None when there is too little ink."""
    h, w = gray.shape
    flat = contrast_normalize(gray)
    # ink weight: how far below the crop's own Otsu split a pixel is (textured or
    # grey paper must weigh nothing, or the centreline drifts to the crop's middle)
    t = float(otsu_threshold(flat))
    wt = np.clip((t - flat.astype(np.float64)) / max(t, 1.0), 0.0, 1.0)
    col = wt.sum(axis=0)
    ys = np.arange(h, dtype=np.float64)
    keep = col > 0.5
    if keep.sum() < max(8, w * 0.15):
        return None
    xs = np.arange(w, dtype=np.float64)[keep]
    m = (wt * ys[:, None]).sum(axis=0)[keep] / col[keep]
    wk = col[keep]
    coef = None
    for _ in range(2):
        coef = np.polyfit(xs, m, 2, w=np.sqrt(wk))
        res = m - np.polyval(coef, xs)
        rms = math.sqrt(float(np.average(res * res, weights=wk)))
        good = np.abs(res) < max(0.18 * h, 2.5 * rms + 1.0)
        if good.all():
            break
        xs, m, wk = xs[good], m[good], wk[good]
        if len(xs) < 8:
            return None
    f = np.polyval(coef, np.arange(w, dtype=np.float64))
    dy = ys[:, None] - f[None, :]
    sigma = math.sqrt(float((wt * dy * dy).sum() / max(float(wt.sum()), 1e-6)))
    return f, sigma


def straighten_line(gray: np.ndarray) -> np.ndarray:
    """Flatten a tilted or curved line: shift every column so the ink's centreline
    is level, then keep only a band around it (neighbouring lines' ink is cut away).
    A line whose centreline wanders less than STRAIGHTEN_MIN_DEV of the height is
    returned unchanged."""
    h, w = gray.shape
    fit = line_centerline(gray)
    if fit is None:
        return gray
    f, sigma = fit
    dev = f - f.mean()
    if np.abs(dev).max() < STRAIGHTEN_MIN_DEV * h:
        return gray
    pad = int(math.ceil(float(np.abs(dev).max())))
    H = h + 2 * pad
    out = np.full((H, w), 255.0)
    ys = np.arange(H, dtype=np.float64)
    for x in range(w):
        src = ys - pad + dev[x]
        ok = (src >= 0) & (src <= h - 1)
        s_ = src[ok]
        i0 = np.floor(s_).astype(np.int64)
        i1 = np.minimum(i0 + 1, h - 1)
        a = s_ - i0
        out[ok, x] = gray[i0, x] * (1 - a) + gray[i1, x] * a
    c = float(f.mean()) + pad
    band = max(STRAIGHTEN_BAND * sigma, 0.22 * h)
    top, bot = int(max(0.0, c - band)), int(min(float(H), c + band + 1))
    return round_u8(out[top:bot])


def tta_view(gray: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return gray
    return bicubic_resize_x(gray, max(8, int(gray.shape[1] * scale)))


# --------------------------------------------------------------------------
# Model: ONNX backbone + head applied here
# --------------------------------------------------------------------------

def read_head(path) -> tuple[np.ndarray, np.ndarray]:
    raw = Path(path).read_bytes()
    assert raw[:4] == b"MKH1"
    classes, dim = struct.unpack("<II", raw[4:12])
    w = np.frombuffer(raw, "<f4", classes * dim, 12).reshape(classes, dim)
    b = np.frombuffer(raw, "<f4", classes, 12 + classes * dim * 4)
    return w.astype(np.float32), b.astype(np.float32)


def log_softmax(z: np.ndarray) -> np.ndarray:
    m = z.max(axis=-1, keepdims=True)
    return z - m - np.log(np.exp(z - m).sum(axis=-1, keepdims=True))


class Model:
    def __init__(self, backbone, head):
        from heocr._onnx import runtime

        ort = runtime()

        backbone = str(backbone)
        options = ort.SessionOptions()
        options.log_severity_level = 3  # errors only: its warnings are about the model file, not the document
        self.session = ort.InferenceSession(str(backbone), options, providers=["CPUExecutionProvider"])
        self.w, self.b = read_head(head)

    def features(self, image: np.ndarray) -> np.ndarray:
        """(64, W) float32 -> (W // 4, 512)."""
        x = image[None, None, :, :].astype(np.float32)
        return self.session.run(None, {"image": x})[0][0]

    def logprobs(self, image: np.ndarray, head=None) -> np.ndarray:
        w, b = head if head is not None else (self.w, self.b)
        f = self.features(image).astype(np.float32)
        return log_softmax(f @ w.T + b).astype(np.float32)


# --------------------------------------------------------------------------
# Language models (binary formats, spec/lm-format.md)
# --------------------------------------------------------------------------

class CharLM:
    def __init__(self, path):
        raw = Path(path).read_bytes()
        assert raw[:4] == b"MKL1"
        self.order, = struct.unpack_from("<I", raw, 4)
        self.log_backoff, self.log_floor, self.scale = struct.unpack_from("<fff", raw, 8)
        n = struct.unpack_from(f"<{self.order}I", raw, 24)
        off = 24 + 4 * self.order
        self.child = []
        for k in range(self.order - 1):
            self.child.append(np.frombuffer(raw, "<u4", n[k] + 1, off))
            off += 4 * (n[k] + 1)
        self.lp = []
        for k in range(self.order):
            self.lp.append(np.frombuffer(raw, "<u2", n[k], off))
            off += 2 * n[k]
        self.ch = []
        for k in range(self.order):
            self.ch.append(np.frombuffer(raw, "u1", n[k], off))
            off += n[k]
        self.log_backoff = float(np.float32(self.log_backoff))
        self.log_floor = float(np.float32(self.log_floor))
        self.scale = float(np.float32(self.scale))

    def _find(self, gram) -> int:
        """Node index of `gram` (charset indices) at level len(gram), or -1."""
        lo, hi = 0, len(self.ch[0])
        node = -1
        for depth, c in enumerate(gram):
            if depth:
                lo, hi = int(self.child[depth - 1][node]), int(self.child[depth - 1][node + 1])
            arr = self.ch[depth]
            i = lo + int(np.searchsorted(arr[lo:hi], c))
            if i >= hi or arr[i] != c:
                return -1
            node = i
        return node

    def logprob(self, context, c: int) -> float:
        context = list(context)[-(self.order - 1):]
        penalty = 0.0
        for length in range(len(context), -1, -1):
            gram = context[len(context) - length:] + [c]
            node = self._find(gram)
            if node >= 0:
                q = int(self.lp[len(gram) - 1][node])
                if q != 65535:
                    return penalty - q / self.scale
            penalty += self.log_backoff
        return penalty + self.log_floor


PREFIX_LETTERS = "בהוכלמש"


class WordLM:
    def __init__(self, path, chars):
        raw = Path(path).read_bytes()
        assert raw[:4] == b"MKW1"
        n, = struct.unpack_from("<I", raw, 4)
        self.oov, self.discount, self.scale = (float(np.float32(v)) for v in struct.unpack_from("<fff", raw, 8))
        off = 24
        self.offsets = np.frombuffer(raw, "<u4", n + 1, off)
        off += 4 * (n + 1)
        self.lp = np.frombuffer(raw, "<u2", n, off)
        off += 2 * n
        self.blob = raw[off:]
        self.n = n
        self.prefixes = {chars.index(c) for c in PREFIX_LETTERS}

    def _get(self, word: bytes) -> float | None:
        lo, hi = 0, self.n
        while lo < hi:
            mid = (lo + hi) // 2
            w = self.blob[self.offsets[mid]: self.offsets[mid + 1]]
            if w < word:
                lo = mid + 1
            else:
                hi = mid
        if lo < self.n and self.blob[self.offsets[lo]: self.offsets[lo + 1]] == word:
            return -int(self.lp[lo]) / self.scale
        return None

    def logprob(self, word) -> float:
        if not word:
            return 0.0
        key = bytes(word)
        hit = self._get(key)
        if hit is not None:
            return hit
        if len(key) > 2 and key[0] in self.prefixes:
            rest = self._get(key[1:])
            if rest is not None:
                return rest + self.discount
        return self.oov

    def bonus(self, word) -> float:
        return max(0.0, self.logprob(word) - self.oov)


def charset(path) -> list[str]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# CTC decoding (hebocr.decode)
# --------------------------------------------------------------------------

NEG_INF = float("-inf")


def lse(a: float, b: float) -> float:
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    hi, lo = (a, b) if a > b else (b, a)
    return hi + math.log1p(math.exp(lo - hi))


def greedy(logprobs: np.ndarray) -> list[int]:
    out, prev = [], None
    for idx in logprobs.argmax(axis=-1).tolist():
        if idx != prev and idx != BLANK:
            out.append(idx)
        prev = idx
    return out


def confidence(logprobs: np.ndarray, emitting_only: bool) -> float:
    if len(logprobs) == 0:
        return 0.0
    best = logprobs.argmax(axis=-1)
    probs = np.exp(logprobs.max(axis=-1).astype(np.float64))
    if not emitting_only:
        return float(probs.mean())
    keep = [j for j in range(len(best)) if best[j] != BLANK and (j == 0 or best[j] != best[j - 1])]
    return float(probs[keep].mean()) if keep else 0.0


def topk_desc(row: np.ndarray, k: int) -> list[int]:
    """Indices of the k largest values, largest first, ties to the lower index."""
    order = np.lexsort((np.arange(len(row)), -row.astype(np.float64)))
    return order[:k].tolist()


def beam_search(logprobs: np.ndarray, lm: CharLM | None, words: WordLM | None,
                beam_width=12, top_k=8, lm_weight=0.4, length_bonus=0.6, word_weight=0.2) -> list[int]:
    """CTC prefix beam search. Prefixes are tuples of class indices.

    Mirrors hebocr.decode.beam_decode exactly, including dict insertion order
    as the tie-break of the stable sort."""
    beams: dict[tuple, list[float]] = {(): [0.0, NEG_INF]}
    for t in range(logprobs.shape[0]):
        frame = logprobs[t]
        cands = topk_desc(frame, min(top_k, frame.shape[0]))
        nxt: dict[tuple, list[float]] = {}
        for prefix, (pb, pnb) in beams.items():
            ptot = lse(pb, pnb)
            for c in cands:
                p = float(frame[c])
                if c == BLANK:
                    e = nxt.setdefault(prefix, [NEG_INF, NEG_INF])
                    e[0] = lse(e[0], ptot + p)
                    continue
                if prefix and prefix[-1] == c:
                    e = nxt.setdefault(prefix, [NEG_INF, NEG_INF])
                    e[1] = lse(e[1], pnb + p)
                    src = pb
                else:
                    src = ptot
                if src == NEG_INF:
                    continue
                ext = prefix + (c,)
                bonus = (lm_weight * lm.logprob(prefix, c) + length_bonus) if lm is not None else 0.0
                if words is not None and word_weight and c == SPACE:
                    closed = last_word(prefix)
                    if closed:
                        bonus += word_weight * words.bonus(closed)
                e = nxt.setdefault(ext, [NEG_INF, NEG_INF])
                e[1] = lse(e[1], src + p + bonus)
        ranked = sorted(nxt.items(), key=lambda kv: lse(kv[1][0], kv[1][1]), reverse=True)
        beams = dict(ranked[:beam_width]) or {(): [0.0, NEG_INF]}

    def final(kv):
        s = lse(kv[1][0], kv[1][1])
        if words is not None and word_weight:
            tail = last_word(kv[0])
            if tail:
                s += word_weight * words.bonus(tail)
        return s

    return list(max(beams.items(), key=final)[0])


def last_word(prefix) -> tuple:
    """The characters after the last space (Python's rsplit(" ", 1)[-1])."""
    for i in range(len(prefix) - 1, -1, -1):
        if prefix[i] == SPACE:
            return tuple(prefix[i + 1:])
    return tuple(prefix)


# --------------------------------------------------------------------------
# Reading lines
# --------------------------------------------------------------------------

def _restore_letters(best: str, views: list[str]) -> str:
    """Recover isolated omissions supported by both other manuscript views."""
    from difflib import SequenceMatcher

    if not best.strip() or len(views) != 3 or any(not s.strip() or len(s) > 256 for s in views):
        return best
    others = [s for s in views if s != best]
    if len(others) != 2:
        return best

    def additions(text):
        found, conflicts = set(), set()
        for tag, i, j, start, end in SequenceMatcher(None, best, text, autojunk=False).get_opcodes():
            if tag == "equal":
                continue
            if tag != "insert" or end != start + 1 or not "א" <= text[start] <= "ת":
                conflicts.update(range(i, j + 1))
                continue
            # Match the same gap, including word and line boundaries. Never
            # introduce a standalone word, change a digit or replace text.
            left, right = best[max(0, i - 1):i], best[i:i + 1]
            if left != text[max(0, start - 1):start] or right != text[end:end + 1]:
                continue
            if any("א" <= ch <= "ת" for ch in left + right):
                found.add((i, text[start]))
        return found, conflicts

    first, left_conflicts = additions(others[0])
    second, right_conflicts = additions(others[1])
    conflicts = left_conflicts & right_conflicts
    result = best
    for i, letter in sorted(first & second, reverse=True):
        # If both alternatives also dispute the word itself, an isolated
        # insertion can splice incompatible readings into a third spelling.
        start = best.rfind(" ", 0, i) + 1
        end = best.find(" ", i)
        if not any(start <= k and (end < 0 or k <= end) for k in conflicts):
            result = result[:i] + letter + result[i:]
    return result


def _restore_manuscript_marks(best: str, views: list[str]) -> str:
    """Restore an observed single mark at an unambiguous gap in a Hebrew word."""
    from difflib import SequenceMatcher

    marks = {"'", '"', "׳", "״"}
    if (not best.strip() or len(best) > 256 or len(views) != 3
            or any(not s.strip() or len(s) > 256 for s in views)):
        return best
    proposals = {}
    for text in views:
        if text == best or marks.isdisjoint(text):
            continue
        for tag, i, _, k, end in SequenceMatcher(None, best, text, autojunk=False).get_opcodes():
            if tag != "insert" or end != k + 1 or text[k] not in marks:
                continue
            # Require the same two neighbors, including the line boundary.
            if not i or not k or best[i - 1] != text[k - 1] or best[i:i + 1] != text[end:end + 1]:
                continue
            start = best.rfind(" ", 0, i) + 1
            word = best[start:].split(" ", 1)[0]
            if len(word) < 2 or not all("א" <= c <= "ת" for c in word):
                continue
            proposals.setdefault(start, set()).add((i, text[k]))

    result = best
    for start in sorted(proposals, reverse=True):
        if len(proposals[start]) != 1:
            continue
        (i, mark), = proposals[start]
        # Only a single mark may trail a word. Never add an opening quote.
        if i > start and (mark in {"'", "׳"} or "א" <= best[i:i + 1] <= "ת"):
            result = result[:i] + mark + result[i:]
    return result


class Reader:
    def __init__(self, model: Model, chars: list[str], lm: CharLM | None, words: WordLM | None, tta=3,
                 *, half_char_lm: bool = False):
        self.model = model
        self.chars = chars
        self.lm = lm
        self.words = words
        self.tta = tta
        self.decode = DECODE | {"lm_weight": DECODE["lm_weight"] / 2} if half_char_lm else DECODE

    def text(self, labels) -> str:
        return "".join(self.chars[i] for i in labels)

    def _balance_letters(self, lp: np.ndarray) -> np.ndarray:
        """Discount the character model's unigram prior within Hebrew letters."""
        letters = [i for i, char in enumerate(self.chars) if len(char) == 1 and "א" <= char <= "ת"]
        if len(letters) < 2:
            return lp
        rows = np.flatnonzero(np.isin(lp.argmax(axis=1), letters))
        if not len(rows):
            return lp
        prior = np.array([self.lm.logprob((), i) for i in letters])
        index = np.ix_(rows, letters)
        scores = lp[index]
        # Preserve the total probability assigned to letters at each frame.
        adjusted = scores - MANUSCRIPT_PRIOR_WEIGHT * (prior - prior.mean())
        adjusted += (np.logaddexp.reduce(scores, axis=1, keepdims=True)
                     - np.logaddexp.reduce(adjusted, axis=1, keepdims=True))
        balanced = lp.copy()
        balanced[index] = adjusted
        return balanced

    def read_view(self, gray: np.ndarray, head=None, *, manuscript=False):
        lp = self.model.logprobs(preprocess(gray), head)
        decode = self.decode
        if manuscript and self.lm:
            # Confident blanks can mask weak letters when deciding the length bonus.
            confident = confidence(lp, True) >= MANUSCRIPT_MIN_CONFIDENCE
            if not confident:
                decode = decode | {"length_bonus": 0.0}
            if self.words is not None:
                # Keep character context without favoring familiar words.
                scores = self._balance_letters(lp) if confident else lp
                labels = beam_search(scores, self.lm, None, **decode)
                text = self.text(labels)
                if text.strip():
                    return text, lp
                # Preserve the old reading of faint fragments using the same logits.
        labels = beam_search(lp, self.lm, self.words, **decode) if self.lm else greedy(lp)
        return self.text(labels), lp

    def read_line(self, gray: np.ndarray, head=None, *, observe_ctc=None, manuscript=False) -> dict:
        """Best of the TTA views by emitting-frame confidence (hebocr read_tta),
        after straightening a tilted or curved line."""
        gray = straighten_line(gray)
        best_text, best_score, base_lp = "", NEG_INF, None
        views = []
        for scale in TTA_SCALES[: max(1, self.tta)]:
            text, lp = self.read_view(tta_view(gray, scale), head, manuscript=manuscript)
            if manuscript:
                views.append(text)
            if scale == 1.0:
                base_lp = lp
                if observe_ctc is not None:
                    observe_ctc(lp)
            if self.tta <= 1:
                return {"text": text, "confidence": confidence(lp, False)}
            score = confidence(lp, True) if text.strip() else NEG_INF
            if score > best_score:
                best_score, best_text = score, text
        if manuscript:
            best_text = _restore_letters(best_text, views)
            best_text = _restore_manuscript_marks(best_text, views)
        return {"text": best_text, "confidence": confidence(base_lp, False)}


# --------------------------------------------------------------------------
# heocr interface
# --------------------------------------------------------------------------

NC_FILES = ("backbone.fp16.onnx", "head.bin", "charlm.bin", "words.bin", "charset.json")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class NCLineReader:
    """Read one handwritten Hebrew line image with an NC (Mishkefet-format) model.

    ``paths`` maps each name of ``NC_FILES`` to its file and ``sha256`` to its expected SHA-256; a mismatch raises
    before anything is read. ``read`` returns (logical text, all-frame confidence), like
    ``HandwritingLineReader.read``.
    """

    licence = "CC-BY-NC-SA-4.0"

    def __init__(self, paths: dict[str, Path], sha256: dict[str, str], tta: int = 3, *, half_char_lm: bool = False):
        paths = {name: Path(paths[name]) for name in NC_FILES}
        for name in NC_FILES:
            got = _sha256(paths[name])
            if got != sha256[name]:
                raise ValueError(f"{name}: SHA-256 {got} does not match the expected {sha256[name]}")
        chars = charset(paths["charset.json"])
        self.reader = Reader(Model(paths["backbone.fp16.onnx"], paths["head.bin"]), chars,
                             CharLM(paths["charlm.bin"]), WordLM(paths["words.bin"], chars), tta=tta,
                             half_char_lm=half_char_lm)

    def read_manuscript(self, image: Image.Image) -> tuple[str, float]:
        return self.read(image, manuscript=True)

    def read(self, image: Image.Image, *, observe_ctc=None, manuscript=False) -> tuple[str, float]:
        from heocr.images import frame_count

        if frame_count(image) != 1:
            raise ValueError("Expected one frame per image")
        image = ImageOps.exif_transpose(image)
        if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
            rgba = image.convert("RGBA")
            white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            image = Image.alpha_composite(white, rgba)
        gray = to_gray(np.asarray(image.convert("RGB")))
        result = self.reader.read_line(gray, observe_ctc=observe_ctc, manuscript=manuscript)
        return result["text"], float(result["confidence"])


# An NC bundle in the Apache reader's format (HTR-VT CTC ONNX, its alphabet and its character priors), read by
# heocr.ocr.handwriting_reader.HandwritingLineReader under the NC licence. PINS.json says {"format": HTR_FORMAT}.
HTR_FORMAT = "htr-vt-ctc"
HTR_FILES = ("model.onnx", "alphabet.json", "priors.json.gz")


class NCHtrLineReader:
    """Read one handwritten Hebrew line image with an NC model in the Apache reader's format.

    ``paths`` maps each name of ``HTR_FILES`` to its file and ``sha256`` to its expected SHA-256; a mismatch raises
    before anything is read. ``read`` returns (logical text, confidence), like ``HandwritingLineReader.read``.
    """

    licence = "CC-BY-NC-SA-4.0"

    def __init__(self, paths: dict[str, Path], sha256: dict[str, str]):
        from heocr.ocr.handwriting_reader import HandwritingLineReader

        self.reader = HandwritingLineReader(
            Path(paths["model.onnx"]), Path(paths["alphabet.json"]), Path(paths["priors.json.gz"]),
            model_sha256=sha256["model.onnx"], alphabet_sha256=sha256["alphabet.json"],
            priors_sha256=sha256["priors.json.gz"])

    def read(self, image: Image.Image, *, observe_ctc=None) -> tuple[str, float]:
        return self.reader.read(image) if observe_ctc is None else self.reader.read(image, observe_ctc=observe_ctc)


def bundle_format(local: str | Path | None) -> str:
    """The format of an NC bundle: "mishkefet" for the released reader and for PINS.json without a format."""
    path = None if local is None else Path(local) / "PINS.json"
    if path is None or not path.is_file():  # load() reports a missing PINS.json
        return "mishkefet"
    pins = json.loads(path.read_text(encoding="utf-8"))
    return str(pins.get("format", "mishkefet"))


def primary_pin(pins: dict[str, str]) -> str:
    """The pin that names an NC reader in a document's components: its network file."""
    return pins["model.onnx"] if "model.onnx" in pins else pins["backbone.fp16.onnx"]


def load(local: str | Path | None = None, *,
         half_char_lm: bool = False) -> tuple[NCLineReader | NCHtrLineReader, str, dict[str, str]]:
    """(reader, tool label, pins) for --hw-nc: the downloaded heocr-reader-handwriting-nc, or a local NC bundle.

    A local bundle is a folder holding a ``PINS.json`` with ``{"name": ..., "files": {file name: sha256}}`` and the
    files it pins: the five of ``NC_FILES`` (Mishkefet format), or, when PINS.json says ``"format": "htr-vt-ctc"``,
    the three of ``HTR_FILES``. Every file is checked against its pin. ``half_char_lm`` applies only to the
    Mishkefet format, which has a character language model; the other format has none and ignores it (manuscript
    pages ask for it by default). The CLI refuses an explicit --hw-nc-half-char-lm with such a bundle.
    """
    if local is not None:
        folder = Path(local)
        pins = json.loads((folder / "PINS.json").read_text(encoding="utf-8"))
        if pins.get("format") == HTR_FORMAT:
            sha = {name: str(pins["files"][name]).removeprefix("sha256:").lower() for name in HTR_FILES}
            tool = f"local NC handwriting line reader {pins.get('name', '')}".strip()
            return (NCHtrLineReader({name: folder / name for name in HTR_FILES}, sha), tool,
                    {role: f"sha256:{digest}" for role, digest in sha.items()})
        if pins.get("format", "mishkefet") != "mishkefet":
            raise ValueError("Unknown NC bundle format")
    from heocr.models import HANDWRITING_NC, HANDWRITING_NC_FILES, HANDWRITING_NC_VERSION, locate

    if local is None:
        paths = {role: locate(model) for role, model in HANDWRITING_NC_FILES.items()}
        sha = {role: model.sha256 for role, model in HANDWRITING_NC_FILES.items()}
        tool = f"{HANDWRITING_NC} {HANDWRITING_NC_VERSION}"
    else:
        folder = Path(local)
        pins = json.loads((folder / "PINS.json").read_text(encoding="utf-8"))
        sha = {name: str(pins["files"][name]).removeprefix("sha256:").lower() for name in NC_FILES}
        paths = {name: folder / name for name in NC_FILES}
        tool = f"local NC handwriting line reader {pins.get('name', '')}".strip()
    return NCLineReader(paths, sha, half_char_lm=half_char_lm), tool, {role: f"sha256:{digest}" for role, digest in sha.items()}
