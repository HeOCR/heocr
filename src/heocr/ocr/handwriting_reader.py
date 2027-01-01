"""The handwriting line reader, heocr-reader-handwriting v1.7: ONNX Runtime, NumPy and Pillow only.

The model is HeOCR's handwriting recogniser (an HTR-VT network with a CTC output, its matrix weights stored in 8
bits). This module reads one line image with it. For the same image, model, alphabet and priors it returns the same
text as the training-side torch reader, and the same confidence bit for bit:

- preprocessing: grayscale, height 64 bilinear, width rule of `line_tensor`,
  `1 - x / 255` in float32;
- three width scales (1.0, 0.9, 1.1); the scale whose emitting-frame greedy
  confidence is strictly highest wins, so ties keep the earlier scale;
- CTC prefix beam search (beam 12, top-k 8) fused with a six-gram character LM
  (weight 0.25, length bonus 0.6, stupid backoff 0.4) and a soft word unigram
  prior (weight 0.10) looked up in logical order;
- the winning reading is returned in logical order, as a right-to-left line (`logical_with_order`).

Float details that matter for exactness. Beam scores are accumulated in Python
floats from float32 log-probabilities, as in the reference. The greedy
confidence is computed as torch computes it on CPU: float32 `exp` is the SLEEF
`expf_u10` algorithm (emulated here with exactly rounded float32 FMAs), and the
float32 mean is torch's cascade sum (4-lane vectors, 4-way ILP) divided by the
count in float32. NumPy's own `exp` and `mean` differ in the last bits, which
can flip the scale choice when two scales score within an ulp.

The beam search and the character and word scoring algorithms derive from Mishkefet
(https://github.com/itayinbarr/heb-ocr, commit 19b7c158), which is MIT
licensed:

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

import gzip
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

HEIGHT = 64
MAX_WIDTH = 2048
MIN_WIDTH = 4
STRIDE = 4
SCALES = (1.0, 0.9, 1.1)
BEAM_WIDTH = 12
TOP_K = 8
LM_WEIGHT = 0.25
LENGTH_BONUS = 0.6
WORD_WEIGHT = 0.10
LM_ORDER = 6
BLANK = 0
PRIORS_FORMAT = 'heocr-handwriting-decoder-priors'
PRIORS_VERSION = 1
NEG_INF = float('-inf')

# Hebrew single-letter particles: word-prior backoff only (never segmentation).
WORD_PREFIXES = 'בהוכלמש'

_F32 = np.float32


# --- preprocessing -------------------------------------------------------------

def line_width(width: int, height: int, scale: float) -> int:
    """Model input width for an image of this size at one width scale."""
    if width < 1 or height < 1:
        raise ValueError('Expected a non-empty image')
    raw_width = (width * HEIGHT + height - 1) // height
    return min(MAX_WIDTH, max(MIN_WIDTH, (round(raw_width * scale) + 3) // 4 * 4))


def line_pixels(image: Image.Image, scale: float) -> np.ndarray:
    """[1, 1, 64, width] float32, ink high, as the reference `line_tensor`."""
    width = line_width(image.width, image.height, scale)
    gray = image.convert('L').resize((width, HEIGHT), Image.Resampling.BILINEAR)
    return (1 - np.asarray(gray, dtype=np.float32) / 255)[None, None]


# --- torch-exact float32 helpers for the greedy confidence -------------------------

def _fma32(a, b, c) -> np.ndarray:
    """Exactly rounded float32 fused multiply-add.

    a*b of two float32 values is exact in float64. The float64 sum p + c can
    only round differently from the exact value when it lands exactly on a
    float32 rounding midpoint; TwoSum recovers the sign of the lost part.
    """
    a = np.asarray(a, np.float32).astype(np.float64)
    b = np.asarray(b, np.float32).astype(np.float64)
    c = np.asarray(c, np.float32).astype(np.float64)
    p = a * b
    s = p + c
    bp = s - p
    err = (p - (s - bp)) + (c - bp)
    r = s.astype(np.float32)
    r64 = r.astype(np.float64)
    up = r64 < s
    other = np.where(up, np.nextafter(r, _F32(np.inf)), np.nextafter(r, _F32(-np.inf)))
    other64 = other.astype(np.float64)
    tie = (r64 != s) & (np.abs(s - r64) == np.abs(other64 - s))
    fix = tie & (err != 0) & ((err > 0) == (other64 > r64))
    return np.where(fix, other, r).astype(np.float32)


_R_LN2F = _F32(1.442695040888963407359924681001892137426645954152985934135449406931)
_L2UF = _F32(0.693145751953125)
_L2LF = _F32(1.428606765330187045e-06)
_EXP_POLY = tuple(_F32(v) for v in (
    0.000198527617612853646278381, 0.00139304355252534151077271, 0.00833336077630519866943359,
    0.0416664853692054748535156, 0.166666671633720397949219, 0.5))


def torch_expf(d: np.ndarray) -> np.ndarray:
    """float32 exp as torch computes it on CPU (SLEEF expf_u10 with FMA)."""
    d = np.asarray(d, np.float32)
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        q = np.rint(d * _R_LN2F).astype(np.float32)
        s = _fma32(q, -_L2UF, d)
        s = _fma32(q, -_L2LF, s)
        u = _EXP_POLY[0]
        for coef in _EXP_POLY[1:]:
            u = _fma32(u, s, coef)
        u = _F32(1.0) + _fma32(s * s, u, s)
        q_int = np.clip(np.nan_to_num(q), -300, 300).astype(np.int32)
        u = np.ldexp(u, q_int).astype(np.float32)
        u = np.where(d < -104, _F32(0), u)
        u = np.where(d > 104, _F32(np.inf), u)
    return u.astype(np.float32)


def _cascade(rows: list, zero: np.ndarray) -> np.ndarray:
    """torch's multi_row_sum: four accumulation levels, at least 16 rows each."""
    size = len(rows)
    ceil_log2 = 0 if size <= 1 else (size - 1).bit_length()
    level_power = max(4, ceil_log2 // 4)
    level_step = 1 << level_power
    level_mask = level_step - 1
    acc = [zero.copy() for _ in range(4)]
    i = 0
    while i + level_step <= size:
        for _ in range(level_step):
            acc[0] = acc[0] + rows[i]
            i += 1
        for j in range(1, 4):
            acc[j] = acc[j] + acc[j - 1]
            acc[j - 1] = zero.copy()
            if i & (level_mask << (j * level_power)):
                break
    while i < size:
        acc[0] = acc[0] + rows[i]
        i += 1
    for j in range(1, 4):
        acc[0] = acc[0] + acc[j]
    return acc[0]


def _row_sum(units: list, lanes: int) -> np.ndarray:
    """torch's row_sum: 4-way interleaved partial sums over vectors of `lanes`."""
    ilp = len(units) // 4
    zero = np.zeros((4, lanes), np.float32)
    partial = _cascade([np.stack(units[r * 4:(r + 1) * 4]) for r in range(ilp)], zero) if ilp else zero
    total = partial[0].copy()
    for i in range(ilp * 4, len(units)):
        total = total + units[i]
    for k in range(1, 4):
        total = total + partial[k]
    return total


def torch_mean32(x: np.ndarray) -> np.float32:
    """float32 mean of a 1-D array as torch computes it on CPU (cascade sum, then / n)."""
    x = np.asarray(x, np.float32)
    n = len(x)
    lanes = 4
    if n >= lanes:
        vectors = n // lanes
        vector_sum = _row_sum([x[i * lanes:(i + 1) * lanes] for i in range(vectors)], lanes)
        total = _F32(0)
        for k in range(vectors * lanes, n):
            total = _F32(total + x[k])
        for lane in range(lanes):
            total = _F32(total + vector_sum[lane])
    else:
        total = _row_sum([x[i:i + 1] for i in range(n)], 1)[0]
    return _F32(_F32(total) / _F32(n))


def greedy_confidence(logprobs: np.ndarray) -> float:
    """Mean best-path probability over the frames that emit a character (0.0 if none)."""
    best = logprobs.argmax(axis=-1)
    probs = torch_expf(logprobs).max(axis=-1)
    keep = [j for j, idx in enumerate(best.tolist())
            if idx != BLANK and (j == 0 or idx != int(best[j - 1]))]
    return float(torch_mean32(probs[keep])) if keep else 0.0


# --- priors ----------------------------------------------------------------------

class CharNGramLM:
    """Character n-gram counts queried as log P(char | context) with stupid backoff."""

    def __init__(self, order: int, backoff: float, total: int, counts: list[dict]):
        self.order = order
        self.backoff = backoff
        self.total = total
        self.counts = counts
        self._log_backoff = math.log(backoff)
        self._cache: dict[tuple[str, str], float] = {}

    def logprob(self, context: str, char: str) -> float:
        context = context[-(self.order - 1):]
        key = (context, char)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        score = None
        penalty = 0.0
        for length in range(len(context), -1, -1):
            prefix = context[len(context) - length:] if length else ''
            numerator = self.counts[length + 1].get(prefix + char, 0)
            if numerator:
                denominator = self.counts[length].get(prefix, 0) if length else self.total
                if denominator:
                    score = penalty + math.log(numerator / denominator)
                    break
            penalty += self._log_backoff
        if score is None:
            score = penalty + math.log(1.0 / max(self.total, 1))
        self._cache[key] = score
        return score


class WordPrior:
    """Word unigram prior: bonus over the OOV floor, never negative, looked up in logical order."""

    def __init__(self, counts: dict, total: int, oov_logprob: float, prefix_discount: float,
                 logical: Callable[[str], str]):
        self.counts = counts
        self.total = total
        self.oov_logprob = oov_logprob
        self.prefix_discount = prefix_discount
        self.logical = logical
        self._cache: dict[str, float] = {}

    def _logprob(self, word: str) -> float:
        if not word:
            return 0.0
        count = self.counts.get(word, 0)
        if count:
            return math.log(count / self.total)
        if len(word) > 2 and word[0] in WORD_PREFIXES and self.counts.get(word[1:], 0):
            return math.log(self.counts[word[1:]] / self.total) + self.prefix_discount
        return self.oov_logprob

    def bonus(self, visual_word: str) -> float:
        hit = self._cache.get(visual_word)
        if hit is None:
            hit = max(0.0, self._logprob(self.logical(visual_word)) - self.oov_logprob)
            self._cache[visual_word] = hit
        return hit


def _counts(value, name: str) -> dict:
    if not isinstance(value, dict) or not all(
            isinstance(k, str) and type(v) is int and v > 0 for k, v in value.items()):
        raise ValueError(f'Priors: {name} must map strings to positive integers')
    return value


def load_priors(path, logical: Callable[[str], str], sha256: str | None = None):
    """Read v1 gzip JSON. The word total includes tokens below the stored vocabulary cutoff."""
    data = Path(path).read_bytes()
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError('Priors SHA-256 mismatch')
    doc = json.loads(gzip.decompress(data).decode('utf-8'))
    if doc.get('format') != PRIORS_FORMAT or doc.get('version') != PRIORS_VERSION:
        raise ValueError('Unknown priors format')
    char, word = doc['char_lm'], doc['word_prior']
    order = char['order']
    if order != LM_ORDER or len(char['counts']) != order + 1:
        raise ValueError('Expected a six-gram character model')
    char_lm = CharNGramLM(order, float(char['backoff']), int(char['total']),
                          [_counts(c, f'char_lm.counts[{n}]') for n, c in enumerate(char['counts'])])
    word_prior = WordPrior(_counts(word['counts'], 'word_prior.counts'), int(word['total']),
                           float(word['oov_logprob']), float(word['prefix_discount']), logical)
    return char_lm, word_prior


# --- decoding --------------------------------------------------------------------

def _logsumexp(a: float, b: float) -> float:
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    hi, lo = (a, b) if a > b else (b, a)
    return hi + math.log1p(math.exp(lo - hi))


def top_k_indices(logprobs: np.ndarray, k: int) -> np.ndarray:
    """Per-frame indices of the k largest values, descending; equal values by lower index.

    torch.topk leaves the order of equal values to the C++ standard library;
    see README (no ties occur on the parity set).
    """
    return np.argsort(-logprobs, axis=-1, kind='stable')[:, :min(k, logprobs.shape[-1])]


def beam_decode(logprobs: np.ndarray, chars: list[str], char_lm: CharNGramLM, word_prior: WordPrior,
                beam_width: int = BEAM_WIDTH, top_k: int = TOP_K, lm_weight: float = LM_WEIGHT,
                length_bonus: float = LENGTH_BONUS, word_weight: float = WORD_WEIGHT) -> str:
    """CTC prefix beam search with character-LM shallow fusion and a word prior (visual order)."""
    candidates = top_k_indices(logprobs, top_k).tolist()
    frames = logprobs.tolist()  # float32 -> Python float, exactly as float(tensor[i])
    beams: dict[str, list[float]] = {'': [0.0, NEG_INF]}
    for t in range(len(frames)):
        frame = frames[t]
        next_beams: dict[str, list[float]] = {}
        for prefix, (p_blank, p_nonblank) in beams.items():
            p_total = _logsumexp(p_blank, p_nonblank)
            for index in candidates[t]:
                p = frame[index]
                if index == BLANK:
                    entry = next_beams.setdefault(prefix, [NEG_INF, NEG_INF])
                    entry[0] = _logsumexp(entry[0], p_total + p)
                    continue
                char = chars[index]
                if prefix and char == prefix[-1]:
                    entry = next_beams.setdefault(prefix, [NEG_INF, NEG_INF])
                    entry[1] = _logsumexp(entry[1], p_nonblank + p)
                    extended_from = p_blank
                else:
                    extended_from = p_total
                if extended_from == NEG_INF:
                    continue
                extended = prefix + char
                bonus = lm_weight * char_lm.logprob(prefix, char) + length_bonus
                if word_weight and char == ' ':
                    closed = prefix.rsplit(' ', 1)[-1]
                    if closed:
                        bonus += word_weight * word_prior.bonus(closed)
                entry = next_beams.setdefault(extended, [NEG_INF, NEG_INF])
                entry[1] = _logsumexp(entry[1], extended_from + p + bonus)
        beams = dict(sorted(next_beams.items(), key=lambda kv: _logsumexp(kv[1][0], kv[1][1]),
                            reverse=True)[:beam_width])
        if not beams:
            beams = {'': [0.0, NEG_INF]}

    if word_weight:
        def final(kv):
            score = _logsumexp(kv[1][0], kv[1][1])
            tail = kv[0].rsplit(' ', 1)[-1]
            return score + word_weight * word_prior.bonus(tail) if tail else score
        return max(beams.items(), key=final)[0]
    return max(beams.items(), key=lambda kv: _logsumexp(kv[1][0], kv[1][1]))[0]


# --- reader ----------------------------------------------------------------------

def _check_sha(path: Path, expected: str | None) -> None:
    if expected is None:
        return
    digest = hashlib.sha256()
    with path.open('rb') as fp:
        for block in iter(lambda: fp.read(1 << 20), b''):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f'{path.name}: SHA-256 mismatch')


def load_alphabet(path, sha256: str | None = None) -> list[str]:
    path = Path(path)
    _check_sha(path, sha256)
    alpha = json.loads(path.read_bytes())
    if (not isinstance(alpha, list) or not alpha
            or any(not isinstance(c, str) or len(c) != 1 for c in alpha)
            or alpha != sorted(set(alpha))):
        raise ValueError('Expected a sorted alphabet of single Unicode code points')
    return alpha


class HandwritingLineReader:
    """Read one handwritten Hebrew line image; returns (logical text, greedy confidence)."""

    def __init__(self, model_path, alphabet_path, priors_path, *,
                 logical: Callable[[str], str] | None = None,
                 model_sha256: str | None = None, alphabet_sha256: str | None = None,
                 priors_sha256: str | None = None):
        from heocr._onnx import runtime

        ort = runtime()

        if logical is None:
            from heocr.ocr.bidi import logical_left_to_right, logical_with_order

            # The line is Hebrew: a mark or number at its end stays at its end. The word prior keeps the lookup order it
            # was measured with.
            self.logical, lookup = lambda visual: logical_with_order(visual)[0], logical_left_to_right
        else:
            self.logical = lookup = logical
        model_path = Path(model_path)
        _check_sha(model_path, model_sha256)
        alphabet = load_alphabet(alphabet_path, alphabet_sha256)
        self.chars = ['', *alphabet]
        self.char_lm, self.word_prior = load_priors(priors_path, lookup, priors_sha256)

        options = ort.SessionOptions()
        options.log_severity_level = 3  # errors only: its warnings are about the model file, not the document
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), sess_options=options,
                                            providers=['CPUExecutionProvider'])
        pixels, = self.session.get_inputs()
        logprobs, = self.session.get_outputs()
        if (pixels.name, pixels.type, pixels.shape) != ('pixels', 'tensor(float)', [1, 1, HEIGHT, 'width']):
            raise ValueError('Expected the FP32 dynamic-width ONNX input')
        if logprobs.name != 'logprobs' or logprobs.type != 'tensor(float)' or logprobs.shape[:2] != [1, 'frames']:
            raise ValueError('Expected the FP32 CTC ONNX output')
        if logprobs.shape[2] != len(self.chars):
            raise ValueError('ONNX head size differs from the alphabet')

    def logprobs(self, pixels: np.ndarray) -> np.ndarray:
        """[frames, classes] float32 CTC log-probabilities for one [1, 1, 64, width] input."""
        result, = self.session.run(['logprobs'], {'pixels': pixels})
        frames = max(1, pixels.shape[-1] // STRIDE)
        if result.shape[1] != pixels.shape[-1] // STRIDE:
            raise ValueError('ONNX CTC frame count differs from the CNN stride')
        return result[0, :frames]

    lines_at_once = min(4, max(1, (os.cpu_count() or 1) // 2))  # a page's lines read side by side, each on one thread: more
    # threads on one line would change its scores

    scales = SCALES  # the width scales read per line; a phone's page reader may set (1.0,) to cost a third of the time

    def _scored_scales(self, image: Image.Image, observe_ctc):
        for scale in self.scales:
            logprobs = self.logprobs(line_pixels(image, scale))
            if observe_ctc is not None and scale == 1.:
                observe_ctc(logprobs)
            yield logprobs, greedy_confidence(logprobs)

    def read_scales(self, image: Image.Image, *, observe_ctc=None) -> list[tuple[str, float]]:
        """(visual-order text, confidence) at each width scale, in ``scales`` order."""
        return [(beam_decode(probs, self.chars, self.char_lm, self.word_prior), score)
                for probs, score in self._scored_scales(image, observe_ctc)]

    def read(self, image: Image.Image, *, observe_ctc=None) -> tuple[str, float]:
        from heocr.images import frame_count

        if frame_count(image) != 1:
            raise ValueError('Expected one frame per image')
        # Greedy confidence depends only on the model output. Beam search cannot change which width wins.
        best_score = -1.0
        best = None
        for probs, score in self._scored_scales(image, observe_ctc):
            if score > best_score:  # strict: a tie keeps the earlier scale
                best = probs.copy()  # the next inference may reuse its output buffer
                best_score = score
        text = beam_decode(best, self.chars, self.char_lm, self.word_prior) if best is not None else ''
        return self.logical(text), best_score
