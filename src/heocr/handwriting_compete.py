"""Competition between ordinary OCR and original or straightened handwriting.

Compare readings in source coordinates. Scores are heuristic. Audit signals
contain aggregate measures only.
"""
from __future__ import annotations

import math
from collections import Counter
from copy import copy
from dataclasses import replace

import numpy as np

from heocr.contract import time_up


MIN_CONFIDENT = 5


class Evidence:
    """Consume the base-scale CTC output during decoding, without storing logits. ``read`` may be called from several
    threads, as often at once as the reader itself allows (``handwriting_page.lines_at_once``)."""

    def __init__(self, reader):
        self.reader = self.reads_with = reader
        self.entropy = []
        self.notebook = ()

    def observe(self, lp):
        p = np.exp(lp)
        self.entropy.append(float(-(p * np.maximum(lp, -100)).sum(axis=1).mean() / math.log(lp.shape[1])))

    def read(self, image):
        return self.reader.read(image, observe_ctc=self.observe)


def _same_row(note, band):
    """The response band may add horizontal margins. Check vertical overlap along the two traces, not just their boxes."""
    left, _, right, _ = note.bbox
    start, _, end, _ = band.bbox
    if left < start or right > end or right <= left:
        return False
    probes = [left, (left + right) / 2, right]

    def edges(line):
        n = len(line.baseline)
        return [np.interp(probes, *zip(*side)) for side in (line.boundary[:n], line.boundary[n:][::-1])]

    top, bottom = edges(note)
    upper, lower = edges(band)
    overlap = np.minimum(bottom, lower) - np.maximum(top, upper)
    return bool(np.all(overlap >= .60 * np.maximum(bottom - top, lower - upper)))


def notebook_rows(gray, segmenter, lines, notebook, stop):
    """One-to-one matches only, and never substitute a different crop where a worksheet could win.

    Even if every line were confident, at most Y rows pass the ink test individually. For any subset,
    judge_rows promotes the rest only by strict majority. With Y > 0 at most 2*Y - 1 rows could vote yes.
    With Y == 0 no row can vote yes. Otherwise wait until too few rows can still reach MIN_CONFIDENT.
    Return the matches and how many non-confident readings are needed before using any of them.
    """
    from heocr.ocr.writing_ink import can_be_handwriting

    pairs = [(i, j) for i, line in enumerate(lines) for j, (note, _) in enumerate(notebook)
             if _same_row(note.line, line)]
    bands = Counter(i for i, _ in pairs)
    notes = Counter(j for _, j in pairs)
    matches = {i: notebook[j] for i, j in pairs if bands[i] == notes[j] == 1 and notebook[j][0].text}
    if not matches:
        return {}, 0
    yes = 0
    for line in lines:
        if stop():
            return {}, 0
        crop = segmenter.crop(gray, line)
        if crop is not None and can_be_handwriting(crop):
            yes += 1
            if 2 * yes > MIN_CONFIDENT:
                return matches, max(0, len(lines) - MIN_CONFIDENT + 1)
    return matches, 0


def ink_map(gray):
    """Local contrast at bounded resolution, robust to a shaded page background."""
    from PIL import ImageFilter

    scale = min(1, 800 / max(gray.size))
    view = gray.resize(tuple(max(1, round(d * scale)) for d in gray.size))
    paper = np.asarray(view.filter(ImageFilter.MaxFilter(7)), dtype=np.int16)
    return paper - np.asarray(view) >= 32


def layout(ink, boxes, size, *, ruled=False):
    """Ink claimed, edge contact, double claims, height plausibility and guide regularity."""
    h, w = ink.shape
    counts = np.zeros((h, w), dtype=np.uint16)
    heights, centers = [], []
    clipped = 0
    for box in boxes:
        if box is None:
            continue
        x0, y0, x1, y1 = [round(v * n / d) for v, n, d in zip(box, (w, h, w, h), size * 2)]
        if x1 <= x0 or y1 <= y0:
            continue
        # Ruled crops intentionally run the full width of the writing area.
        clipped += y0 <= 0 or y1 >= h or (not ruled and (x0 <= 0 or x1 >= w))
        counts[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] += 1
        heights.append((y1 - y0) / h)
        centers.append((y0 + y1) / 2)
    median = float(np.median(heights)) if heights else 0
    plausible = sum(.006 <= y <= .24 and .45 * median <= y <= 2.2 * median for y in heights)
    gaps = np.diff(sorted(centers))
    agreement = 0.
    if ruled and len(gaps) >= 2:
        pitch = float(np.median(gaps))
        agreement = float(np.mean((gaps >= max(.55 * pitch, 1)) & (gaps <= 1.6 * pitch)))
    claimed = counts[ink]
    n = max(1, len(heights))
    hits = int(np.count_nonzero(claimed))
    return dict(coverage=hits / max(1, claimed.size), clipping=clipped / n,
                overlap=int(np.count_nonzero(claimed > 1)) / max(1, hits),
                height=plausible / n, guides=agreement)


def quality(features):
    f = features
    return (.45 * f["confidence"] + .19 * f["coverage"] + .12 * f["height"] + .15 * f["guides"]
            - .10 * f["overlap"] - .08 * f["clipping"] - .12 * f["entropy"])


def ordinary(ink, boxes, size, confidence):
    f = layout(ink, boxes, size)
    f.update(confidence=(confidence or 0) / 100, entropy=0.)
    return dict(**f, score=quality(f))


def candidate(ink, size, reader, readings, entropy):
    from heocr.handwriting_page import _confidence_votes

    page = reader.last
    ruled = reader.config.segmenter == "ruled"
    f = layout(ink, [line.bbox for line in readings], size, ruled=ruled)
    count, support, total = _confidence_votes(page)
    f.update(confidence=sum(l.confidence for l in page.read) / max(1, page.lines_detected),
             entropy=math.fsum(entropy) / len(entropy) if entropy else 1.,  # lines finish in any order
             support=support / max(1, total),
             count=count, ruled=ruled, complete=not (page.lines_failed or page.lines_unread_time))
    return dict(**f, score=quality(f))


def choose(default, arms, geometry):
    """Prefer ordinary OCR on ties or weak evidence. Ignore stale or partial attempts."""
    best, floor = "default", max(.48, default["score"] + .025)
    for name, f in arms.items():
        if not f["complete"] or f["coverage"] < .08 or f["count"] < MIN_CONFIDENT:
            continue
        if not all(math.isfinite(v) for v in f.values()):
            continue
        # A slanted guide makes the enclosing axis-aligned rectangle
        # much taller than the actual response band. Its height still
        # affects the score. Require independent evidence for an exception.
        consistent = f["ruled"] and f["guides"] >= .8 and f["confidence"] >= .9 and f["support"] >= .9
        if f["height"] < .65 and not consistent:
            continue
        if f["ruled"]:
            if f["guides"] < .65 or f["support"] < .70:
                continue
        elif geometry is None or not math.isfinite(geometry) or geometry < 2 or f["support"] < .60:
            continue
        if f["score"] > floor:
            best, floor = name, f["score"]
    return best


def _guided(doc, reader):
    """Reuse one worksheet reader per document, including its load failure."""
    from heocr.handwriting_page import HandwritingPageReader

    if reader.config.segmenter == "ruled":
        return reader
    key = ("handwriting_responses",)
    if key not in doc._ocr_engines:
        config = replace(reader.config, segmenter="ruled", segmenter_model=None, segmenter_sha256=None)
        doc._ocr_engines[key] = HandwritingPageReader(config)
    return doc._ocr_engines[key]


def hypotheses(doc, gray, reader, ink, geometry):
    """Try response guides first. Use the configured manuscript detector only on positive geometry."""
    guided = _guided(doc, reader)
    for base in (guided, reader) if guided is not reader else (guided,):
        if base is not guided and (geometry is None or geometry < 2):
            return
        base._load()
        if base.load_failed or time_up(doc):
            return
        detected = False
        for flat in ([False, True] if base.config.rectify else [False]):
            trial = copy(base)
            trial.config = replace(base.config, rectify=flat)
            evidence = Evidence(base.reader)
            trial.reader = evidence
            status, lines = trial.read(doc, gray, mapped_only=flat)
            if time_up(doc):
                return
            if trial.last and trial.last.lines_detected:
                detected = True
            if lines and not trial.last.lines_unread_time:
                features = candidate(ink, gray.size, trial, lines, evidence.entropy)
                yield "rectified" if flat else "forced", trial, status, lines, features
        if detected:
            return


def print_confidence(blocks, confidence, turned: int = 0):
    """The print reading's confidence. Lines read by the print line reader carry only the one Tesseract gave the same words
    (``layout_confidence``). It counts where nothing else does, and only on a page seen turned: there the lines are often
    read so, piece by piece, though the same page upright is not."""
    if confidence is not None or not turned:
        return confidence
    found = [(len(b.text), (b.ocr or {}).get("layout_confidence")) for b in blocks if b.text and b.text.strip()]
    found = [(n, c) for n, c in found if c is not None]
    return round(sum(n * c for n, c in found) / sum(n for n, _ in found), 1) if found else None


def print_stands(printed, blocks, confidence, turned: int = 0) -> bool:
    """The print reading alone rules out every handwriting hypothesis, whatever the page's lines would read as. ``turned``:
    the hypotheses see the page turned the way print read it, so that print turned it rules out nothing."""
    return ("ocr_page_turned" in printed.flags and not turned or any(b.kind == "table" or b.cells for b in blocks)
            or (confidence is None and any(b.text.strip() for b in blocks if b.text))
            or (confidence is not None and confidence >= 78))


def compete(doc, gray, reader, printed, blocks, decision, turned: int = 0):
    """Return the winning reader and mapped output, or leave the original document intact. ``gray`` is already turned by
    ``turned`` degrees; the print reading's boxes are those of the page as stored."""
    confidence = decision["print_confidence"] = print_confidence(blocks, decision["print_confidence"], turned)
    if print_stands(printed, blocks, confidence, turned):
        decision["veto"] = "print"
        return None
    ink = ink_map(gray)
    boxes, size = [l.bbox for b in blocks for l in (b.lines or ())], (printed.width, printed.height)
    if turned:
        from heocr.ocr.orientation import box_before_turn

        # The turned view, turned on to a whole turn, is the page as stored.
        size = size if turned == 180 else size[::-1]
        boxes = [box and box_before_turn(box, 360 - turned, size) for box in boxes]
    default = ordinary(ink, boxes, size, confidence)
    geometry = decision["gate"]
    # On mixed sheets the prompts can dominate ordinary OCR. Only a
    # ruled response may challenge that evidence above the weak-print cut.
    from heocr.handwriting_page import PRINT_WEAK_CONFIDENCE

    if (confidence or 0) >= PRINT_WEAK_CONFIDENCE:
        reader = _guided(doc, reader)
    attempts = {k: (trial, status, lines, features) for k, trial, status, lines, features
                in hypotheses(doc, gray, reader, ink, geometry)}
    arms = {k: v[3] for k, v in attempts.items()}
    best = "default" if time_up(doc) else choose(default, arms, geometry)
    decision["hypothesis"] = best
    decision["scores"] = {k: round(v["score"], 4) for k, v in {"default": default, **arms}.items()
                          if math.isfinite(v["score"])}
    return None if best == "default" else attempts[best][:3]
