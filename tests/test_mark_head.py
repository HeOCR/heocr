import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from heocr.ocr import mark_head as mh
from heocr.ocr.crnn import CrnnReader, ctc_characters

ALPHABET = (" ", "ב", "ש", "ם", "ח", "ְ", "ִ", "ָ", "ּ", "ׁ", "ׂ")
B, SHIN, MEM, HET, SHEVA, HIRIQ, QAMATS, DAGESH, SHIN_DOT, SIN_DOT = range(2, 12)


def tiny_head(path, hidden=8, layers=1, heads=2, bias=None, trunk=4):
    """A random head with the real layout; ``bias`` sets the output biases (and zeroes the weights)."""
    rng = np.random.default_rng(0)
    din = trunk + len(mh.mark_columns(ALPHABET))
    outputs = sum(n for _, n in mh.HEADS)
    w = {"frame.weight": rng.normal(size=(hidden, din)), "frame.bias": np.zeros(hidden),
         "offset": rng.normal(size=(mh.REL_HIGH - mh.REL_LOW + 1, hidden)), "attend": rng.normal(size=(4, hidden)),
         "pool.weight": rng.normal(size=(hidden, 5 * hidden)), "pool.bias": np.zeros(hidden),
         "symbol": rng.normal(size=(mh.SYMBOLS, hidden)), "norm.weight": np.ones(hidden), "norm.bias": np.zeros(hidden),
         "out.weight": rng.normal(size=(outputs, hidden)), "out.bias": np.zeros(outputs)}
    for n in range(layers):
        p = f"layer{n}."
        w |= {p + "norm1.weight": np.ones(hidden), p + "norm1.bias": np.zeros(hidden),
              p + "norm2.weight": np.ones(hidden), p + "norm2.bias": np.zeros(hidden),
              p + "qkv.weight": rng.normal(size=(3 * hidden, hidden)), p + "qkv.bias": np.zeros(3 * hidden),
              p + "out.weight": rng.normal(size=(hidden, hidden)), p + "out.bias": np.zeros(hidden),
              p + "ff1.weight": rng.normal(size=(2 * hidden, hidden)), p + "ff1.bias": np.zeros(2 * hidden),
              p + "ff2.weight": rng.normal(size=(hidden, 2 * hidden)), p + "ff2.bias": np.zeros(hidden)}
    if bias is not None:
        w["out.weight"] = np.zeros_like(w["out.weight"])
        w["out.bias"] = np.asarray(bias, dtype=np.float32)
    meta = {"schema": mh.SCHEMA, "vowels": list(mh.VOWELS), "dots": list(mh.DOTS), "layers": layers, "heads": heads,
            "trunk": "/norm/LayerNormalization_output_0", "alphabet": list(ALPHABET)}
    blob = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    np.savez(path, meta=blob, **{k: np.asarray(v, dtype=np.float32) for k, v in w.items()})
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frames_for(tokens, classes=len(ALPHABET) + 1):
    logits = np.full((len(tokens), classes), -5.0, dtype=np.float32)
    logits[np.arange(len(tokens)), tokens] = 5.0
    return logits


def biases(dagesh=0., vowel=None, dot=None, rafe=-9., meteg=-9.):
    """Output biases giving fixed probabilities: logit 0 vs ``dagesh`` for a dagesh, and so on."""
    vowel = vowel if vowel is not None else [9.] + [0.] * (len(mh.VOWELS) - 1)
    dot = dot if dot is not None else [9., 0., 0.]
    return [0., dagesh, *vowel, *dot, 0., rafe, 0., meteg]


class MarkHeadTest(unittest.TestCase):
    def test_mark_frames_count_as_blank_so_the_letters_stay_the_flat_paths(self):
        marks = frozenset({QAMATS, DAGESH})
        tokens = [0, QAMATS, B, B, DAGESH, B, 0, 0, 1, SHIN]
        runs = mh.symbol_runs(tokens, marks)
        self.assertEqual(runs, [(B, 2, 4), (B, 5, 6), (1, 8, 9), (SHIN, 9, 10)])
        flat, _ = ctc_characters(tokens, ALPHABET)
        self.assertEqual([ALPHABET[t - 1] for t, _, _ in runs], [c for c in flat if c not in mh.FLAT_MARKS])

    def test_a_letters_window_runs_from_the_previous_symbol_to_just_past_its_own(self):
        index, offset = mh.windows([(B, 2, 4), (B, 9, 10)], 12)
        self.assertEqual([i for i in index[0] if i >= 0], [0, 1, 2, 3, 4, 5])
        self.assertEqual([i for i in index[1] if i >= 0], [4, 5, 6, 7, 8, 9, 10, 11])
        self.assertEqual(offset[1][0], 4 - 9 - mh.REL_LOW)
        long, _ = mh.windows([(B, 0, 1), (B, 60, 61)], 70)
        self.assertEqual(int((long[1] >= 0).sum()), mh.WINDOW)   # the nearest frames are kept
        self.assertEqual(int(long[1][long[1] >= 0].max()), 62)

    def test_legal_stacks_keep_one_of_each_kind_where_hebrew_allows_it(self):
        self.assertEqual(mh.legal_stack("ב", [("ָ", .9), ("ִ", .95), ("ּ", .8), ("ּ", .7)]), [1, 2])
        self.assertEqual(mh.legal_stack("ב", [("ׁ", .9)]), [])            # a shin dot only on shin
        self.assertEqual(mh.legal_stack("ם", [("ָ", .9), ("ּ", .9)]), [1])  # no vowel on a final mem
        self.assertEqual(mh.legal_stack("ך", [("ְ", .9)]), [0])
        self.assertEqual(mh.legal_stack("ח", [("ּ", .9)]), [])            # no dagesh in het
        self.assertEqual(mh.legal_stack("ש", [("ׁ", .6), ("ׂ", .9)]), [1])
        self.assertEqual(mh.legal_stack(" ", [("ָ", .9)]), [])

    def test_legal_tokens_blank_only_the_dropped_marks(self):
        tokens = np.array([SHEVA, HIRIQ, B, 0, QAMATS, B, SHIN_DOT, MEM, QAMATS])
        sure = np.array([.9, .95, 1, 1, .9, 1, .9, 1, .9])
        kept = mh.legal_tokens(tokens, sure, ALPHABET)
        self.assertEqual(kept.tolist(), [0, HIRIQ, B, 0, QAMATS, B, 0, MEM, 0])
        self.assertEqual(ctc_characters(kept, ALPHABET)[0], "ִבָבם")

    def test_the_head_loads_pinned_and_writes_a_mark_only_above_its_threshold(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "head.npz"
            vowel = [0.] * len(mh.VOWELS)
            vowel[mh.VOWELS.index("ָ")] = 3.
            digest = tiny_head(path, bias=biases(dagesh=2., vowel=vowel))
            with self.assertRaises(ValueError):
                mh.MarkHead(path, "0" * 64)
            head = mh.MarkHead(path, digest)
            tokens = [0, B, 0, 1, SHIN, 0, MEM, HET]
            logits = frames_for(tokens)
            runs, pointing = head.pointing(np.zeros((len(tokens), 4), np.float32), logits)
            self.assertEqual([ALPHABET[t - 1] for t, _, _ in runs], ["ב", " ", "ש", "ם", "ח"])
            marks = [m for m, _ in pointing]
            self.assertEqual(marks[0], "ָּ")        # visual order: reverse of the canonical qamats, dagesh
            self.assertEqual(marks[1], "")
            self.assertEqual(marks[3], "ּ")         # no vowel on a final mem
            self.assertEqual(marks[4], "ָ")         # no dagesh in het
            strict = mh.MarkHead(path, digest, thresholds={"dagesh": .95, "vowel": .99})
            self.assertEqual([m for m, _ in strict.pointing(np.zeros((len(tokens), 4), np.float32), logits)[1]],
                             ["", "", "", "", ""])   # "no invented marks" is a threshold

    def test_the_forward_pass_is_finite_and_ignores_padding(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "head.npz"
            head = mh.MarkHead(path, tiny_head(path, layers=2))
            rng = np.random.default_rng(1)
            tokens = [B, 0, QAMATS, SHIN, 0, 1, B]
            inputs = mh.head_inputs(rng.normal(size=(len(tokens), 4)), frames_for(tokens), ALPHABET)
            out = mh.forward(head.weights, inputs, head.layers, head.heads)
            self.assertEqual(out.shape, (4, sum(n for _, n in mh.HEADS)))
            self.assertTrue(np.isfinite(out).all())

    def test_letter_marks_fold_the_vav_holam_and_drop_teamim_and_meteg(self):
        self.assertEqual(mh.letter_marks("וֺ בְָּֽ֑ א"), [("ו", frozenset("ֹ")), (" ", frozenset()), ("ב", frozenset("ְָּ")), (" ", frozenset()), ("א", frozenset())])


class ReaderWithHeadTest(unittest.TestCase):
    def reader(self, head=None, legal=False):
        reader = object.__new__(CrnnReader)
        reader.alphabet, reader.height, reader.min_confidence = ALPHABET, 48, None
        reader.canonical_marks, reader.mark_head, reader.legal_marks = True, head, legal
        reader._marks = frozenset(i + 1 for i, c in enumerate(ALPHABET) if c in mh.FLAT_MARKS)
        reader._np = np
        return reader

    def test_the_head_replaces_the_flat_marks_and_keeps_the_letters(self):
        class Head:
            def pointing(self, trunk, logits):
                runs = mh.symbol_runs(logits.argmax(-1), frozenset(range(SHEVA, SIN_DOT + 1)))
                return runs, [("ּ", .9) if ALPHABET[t - 1] == "ב" else ("", 1.) for t, _, _ in runs]

        tokens = [QAMATS, B, 0, 1, HIRIQ, SHIN]
        frames = frames_for(tokens)
        self.assertEqual(self.reader()._read(frames).text, "שִ בָ")
        pointed = self.reader(Head())._read(frames, trunk=np.zeros((len(tokens), 4)), word_confidence=True)
        self.assertEqual(pointed.text, "ש בּ")
        self.assertEqual([w["text"] for w in pointed.words], ["ש", "בּ"])
        self.assertEqual(len(pointed.words[1]["letter_confidences"]), 2)

    def test_legal_marks_drop_an_illegal_stack(self):
        tokens = [QAMATS, MEM, 0, 1, SHIN_DOT, B]
        self.assertEqual(self.reader()._read(frames_for(tokens)).text, "בׁ םָ")
        self.assertEqual(self.reader(legal=True)._read(frames_for(tokens)).text, "ב ם")


if __name__ == "__main__":
    unittest.main()
