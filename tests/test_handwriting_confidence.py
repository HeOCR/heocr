"""Confidence uses the same per-class computation for each emitting frame."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from heocr.ocr import handwriting_reader as reader


class ConfidenceTest(TestCase):
    def test_blanks_and_repeats_do_not_need_probabilities(self):
        # A blank allows the next copy of the same letter to emit again.
        scores = np.array([[0, -2, -3], [-5, -1, -2], [-8, -2, -3], [0, -1, -1],
                           [-9, -3, -3], [-5, -4, -1]], np.float32)
        expected = reader.torch_mean32(reader.torch_expf(scores).max(axis=1)[[1, 4, 5]])
        with patch.object(reader, "torch_expf", wraps=reader.torch_expf) as exp:
            self.assertEqual(reader.greedy_confidence(scores), float(expected))
            np.testing.assert_array_equal(exp.call_args.args[0], scores[[1, 4, 5]])

    def test_blank_predictions(self):
        with patch.object(reader, "torch_expf") as exp:
            self.assertEqual(reader.greedy_confidence(np.zeros((7, 3), np.float32)), 0.0)
            exp.assert_not_called()

    def test_exact_reference_across_frame_counts(self):
        rng = np.random.default_rng(88)
        for n in (1, 5, 17, 128, 511):
            scores = rng.uniform(-100, 0, (n, 11)).astype(np.float32)
            scores[::3, 0] = 0
            best = scores.argmax(axis=1)
            keep = [i for i, k in enumerate(best) if k and (not i or k != best[i - 1])]
            values = reader.torch_expf(scores).max(axis=1)[keep]
            expected = float(reader.torch_mean32(values)) if len(values) else 0.0
            self.assertEqual(reader.greedy_confidence(scores), expected)
