import unittest

from heocr.ocr.crnn import CrnnReader


class PrintMarkOrderTest(unittest.TestCase):
    def test_canonical_marks_preserve_their_frame_confidences(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("requires numpy")
        reader = CrnnReader.__new__(CrnnReader)
        reader._np = np
        reader.alphabet = ("\u05b8", "\u05bc", "\u05d1")
        reader.height = 48
        reader.min_confidence = None
        frames = np.diag([1.0, 2.0, 3.0])
        frames = np.column_stack((np.zeros(3), frames))

        before = reader._read(frames, word_confidence=True, alternatives=False)
        reader.canonical_marks = True
        after = reader._read(frames, word_confidence=True, alternatives=False)

        self.assertEqual(before.text, "\u05d1\u05bc\u05b8")
        self.assertEqual(after.text, "\u05d1\u05b8\u05bc")
        self.assertEqual(after.scored, after.text)
        self.assertEqual(after.left, before.left)
        word = after.words[0]
        self.assertEqual(after.scored[word["start"]:word["end"]], word["text"])
        self.assertEqual(word["letter_confidences"], [before.words[0]["letter_confidences"][i] for i in (0, 2, 1)])
