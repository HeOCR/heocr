"""The handwriting reader's text order: a mark or number at the end of a Hebrew line stays at its end. Invented lines and a
stand-in network that writes a given line; the alphabet, the priors and the decoder are the shipped ones."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

from heocr.ocr import handwriting_reader
from heocr.ocr.bidi import display, logical_left_to_right

DATA = Path(handwriting_reader.__file__).parents[1] / "models_data"
ALPHABET, PRIORS = DATA / "heocr_lines_handwriting.alphabet.json", DATA / "heocr_lines_handwriting.priors.json.gz"

LINES = ("שלום לכולם.", "מה שלומך היום?", "חדר 109, קומה 1", "נשאר לשלם 3806 שקל עד 13.10.2026", "17 שנים אחרי, ואז 20.",
         "אמרנו 'שלום', והלכנו", "שלום לכולם", "2026")


class StandInSession:
    """An ONNX session whose network writes ``seen``, the line's characters from left to right, one every second frame."""

    def __init__(self, seen, chars):
        self.seen, self.chars = seen, chars

    def get_inputs(self):
        return [SimpleNamespace(name="pixels", type="tensor(float)", shape=[1, 1, handwriting_reader.HEIGHT, "width"])]

    def get_outputs(self):
        return [SimpleNamespace(name="logprobs", type="tensor(float)", shape=[1, "frames", len(self.chars)])]

    def run(self, names, feed):
        frames = feed["pixels"].shape[-1] // handwriting_reader.STRIDE
        out = np.full((1, frames, len(self.chars)), -40.0, np.float32)
        out[0, :, 0] = 0.0
        for i, ch in enumerate(self.seen):
            out[0, 2 * i + 1, 0], out[0, 2 * i + 1, self.chars.index(ch)] = -40.0, 0.0
        return [out]


def reader(seen, **options):
    chars = ["", *handwriting_reader.load_alphabet(ALPHABET)]
    onnxruntime = SimpleNamespace(disable_telemetry_events=lambda: None, SessionOptions=SimpleNamespace,
                                  InferenceSession=lambda *args, **kwargs: StandInSession(seen, chars))
    with patch.dict(sys.modules, {"onnxruntime": onnxruntime}):
        return handwriting_reader.HandwritingLineReader(Path(__file__), ALPHABET, PRIORS, **options)


class LineOrderTest(TestCase):
    image = Image.new("L", (600, 64), 255)

    def test_a_line_comes_back_as_it_was_written(self):
        for text in LINES:
            with self.subTest(text=text):
                self.assertEqual(reader(display(text)).read(self.image)[0], text)

    def test_the_scales_still_give_the_line_as_it_is_seen(self):
        seen = display("חדר 109, קומה 1")
        self.assertEqual([text for text, _ in reader(seen).read_scales(self.image)], [seen] * 3)

    def test_the_word_lookup_keeps_its_order(self):
        self.assertIs(reader("").word_prior.logical, logical_left_to_right)

    def test_a_given_order_is_used_for_both(self):
        def as_seen(visual):
            return visual

        made = reader(display("שלום."), logical=as_seen)
        self.assertEqual(made.read(self.image)[0], display("שלום."))
        self.assertIs(made.word_prior.logical, as_seen)
