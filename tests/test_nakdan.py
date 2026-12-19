"""The optional prior may resolve a weak mark without changing the printed base."""

from hashlib import sha256
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

import heocr
from heocr.ocr.crnn import LineReading
from heocr.ocr.nakdan import PointingPrior, _WordInk, _ctc


class NakdanTests(unittest.TestCase):
    def test_installer_requires_pinned_export_and_never_overwrites(self):
        from scripts import export_nakdan
        from heocr.ocr import nakdan

        def write_fixture(source, output):
            output.write_bytes(b"synthetic")

        with tempfile.TemporaryDirectory() as root, patch("heocr.models.cache_dir", return_value=Path(root)), \
                patch.object(export_nakdan, "export", side_effect=write_fixture) as export, \
                patch("sys.argv", ["export_nakdan", "source", "--install"]), patch("sys.stderr"), patch("sys.stdout"):
            target = Path(root) / nakdan.EXPORT_NAME
            with self.assertRaises(SystemExit):
                export_nakdan.main()
            self.assertEqual(list(Path(root).iterdir()), [])
            with patch.object(nakdan, "EXPORT_SHA256", sha256(b"synthetic").hexdigest()):
                export_nakdan.main()
                with self.assertRaises(SystemExit):
                    export_nakdan.main()
            self.assertEqual(target.read_bytes(), b"synthetic")
            self.assertEqual(export.call_count, 2)

    def test_ctc_sums_repeat_paths(self):
        frames = np.log(np.array([[.5, .5], [.5, .5], [.5, .5]]))
        self.assertAlmostEqual(math.exp(_ctc(frames, (1, 1))), .125)
        self.assertAlmostEqual(math.exp(_ctc(frames, (1,))), .75)

    def test_prior_changes_a_weak_vowel_and_keeps_the_base(self):
        frames = np.log(np.array([[.05, .44, .43, .08], [.01, .01, .01, .97]], dtype=np.float32))
        word = _WordInk("בַ", (1, 0), ((0, 1), (1, 2)), frames.argmax(axis=1), frames,
                        {"ַ": 1, "ָ": 2, "ב": 3})
        self.assertEqual(word.read(({"ַ": -5., "ָ": -.01},), .25), "בָ")

    def test_vote_requires_a_confident_alternative_supported_by_the_image(self):
        for vowel, alternative, posterior, expected in [
            (.44, .43, .98, "בָ"),
            (.44, .43, .85, "בַ"),
            (.97, .01, .99, "בַ"),
            (.85, .05, .99, "בַ"),
        ]:
            with self.subTest(vowel=vowel, posterior=posterior):
                frames = np.log([[.005, vowel, alternative, .995 - vowel - alternative], [.01, .01, .01, .97]])
                word = _WordInk("בַ", (1, 0), ((0, 1), (1, 2)), frames.argmax(axis=1), frames,
                                {"ַ": 1, "ָ": 2, "ב": 3})
                prior = {"ַ": math.log(1 - posterior), "ָ": math.log(posterior)}
                self.assertEqual(word.vote((prior,)), expected)

    def test_automatic_prior_skips_biblical_convention(self):
        prior = PointingPrior.__new__(PointingPrior)
        prior.automatic = True
        prior._predict = Mock(side_effect=AssertionError("unexpected prediction"))
        lines = [LineReading("בָּרָא")]
        self.assertIs(prior.reread(None, (), lines, (1,)), lines)

    def test_prior_keeps_a_clear_vowel(self):
        frames = np.log(np.array([[.01, .97, .01, .01], [.01, .01, .01, .97]], dtype=np.float32))
        word = _WordInk("בַ", (1, 0), ((0, 1), (1, 2)), frames.argmax(axis=1), frames,
                        {"ַ": 1, "ָ": 2, "ב": 3})
        self.assertEqual(word.read(({"ַ": -30., "ָ": 0.},), .5), "בַ")

    def test_unpointed_lines_and_rejected_crops_skip_inference(self):
        prior = PointingPrior.__new__(PointingPrior)
        prior._predict = Mock(side_effect=AssertionError("unexpected prediction"))
        readings = [LineReading("בלי ניקוד"), None]
        self.assertIs(prior.reread(None, (), readings, (0, 0)), readings)

    def test_extract_requires_paired_pin_and_convention_reader(self):
        with self.assertRaisesRegex(ValueError, "both nakdan_model and nakdan_sha256"):
            heocr.extract(b"x", nakdan_model="prior.onnx")
        with self.assertRaisesRegex(ValueError, "requires a local convention-aware crnn_model"):
            heocr.extract(b"x", nakdan_model="prior.onnx", nakdan_sha256="0" * 64)
