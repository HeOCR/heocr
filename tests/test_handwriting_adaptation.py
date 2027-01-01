"""Offline synthetic lines. No released weights, outside text or downloads."""
import hashlib
import itertools
import os
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from heocr import handwriting_adaptation as hand
from heocr.ocr import _handwriting_fit as fit
from tests.synth.personal_hand import line


class GradientTests(unittest.TestCase):
    def test_repeated_letter_needs_blank_and_paths_add(self):
        # Enumerate short paths independently of the forward/backward code.
        p = np.array([[.3, .45, .25], [.6, .3, .1], [.3, .3, .4], [.2, .5, .3]])
        for target in ([1], [1, 1], [2, 1]):
            posterior = np.zeros_like(p)
            total = 0.
            for path in itertools.product(range(3), repeat=len(p)):
                if [c for c, _ in itertools.groupby(path) if c] == target:
                    weight = p[np.arange(len(p)), path].prod()
                    total += weight
                    posterior[np.arange(len(p)), path] += weight
            expected = (p - posterior / total) / len(target)
            np.testing.assert_allclose(fit._gradient(np.log(p), target), expected, atol=1e-7)
        with self.assertRaises(ValueError):
            fit._gradient(np.log(p[:2]), [1, 1])

    def test_fit_uses_features_and_leaves_base_alone(self):
        scores = np.log(np.array([[.1, .45, .45]], np.float32))
        original = scores.copy()
        items = [(scores, np.array([[x]], np.float32), [y]) for x, y in [(1, 2), (-1, 1)]]
        change = fit.fit(items)
        np.testing.assert_array_equal(change, fit.fit(items))
        np.testing.assert_array_equal(scores, original)
        for lp, x, target in items:
            self.assertEqual(fit.adjusted(lp, x, change).argmax(), target[0])

    def test_only_one_expected_annotation_in_an_exact_model(self):
        tag = b'\x6a\x46\x0a\x21/norm/LayerNormalization_output_0'
        pin = hashlib.sha256(tag).hexdigest()
        self.assertEqual(hand._expose_features(tag, pin), b'b' + tag[1:])
        for blob in (tag * 2, b'other'):
            with self.assertRaises(ValueError):
                hand._expose_features(blob, hashlib.sha256(blob).hexdigest())
        with self.assertRaises(ValueError):
            hand._expose_features(tag, '0' * 64)


class TinyReader:
    chars = ['', 'ה', 'א']
    width = 32

    @property
    def projection_shape(self):
        return (self.width + 1, len(self.chars))

    def __init__(self, personal):
        self.personal = personal

    def features(self, pixels):
        # The projected letter initially loses to a blank. The update can move it.
        lp = np.full((1, len(self.chars)), -20, np.float32)
        lp[0, :2] = [-.6, -.8]
        return lp, np.ones((1, self.width), np.float32)

    def read(self, image):
        lp, x = self.features(None)
        if self.personal:
            lp = fit.adjusted(lp, x, self.change)
        return self.chars[lp.argmax()], 1.


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'hand.bin'
        self.lines = [hand.Correction(line(i), 'ה', str(i // 4)) for i in range(5)]
        self.files = patch.object(hand, '_files', return_value=(None, None, 'ab' * 32, None))
        self.files.start()
        self.addCleanup(self.files.stop)
        readers = patch.object(hand, '_reader', side_effect=lambda files, personal: TinyReader(personal))
        self.reader = readers.start()
        self.addCleanup(readers.stop)

    def test_few_lines_never_open_weights(self):
        for n in range(5):
            report = hand.teach(self.lines[:n])
            self.assertEqual(report.verdict, 'insufficient')
            self.assertIsNone(report.update)
        self.reader.assert_not_called()

    def test_held_page_and_file_round_trip_then_drop(self):
        result = hand.teach(self.lines)
        self.assertEqual(result.verdict, 'personal')
        self.assertEqual(result.held, (4,))
        self.assertEqual(sorted(result.taught), list(range(4)))
        self.assertIn('few_held_lines', result.warnings)
        self.assertEqual((result.standard_errors, result.personal_errors), (1, 0))
        self.assertEqual(result.update, hand.teach(reversed(self.lines)).update)
        result.save(self.path)
        with self.assertRaises(FileExistsError):
            result.save(self.path)
        self.assertEqual(hand.open_reader(update=self.path).read(line(8))[0], 'ה')
        self.assertEqual(hand.open_reader().read(line(8))[0], '')
        for data in (result.update[:-1], result.update + b'x', b'garbage',
                     hand._pack(np.full(TinyReader(False).projection_shape, np.nan), 'ab' * 32)):
            self.path.write_bytes(data)
            with self.assertRaises(ValueError):
                hand.open_reader(update=self.path)

    def test_duplicate_unknown_mixed_page_ids_and_unalignable(self):
        for bad in [hand.Correction(line(0).convert('RGB'), 'א', '1'),
                    hand.Correction(line(5), 'X', '1'), hand.Correction(line(5), 'ה'),
                    hand.Correction(line(5), ' ', '1'), hand.Correction(line(5), 'ה' * 20, '1')]:
            with self.assertRaises(ValueError):
                hand.teach(self.lines[:4] + [bad])

    def test_no_page_ids_warn_and_hold_a_line(self):
        result = hand.teach([hand.Correction(x.image, x.text) for x in self.lines])
        self.assertEqual(len(result.held), 1)
        self.assertIn('same_page_or_unknown', result.warnings)

    def test_review_a_suspect_label(self):
        self.lines[1] = hand.Correction(line(1), 'א', '0')
        result = hand.teach(self.lines)
        self.assertIn(1, result.doubtful)
        self.assertIn('review_teaching_lines', result.warnings)

    def test_mixed_hands_warn_even_when_total_improves(self):
        # A second page contains a slanted hand that the standard reader gets right.
        examples = self.lines[:4] + [hand.Correction(line(i, 5), 'ה', '1') for i in range(5, 8)]
        with patch.object(TinyReader, 'read', autospec=True) as read:
            read.side_effect = lambda obj, im: ('ה' if obj.personal != (im is examples[-1].image) else '', 1.)
            result = hand.teach(examples)
        self.assertEqual(result.verdict, 'personal')
        self.assertEqual(result.worse, (6,))
        self.assertIn('worse_on_held_lines', result.warnings)
        self.assertIn('check_text_and_single_hand', result.warnings)

    def test_loss_and_tie_cannot_be_saved(self):
        for verdict in ('standard', 'tie'):
            with patch.object(TinyReader, 'read', autospec=True) as read:
                read.side_effect = lambda obj, im: ('' if obj.personal and verdict == 'standard' else 'ה', 1.)
                result = hand.teach(self.lines)
            self.assertEqual(result.verdict, verdict)
            self.assertIsNone(result.update)
            with self.assertRaises(ValueError):
                result.save(self.path)
            self.assertFalse(self.path.exists())

    def test_saved_examples_are_private_and_reteach_without_old_weights(self):
        result = hand.teach(self.lines)
        self.lines[0].image.paste(0, (0, 0, 80, 40))
        result.save(self.path)
        examples = self.path.with_name('hand.bin.lines')
        if os.name == "posix":
            for file in (self.path, examples):
                self.assertEqual(file.stat().st_mode & 0o077, 0)
        self.path.unlink()
        again = hand.reteach(self.path)
        self.assertEqual(again.update, result.update)
        self.assertEqual(again.held, result.held)
        self.assertEqual(again.taught, result.taught)
        with self.assertRaises(FileExistsError):
            again.save(self.path)
        self.assertFalse(self.path.exists())
        examples.write_bytes(examples.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "damaged"):
            hand.reteach(self.path)
        examples.unlink()
        with self.assertRaisesRegex(ValueError, "original corrections"):
            hand.reteach(self.path)

    def test_other_reader_warns_and_keeps_standard_even_at_same_size(self):
        result = hand.teach(self.lines)
        result.save(self.path)
        for alphabet in (TinyReader.chars, [*TinyReader.chars, '(', ')', ':', ';', '/', '%']):
            with patch.object(TinyReader, "chars", alphabet), patch.object(
                    hand, "_files", return_value=(None, None, 'cd' * 32, None)):
                with self.assertWarnsRegex(hand.ReaderChangedWarning,
                                           "earlier reader.*teach the hand again from your corrected lines"):
                    current = hand.open_reader(update=self.path)
                self.assertFalse(current.personal)
                self.assertEqual(current.read(line(6)), hand.open_reader().read(line(6)))
                fresh = hand.reteach(self.path)
                new = self.path.with_name("new" + str(len(alphabet)))
                fresh.save(new)
                learned = hand.open_reader(update=new)
                self.assertEqual(learned.change.shape, (TinyReader.width + 1, len(alphabet)))
                self.assertEqual(learned.read(line(6))[0], 'ה')
        self.assertEqual(self.path.read_bytes(), result.update)

    def test_invented_model_gets_both_dimensions_from_onnx(self):
        features = np.ones((1, 2, 7), np.float32)
        scores = np.ones((1, 2, 4), np.float32)
        reader = object.__new__(hand._Personal)
        reader.chars = ['', 'א', 'ב', 'ה']
        with patch('heocr._onnx.runtime') as runtime, patch.object(hand, '_expose_features'):
            session = runtime.return_value.InferenceSession.return_value
            session.get_outputs.return_value = [
                SimpleNamespace(name=hand._FEATURE, shape=[1, "frames", 7]),
                SimpleNamespace(name="logprobs", shape=[1, "frames", 4])]
            session.run.return_value = (scores, features)
            reader.expose(Path(__file__), "unused")
            self.assertEqual(reader.projection_shape, (8, 4))
            pixels = np.zeros((1, 1, 64, hand.STRIDE * 2))
            self.assertEqual(reader.features(pixels)[0].shape, (2, 4))
            session.run.return_value = (scores[:, :, :-1], features)
            with self.assertRaisesRegex(ValueError, 'shape'):
                reader.features(pixels)
            reader.chars.append('!')
            with self.assertRaisesRegex(ValueError, 'shape'):
                reader.expose(Path(__file__), "unused")

    def test_same_reader_rejects_wrong_size_and_old_format_still_works(self):
        original = hand.teach(self.lines).update
        self.path.write_bytes(original)
        self.assertTrue(hand.open_reader(update=self.path).personal)
        self.assertFalse(self.path.with_name('hand.bin.lines').exists())
        with patch.object(TinyReader, "width", 17), self.assertRaisesRegex(ValueError, "Invalid"):
            hand.open_reader(update=self.path)

    def test_command_reteaches_without_overwriting_or_activating(self):
        hand.teach(self.lines).save(self.path)
        new = self.path.with_name("new")
        with patch("builtins.print"):
            hand._main([str(self.path), str(new)])
        self.assertEqual(new.read_bytes(), self.path.read_bytes())
        self.assertEqual(hand.reteach(new).verdict, "personal")
        self.assertFalse(hand.open_reader().personal)
        with patch("sys.stderr"), patch("builtins.print"), self.assertRaises(SystemExit):
            hand._main([str(self.path), str(new)])
