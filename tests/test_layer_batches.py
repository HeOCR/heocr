"""The hidden layer and its digits each have their own independent second reading."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from heocr.ocr.tesseract import OcrLine, OcrResult, OcrUnavailable, OcrWord, Tesseract
from heocr.pdf import reader


def reading(text, confidence):
    word = OcrWord(text, [0, 0, 8, 8], confidence)
    return OcrResult([OcrLine(text, word.bbox, words=[word])])


class HiddenLayerBatches(unittest.TestCase):
    def setUp(self):
        self.engine = Mock(spec=Tesseract)
        self.image = Mock()
        self.image.crop.side_effect = lambda box: box
        self.lines = [OcrLine("עננים 314", [1, 1, 21, 10]), OcrLine("ירח 207", [3, 15, 25, 25])]

    def check(self, numbers):
        with (patch.object(reader, "engine_for", return_value=self.engine),
              patch.object(reader, "number_engine_for", return_value=numbers),
              patch.object(reader, "frame_of", return_value=None),
              patch.object(reader, "_render", return_value=(self.image, 2.5))):
            return reader._check_ocr_layer(None, None, SimpleNamespace(lines=self.lines))

    def test_separate_engines_same_crops_and_word_confidences(self):
        numbers = Mock(spec=Tesseract)
        self.engine.recognize_line_batch.return_value = [reading("עננים", 84), reading("ירח", 36)]
        numbers.recognize_line_batch.return_value = [reading("314", 93), reading("207", 85)]
        check = self.check(numbers)
        for engine in (self.engine, numbers):
            engine.recognize_line_batch.assert_called_once_with([(0, 0, 57, 30), (2, 32, 67, 67)], 180)
            engine.recognize.assert_not_called()
        self.assertTrue(check.pooled)
        self.assertEqual((check.agreement, check.confidence), (1, 60))
        self.assertEqual((check.digit_agreement, check.digits, check.digit_confidence), (1, 6, 89))

    def test_failed_or_incomplete_batch_retries_each_crop_in_order(self):
        for response in (OcrUnavailable("failed"), [reading("discard", 1)]):
            self.engine.recognize_line_batch.side_effect = [response]
            self.engine.recognize.side_effect = [reading("עננים", 84), reading("ירח", 36)]
            check = self.check(None)
            self.assertEqual((check.agreement, check.confidence), (1, 60))
            self.assertEqual(self.engine.recognize.call_args_list, [
                unittest.mock.call((0, 0, 57, 30), dpi=180, psm=7),
                unittest.mock.call((2, 32, 67, 67), dpi=180, psm=7),
            ])
            self.engine.reset_mock()

    def test_individual_failure_still_means_unavailable(self):
        self.engine.recognize_line_batch.side_effect = OcrUnavailable("batch")
        self.engine.recognize.side_effect = OcrUnavailable("line")
        self.assertIsNone(self.check(None))

    def test_one_line_stays_a_single_call(self):
        self.lines = [OcrLine("חולמים חלומות", [1, 1, 21, 10])]
        self.engine.recognize.return_value = reading(self.lines[0].text, 98)
        self.assertEqual(self.check(None).agreement, 1)
        self.engine.recognize_line_batch.assert_not_called()
