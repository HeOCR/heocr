"""Crops read ahead by one Tesseract process: the same record as with a process for each crop."""

import json
import os
import shutil
import unittest
from pathlib import Path
from unittest import mock

import heocr
from heocr.ocr.tesseract import Asking, OcrLine, OcrResult, OcrUnavailable, OcrWord, ReadLater, Tesseract, forget_ahead, read_wanted
from heocr.pdf import reader as pdf_reader
from tests import test_ocr_numbers, test_ocr_tables
from tests.synth.fake_tesseract import NOTHING
from tests.test_ocr_tables import FAKE, LEVELS, TEXTS, scan, scanned_pdf


def engine() -> Tesseract:
    return Tesseract(["none"], Path("."), "eng", 7, "tesseract 5.9.9", "", {})


def line(text: str) -> OcrResult:
    return OcrResult([OcrLine(text, [0, 0, 9, 9], [90.0], words=[OcrWord(text, [0, 0, 9, 9], 90.0)])])


class ReadAheadTest(unittest.TestCase):
    def setUp(self) -> None:
        from PIL import Image

        self.crops = [Image.new("L", (40 + n, 20), 200 - n) for n in range(3)]

    def test_readings_made_ahead_answer_until_they_are_forgotten(self) -> None:
        reader = engine()
        with mock.patch.object(Tesseract, "recognize_batch", autospec=True, return_value=[line("1"), line("2"), line("3")]) as batch, \
                mock.patch.object(Tesseract, "_recognize_call", side_effect=OcrUnavailable("a process of its own")) as call:
            self.assertTrue(reader.read_ahead([(crop, 300, 7) for crop in [*self.crops, self.crops[0].copy()]]))
            self.assertEqual(len(batch.call_args.args[1]), 3)  # a crop that comes twice is read once
            first = reader.recognize(self.crops[1], dpi=300)
            self.assertEqual(first.lines[0].text, "2")
            first.lines[0].text = "changed"
            self.assertEqual(reader.recognize(self.crops[1], dpi=300, psm=7).lines[0].text, "2")
            call.assert_not_called()
            # Other settings are another reading.
            for settings in ({"dpi": 150}, {"dpi": 300, "psm": 8}, {"dpi": 300, "thresholding": 2}):
                with self.subTest(settings), self.assertRaises(OcrUnavailable):
                    reader.recognize(self.crops[1], **settings)
            reader.hebrew_page = True
            with self.assertRaises(OcrUnavailable):
                reader.recognize(self.crops[1], dpi=300)
            reader.hebrew_page = None
            forget_ahead(reader, None)
            with self.assertRaises(OcrUnavailable):
                reader.recognize(self.crops[1], dpi=300)

    def test_a_failed_batch_is_no_failed_call_and_is_not_tried_again(self) -> None:
        reader = engine()
        crops = [(crop, 300, 7) for crop in self.crops]
        for outcome in ({"side_effect": OcrUnavailable("timed out")}, {"return_value": [line("1")]}):
            with self.subTest(outcome), mock.patch.object(Tesseract, "recognize_batch", autospec=True, **outcome) as batch:
                self.assertFalse(reader.read_ahead(crops))
                self.assertFalse(reader.read_ahead(crops))
                batch.assert_called_once()
                self.assertEqual(reader.failures, 0)
                self.assertIsNone(reader.made_ahead(self.crops[0], 300, 7))
            forget_ahead(reader)

    def test_one_crop_is_left_to_its_own_call(self) -> None:
        with mock.patch.object(Tesseract, "recognize_batch", autospec=True) as batch:
            self.assertFalse(engine().read_ahead([(self.crops[0], 300, 7), (self.crops[1], 300, 8)]))
        batch.assert_not_called()

    def test_what_follows_a_reading_is_asked_for_once_it_is_there(self) -> None:
        reader, rounds = engine(), []

        def batch(self, images, dpi, *, psm):
            rounds.append((psm, len(images)))
            return [line("7") for _ in images]

        def trial(asking):
            self.assertIsInstance(asking, Asking)
            for crop in self.crops:
                try:
                    if asking.recognize(crop, 300, 8).lines[0].text == "7":
                        asking.all_of([crop, crop.rotate(180, expand=True).resize((9, 9))], 300, 7)
                except ReadLater:
                    continue

        with mock.patch.object(Tesseract, "recognize_batch", batch):
            read_wanted(reader, trial)
        self.assertEqual(rounds[0], (8, 3))
        self.assertEqual([psm for psm, _ in rounds], [8, 7])
        read_wanted(object(), trial)  # a reader of another kind reads crop by crop


class _Counted:
    """Runs a reading twice, crop by crop and with lists of crops, and counts the processes."""

    def both(self, read):
        call = Tesseract._recognize_call
        out = []
        for lists in ("0", "1"):
            done = []

            def counted(reader, *args, **kwargs):
                result = call(reader, *args, **kwargs)
                if result.returncode == 0:
                    done.append(args)
                return result

            with mock.patch.dict(os.environ, {"FAKE_LISTS": lists}), mock.patch.object(Tesseract, "_recognize_call", counted):
                out.append((read().to_json(indent=None), len(done)))
        (alone, processes), (ahead, fewer) = out
        self.assertEqual(ahead, alone)
        self.assertLess(fewer, processes)
        return json.loads(ahead), processes, fewer


class NumberWordsAheadTest(_Counted, unittest.TestCase):
    setUp, page = test_ocr_numbers.NumberWordsTest.setUp, test_ocr_numbers.NumberWordsTest.page

    def read(self, words, second, confidence="90.0", gaps=None, **kwargs):
        from PIL import Image, ImageDraw

        sheet = Image.new("L", (2480, 3508), 255)
        for n in range(12):  # no two words look alike
            ImageDraw.Draw(sheet).rectangle((2230 - 150 * n, 205, 2235 - 150 * n + 7 * n, 225 + 2 * n), fill=20)
        with mock.patch.dict(os.environ, {"FAKE_TSV": self.page(words, gaps), "FAKE_WORD": second, "FAKE_CONF": confidence}):
            return heocr.extract(scanned_pdf(sheet), tesseract=FAKE, **kwargs)

    def test_words_segments_and_labels(self) -> None:
        for words, second, options in (
            (["1.", "סכום", "20000", "לעומת", "30000"], "256,000", {}),
            (["סכום", "2022", "25.10.", "לעומת", "2021", "24.10."], "25.10.2022", {"gaps": [50, 5, 50, 50, 5, 50]}),
            (["1.", "סכום", "2.", "לעומת", "3."], NOTHING, {}),
            (["1.", "סכום", "2.", "לעומת", "3."], "1.", {"confidence": "20.0"}),
        ):
            with self.subTest(words=words, second=second):
                self.both(lambda: self.read(words, second, **options))

    def test_timed_number_probes_preserve_the_record_and_skip_short_deadlines(self) -> None:
        words = ["1200", "שקלים", "300", "אגורות", "450", "יחידות", "600"]
        self.both(lambda: self.read(words, "800", time_limit=75))
        with mock.patch.object(Tesseract, "read_ahead", autospec=True) as ahead:
            self.read(words, "800", time_limit=25)
        ahead.assert_not_called()

    def test_timed_trial_bounds_apply_to_both_numbers_and_surrounding_text(self) -> None:
        doc = mock.Mock(_deadline=100)

        def eligible(count, other):
            result = line("1")
            result.lines[0].words = [OcrWord(w, [0, 0, 9, 9], 90.0)
                                     for w in ["1"] * count + ["סכום"] * other]
            return pdf_reader._timed_number_batch(doc, [], result)

        with mock.patch("heocr.contract._now", return_value=0):
            self.assertTrue(eligible(64, 448))
            self.assertFalse(eligible(65, 0))
            self.assertFalse(eligible(4, 509))

    def test_a_time_limit_keeps_a_process_for_each_crop(self) -> None:
        with mock.patch.object(Tesseract, "read_ahead", autospec=True) as ahead:
            self.read(["סכום", "20000", "לעומת", "30000"], "256,000", time_limit=600)
        ahead.assert_not_called()


class CellsAheadTest(_Counted, unittest.TestCase):
    setUp = test_ocr_tables.OcrTableTest.setUp

    def test_timed_three_column_form_preserves_record_with_fewer_processes(self) -> None:
        data = scanned_pdf(scan(LEVELS))
        record, _, _ = self.both(lambda: heocr.extract(data, tesseract=FAKE, time_limit=140))
        self.assertTrue(any(block["kind"] == "table" for block in record["blocks"]))

    def test_timed_four_column_grid_batches_cells_and_numeric_retries(self) -> None:
        folder = Path(self.tmp.name)
        (folder / "tessdata" / "eng.traineddata").write_bytes(b"fake eng model")
        # Extend the synthetic grid by one amount column, keeping the cell width.
        with mock.patch.object(test_ocr_tables, "XS", [50, 183, 316, 449, 582]):
            data = scanned_pdf(scan([row + [level] for row, level in zip(LEVELS, (40, 100, 70))]))
        with mock.patch.dict(os.environ, {"FAKE_CELLS_ENG": os.environ["FAKE_CELLS"]}):
            record, _, fewer = self.both(lambda: heocr.extract(data, tesseract=FAKE, time_limit=75))
        table, = [block for block in record["blocks"] if block["kind"] == "table"]
        self.assertEqual([len(row) for row in table["cells"]], [4, 4, 4])
        self.assertLess(fewer, 12)

    def test_cells_and_their_second_readings(self) -> None:
        folder = Path(self.tmp.name)
        (folder / "tessdata" / "eng.traineddata").write_bytes(b"fake eng model")
        for name, texts in (("eng", {**TEXTS, 70: "1,100", 100: "7,200"}), ("half", {70: "1,100", 100: "200", 90: "5.5.2024"})):
            (folder / f"{name}.json").write_text(json.dumps({str(k): v for k, v in texts.items()}), encoding="utf-8")
        cells = {"FAKE_CELLS_ENG": str(folder / "eng.json"), "FAKE_CELLS_ENG_HALF": str(folder / "half.json")}
        for confidence in ("90.0", "40.0"):
            with self.subTest(confidence), mock.patch.dict(os.environ, {**cells, "FAKE_CELLS_CONF": confidence}):
                record, processes, fewer = self.both(lambda: heocr.extract(scanned_pdf(scan(LEVELS)), tesseract=FAKE))
                self.assertTrue(any(block["kind"] == "table" for block in record["blocks"]))
                self.assertLessEqual(fewer, 4)


@unittest.skipUnless(shutil.which("tesseract"), "no Tesseract here")
class RealBatchTest(unittest.TestCase):
    def test_a_crop_reads_the_same_in_a_batch(self) -> None:
        from PIL import Image, ImageDraw, ImageFont

        try:
            reader = Tesseract.find(lang="eng", psm=7)
        except OcrUnavailable:
            self.skipTest("no eng model here")
        crops = []
        for n, text in enumerate(("1,250.75", "17/04/2031", "3.2.1.", "(x < 40)", "", "98%")):
            crop = Image.new("L", (330 + n, 60 + n), 245)
            ImageDraw.Draw(crop).text((12, 8), text, fill=20, font=ImageFont.load_default(size=36))
            crops.append(crop)
        for marks in (False, True):
            reader.read_marks = marks
            for psm in (6, 7, 8):
                with self.subTest(marks=marks, psm=psm):
                    alone = [reader.recognize(crop, dpi=300, psm=psm) for crop in crops]
                    self.assertEqual(reader.recognize_batch(crops, 300, psm=psm), alone)


if __name__ == "__main__":
    unittest.main()
