"""CRNN reading of table cells and recovered form-entry lines, and the model-declared input height.

Everything here is opt-in: without ``crnn_model`` the table reading is the Tesseract one it always was.
The reader is a mock whose answer is known, and the runtime is faked where only the model's declared shapes matter.
"""

import hashlib
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from PIL import Image, ImageDraw

import heocr
from heocr import models
from heocr.ocr import crnn
from heocr.ocr.tesseract import OcrLine, OcrWord
from tests.test_ocr_tables import FAKE, LEVELS, TEXTS, px, scan, scanned_pdf


class FakeSession:
    """Stands in for an ONNX runtime session: only the declared shapes and metadata matter."""

    def __init__(self, height, *, metadata=None, width_dim="width", logit=None, batch_dim=1):
        alphabet = json.dumps(["א", "ב"])
        self._meta = {"heocr.crnn.schema": crnn.SCHEMA, "heocr.crnn.alphabet": alphabet, **(metadata or {})}
        self._height = height
        self._width_dim = width_dim
        self._batch = batch_dim
        self._logit = logit   # None: all zeros; else the logit of class 1 on every frame (classes 0 and 2 at zero)
        self.fed = []

    def get_modelmeta(self):
        return SimpleNamespace(custom_metadata_map=self._meta)

    def get_inputs(self):
        return [SimpleNamespace(name="image", type="tensor(float)", shape=[self._batch, 1, self._height, self._width_dim])]

    def get_outputs(self):
        return [SimpleNamespace(name="logits", type="tensor(float)", shape=[self._batch, "frames", 3])]

    def run(self, outputs, feed):
        import numpy as np

        tensor = feed["image"]
        self.fed.append(tensor.shape)
        frames = np.zeros((tensor.shape[0], tensor.shape[3] // 4, 3), dtype=np.float32)
        if self._logit is not None:
            frames[:, :, 1] = self._logit
        return [frames]


def texts(doc, image, lines):
    readings = crnn.reread_lines(doc, image, lines)
    return readings if readings is None else [reading.text for reading in readings]


def many_from_one(reader):
    """A mock reader whose ``read_many`` answers with ``recognize`` for each crop, in order."""
    def read(crops):
        texts = [reader.recognize(crop) for crop in crops]
        return [None if text is None else crnn.LineReading(text, tuple((figure, 0.9) for figure in crnn.figures(text))) for text in texts]

    reader.read_many.side_effect = read
    reader.alphabet = tuple("אבגדהוזחטיךכלםמןנסעףפץצקרשת0123456789 .,:;/-()%₪\"'") + tuple(chr(c) for c in range(0x21, 0x7f))
    return reader


def reader_with(session, directory, **options):
    model = Path(directory) / "reader.onnx"
    model.write_bytes(b"model bytes")
    digest = hashlib.sha256(b"model bytes").hexdigest()
    from heocr._onnx import runtime

    onnxruntime = runtime()

    with mock.patch.object(onnxruntime, "InferenceSession", return_value=session):
        return crnn.CrnnReader(model, digest, **options)


RUNTIME = all(importlib.util.find_spec(name) for name in ("numpy", "onnxruntime"))


@unittest.skipUnless(RUNTIME, "needs the optional heocr[crnn] runtime (numpy, onnxruntime)")
class BatchTest(unittest.TestCase):
    """A model with a dynamic batch axis reads lines of nearly the same width in one run; any other model reads one line per run."""

    def crops(self, widths):
        return [Image.new("L", (width, 40), 255) for width in widths]

    def test_convention_metadata_overrides_the_first_pass_and_stays_with_each_crop(self):
        import numpy as np
        from heocr.ocr.convention import CANTILLATION_FEATURES, CONVENTIONS

        class TaggedSession(FakeSession):
            def get_inputs(self):
                return [*super().get_inputs(), SimpleNamespace(name="convention", type="tensor(int64)", shape=[1])]

            def run(self, outputs, feed):
                self.tags.append(feed["convention"].tolist())
                return super().run(outputs, feed)

        session = TaggedSession(48, metadata={"heocr.crnn.conventions": json.dumps(CONVENTIONS)})
        session.tags = []
        with tempfile.TemporaryDirectory() as directory:
            reader = reader_with(session, directory)
            reader.read_many(self.crops([180, 60, 120]), convention_evidence=["ב\u0591", "ב\u05bd", "ב\u05b8"])
            self.assertEqual(session.tags, [[2], [0], [1]])
            session.tags.clear()
            forced = reader_with(session, directory, convention="biblical")
            forced.read_many(self.crops([100]), convention_evidence=["ב\u05bd"])
            self.assertEqual(session.tags, [[1]])
            with self.assertRaisesRegex(ValueError, "known convention"):
                reader_with(session, directory, convention="unknown")
            with self.assertRaisesRegex(ValueError, "match the line crops"):
                forced.read_many(self.crops([100]), convention_evidence=[])
            self.assertTrue(crnn._unwritable_for(forced, "ב\u0591"))
            self.assertTrue(crnn._unwritable_for(forced, "ב\u05bd"))
            self.assertFalse(crnn._unwritable_for(forced, "ב"))
            session._meta["heocr.crnn.cantillation_router"] = json.dumps(
                {"weights": [0.0] * CANTILLATION_FEATURES, "bias": 1.0, "threshold": 0.0}
            )
            visual = reader_with(session, directory)
            session.tags.clear()
            with mock.patch("heocr.ocr.convention.cantillation_features", return_value=np.zeros(CANTILLATION_FEATURES)):
                visual.read_many(iter(self.crops([100])), convention_evidence=["ב"])
            self.assertEqual(session.tags, [[1]])

    def test_crnn_orders_visual_text_without_python_bidi(self) -> None:
        import numpy as np

        visual = "אב pH (19) גד"
        with tempfile.TemporaryDirectory() as directory:
            session = FakeSession(32, metadata={"heocr.crnn.alphabet": json.dumps(list(dict.fromkeys(visual)))})
            session.get_outputs = lambda: [SimpleNamespace(name="logits", type="tensor(float)",
                                                            shape=[1, "frames", len(set(visual)) + 1])]
            reader = reader_with(session, directory)
            frames = np.zeros((len(visual), len(reader.alphabet) + 1))
            for i, char in enumerate(visual):
                frames[i, reader.alphabet.index(char) + 1] = 1
            self.assertEqual(reader._read(frames).text, "דג pH (19) בא")

    def test_character_scores_follow_bidi_marks_and_ctc_repeats(self):
        import numpy as np

        reader = crnn.CrnnReader.__new__(crnn.CrnnReader)
        reader._np = np
        reader.alphabet = tuple("באָּ A")
        reader.min_confidence = None
        reader.height = 48
        # The first ב emits once, at the stronger of its two frames. A blank
        # separates it from a second ב. The marks precede א in the CTC target
        # and follow it in the result. Each retains its own frame score.
        classes = [1, 1, 0, 1, 4, 3, 2, 5, 6]
        scores = [.55, .95, .99, .75, .70, .80, .85, .90, .98]
        probabilities = np.zeros((len(classes), len(reader.alphabet) + 1))
        probabilities[:, :] = .00001
        for i, (token, score) in enumerate(zip(classes, scores, strict=True)):
            probabilities[i, token] = score
            probabilities[i, 6 if token == 0 else 0] = 1 - score
        frames = np.log(probabilities)
        reading = reader._read(frames, word_confidence=True, alternatives=False)
        self.assertEqual(reading.text, "A אָּבב")
        first, second = reading.words
        self.assertEqual((second["start"], second["end"]), (2, 7))
        self.assertEqual([round(p) for p in first["letter_confidences"]], [98])
        self.assertEqual([round(p) for p in second["letter_confidences"]], [85, 80, 70, 75, 95])
        self.assertEqual([round(p) for p in second["letter_margins"]], [70, 60, 40, 50, 90])
        self.assertEqual([round(p) for p in second["letter_blank_confidences"]], [15, 20, 30, 25, 5])
        self.assertAlmostEqual(second["confidence"], 70, places=2)
        self.assertEqual(reader._read(frames).text, reading.text)

    def test_doubtful_word_has_a_distinct_alternative(self):
        import numpy as np

        reader = crnn.CrnnReader.__new__(crnn.CrnnReader)
        reader._np = np
        reader.alphabet = ("א", "ב", "ג")
        reader.min_confidence = None
        reader.height = 48
        frames = np.log([[.01, .01, .97, .01], [.01, .54, .01, .44]])
        reading = reader._read(frames, word_confidence=True)
        self.assertEqual(reading.text, "אב")
        self.assertEqual(reading.words[0]["alternative"], "גב")

    def test_a_fixed_batch_model_reads_one_line_per_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            session = FakeSession(48, logit=9.0)
            reader = reader_with(session, directory)
            self.assertFalse(reader.batchable)
            readings = reader.recognize_many(self.crops([200, 200, 210]))
        self.assertEqual(len(readings), 3)
        self.assertEqual([shape[0] for shape in session.fed], [1, 1, 1])

    def test_a_dynamic_batch_model_reads_similar_widths_together_and_keeps_the_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            session = FakeSession(48, batch_dim="batch", logit=9.0)
            reader = reader_with(session, directory)
            self.assertTrue(reader.batchable)
            widths = [210, 800, 200, 205, 820]               # two clusters, given out of order
            readings = reader.recognize_many(self.crops(widths))
            self.assertEqual(sorted(shape[0] for shape in session.fed), [2, 3])
            self.assertEqual(readings, [reader.recognize(crop) for crop in self.crops(widths)])   # same answer as one by one

    def test_a_batch_is_capped_and_a_doubtful_line_is_gated_alone(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            session = FakeSession(48, batch_dim="batch", logit=0.0, metadata={"heocr.crnn.min_confidence": "0.9"})
            reader = reader_with(session, directory)
            readings = reader.recognize_many(self.crops([200] * (crnn.BATCH_LINES + 1)))
        self.assertEqual(sorted(shape[0] for shape in session.fed), [1, crnn.BATCH_LINES])
        self.assertEqual(readings, [""] * (crnn.BATCH_LINES + 1))   # no frame emits a character: empty, not doubtful


@unittest.skipUnless(RUNTIME, "needs the optional heocr[crnn] runtime (numpy, onnxruntime)")
class HeightTest(unittest.TestCase):
    def test_the_models_input_shape_sets_the_height(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            for height in (32, 48):
                session = FakeSession(height)
                reader = reader_with(session, directory)
                self.assertEqual(reader.height, height)
                reader.recognize(Image.new("L", (120, 40), 255))
                self.assertEqual(session.fed[-1][:3], (1, 1, height))
                self.assertEqual(session.fed[-1][3] % 4, 0)

    def test_other_heights_and_a_fixed_width_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            for session in (FakeSession(40), FakeSession(64), FakeSession(48, width_dim=256)):
                with self.assertRaisesRegex(ValueError, "incompatible image or logits dimensions"):
                    reader_with(session, directory)

    def test_declared_height_metadata_must_agree(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(reader_with(FakeSession(48, metadata={"heocr.crnn.height": "48"}), directory).height, 48)
            with self.assertRaisesRegex(ValueError, "metadata height differs"):
                reader_with(FakeSession(48, metadata={"heocr.crnn.height": "32"}), directory)

    def test_a_model_may_declare_the_filter_its_lines_are_scaled_with(self) -> None:
        import numpy as np

        crop = Image.new("L", (200, 160), 255)
        crop.paste(0, (40, 30, 43, 130))   # a thin stroke: the two filters differ on it
        with tempfile.TemporaryDirectory() as directory:
            for declared, used in ((None, "BILINEAR"), ("bilinear", "BILINEAR"), ("lanczos", "LANCZOS")):
                with self.subTest(declared=declared):
                    metadata = {} if declared is None else {"heocr.crnn.resample": declared}
                    width, tensor = reader_with(FakeSession(48, metadata=metadata), directory)._tensor(crop)
                    scaled = crop.resize((width, 48), Image.Resampling[used])
                    np.testing.assert_array_equal(tensor, 1.0 - np.asarray(scaled, dtype=np.float32) / 255.0)
            with self.assertRaisesRegex(ValueError, "unknown resample filter"):
                reader_with(FakeSession(48, metadata={"heocr.crnn.resample": "nearest"}), directory)

    def test_input_width_scales_to_the_target_height(self) -> None:
        self.assertEqual(crnn.input_width(300, 40), crnn.input_width(300, 40, 32))
        self.assertEqual(crnn.input_width(300, 40, 48), 360)
        self.assertEqual(crnn.input_width(1, 400, 48), 4)
        self.assertEqual(crnn.input_width(5000, 10, 48), 2048)


@unittest.skipUnless(RUNTIME, "needs the optional heocr[crnn] runtime (numpy, onnxruntime)")
class ConfidenceGateTest(unittest.TestCase):
    """A model may declare ``heocr.crnn.min_confidence``; a line below it is not read (None)."""

    CROP = Image.new("L", (120, 40), 255)

    def read(self, logit, metadata):
        with tempfile.TemporaryDirectory() as directory:
            return reader_with(FakeSession(32, metadata=metadata, logit=logit), directory).recognize(self.CROP)

    def test_a_confident_line_is_read_and_a_doubtful_one_is_not(self) -> None:
        gate = {"heocr.crnn.min_confidence": "0.9"}
        self.assertEqual(self.read(3.64, gate), "א")     # softmax(0, 3.64, 0) puts 0.95 on class 1
        self.assertIsNone(self.read(1.1, gate))           # 0.60
        self.assertEqual(self.read(1.1, {}), "א")         # no metadata: nothing is gated

    def test_a_line_with_no_characters_is_empty_not_doubtful(self) -> None:
        self.assertEqual(self.read(-9.0, {"heocr.crnn.min_confidence": "0.99"}), "")

    def test_an_invalid_minimum_confidence_is_refused(self) -> None:
        for value in ("0", "1.5", "-1", "high", "nan"):
            with self.subTest(value=value):
                with tempfile.TemporaryDirectory() as directory:
                    with self.assertRaisesRegex(ValueError, "minimum-confidence"):
                        reader_with(FakeSession(32, metadata={"heocr.crnn.min_confidence": value}), directory)


class MarginTest(unittest.TestCase):
    def test_the_box_grows_by_shares_of_its_height_and_stays_in_the_image(self) -> None:
        image = Image.new("L", (100, 75))
        self.assertEqual(crnn.line_box(image, [10, 20, 60, 30], 1.0), (10, 20, 60, 30))
        self.assertEqual(crnn.line_box(image, [10, 20, 60, 30], 1.0, 0.2, 0.1), (8, 19, 62, 31))
        self.assertEqual(crnn.line_box(image, [1, 1, 99, 11], 2.0, 0.5, 0.5), (0, 0, 100, 32))
        self.assertEqual(crnn.line_box(image, [10, 10, 10, 20], 1.0, 0.5, 0.5), (10, 10, 10, 20))   # empty stays empty


class RereadLinesTest(unittest.TestCase):
    def doc(self, text="קרא"):
        reader = mock.Mock()
        many_from_one(reader)
        reader.recognize.return_value = text
        return SimpleNamespace(_crnn=reader, _time_limit=None, _deadline=None, _keep_points=False)

    def test_keeping_points_does_not_replace_a_checked_cell_number_with_its_neighbours(self):
        doc = self.doc()
        doc._keep_points = True
        doc._crnn.recognize.side_effect = ["42 דבר", "12 דבר", "32 דבר", "63 ספר"]
        first = ["12 דָבר", "12 דָבר", "32 | דָבר", "63 סָפל"]
        lines = [OcrLine(text, [5, y, 70, y + 12]) for y, text in zip((5, 22, 39, 56), first)]
        with mock.patch("heocr.contract.time_up", return_value=False):
            self.assertEqual(texts(doc, Image.new("L", (100, 80), 255), lines), ["42 דבר", "12 דָבר", "32 דבר", "63 ספר"])

    def test_cell_rejects_two_vowels_on_one_letter(self):
        doc = self.doc()
        doc._keep_points = True
        doc._crnn.recognize.side_effect = ["ספר", "דבר"]
        lines = [OcrLine("סֵַפר", [5, 5, 70, 17]), OcrLine("דָבר", [5, 22, 70, 34])]
        with mock.patch("heocr.contract.time_up", return_value=False):
            self.assertEqual(texts(doc, Image.new("L", (100, 40), 255), lines), ["ספר", "דָבר"])

    def test_each_line_is_cropped_with_a_margin_clamped_and_read(self) -> None:
        image = Image.new("L", (100, 60), 255)
        lines = [OcrLine("a", [-5.0, 2.2, 50.0, 20.1]), OcrLine("b", [10.0, 30.0, 140.0, 58.0])]
        doc = self.doc()
        with mock.patch("heocr.contract.time_up", return_value=False):
            self.assertEqual(texts(doc, image, lines), ["קרא", "קרא"])
        sizes = [call.args[0].size for call in doc._crnn.recognize.call_args_list]
        self.assertEqual(sizes, [(53, 20), (95, 32)])

    def test_a_cell_line_with_a_word_another_step_put_in_keeps_its_text(self) -> None:
        lines = [OcrLine("☑ a", [5.0, 5.0, 50.0, 20.0], words=[OcrWord("☑", [40.0, 5.0, 50.0, 20.0], 100.0, inserted=True)]),
                 OcrLine("b", [5.0, 30.0, 50.0, 45.0])]
        with mock.patch("heocr.contract.time_up", return_value=False):
            self.assertEqual(texts(self.doc(), Image.new("L", (100, 60), 255), lines), ["☑ a", "קרא"])

    def test_a_sure_end_mark_the_model_left_out_is_kept(self) -> None:
        def read(first, text, confidence=93.0, settles=True):
            doc = self.doc(text)
            doc._crnn.settles_words = settles
            words = [OcrWord(word, [45.0 - 20 * k, 5.0, 60.0 - 20 * k, 20.0], confidence) for k, word in enumerate(first.split())]
            with mock.patch("heocr.contract.time_up", return_value=False):
                return texts(doc, Image.new("L", (100, 60), 255), [OcrLine(first, [5.0, 5.0, 60.0, 20.0], words=words)])

        self.assertEqual(read("האם נקרא?", "האם נקרא"), ["האם נקרא?"])
        self.assertEqual(read("הספר נקרא.", "הספר נקרא"), ["הספר נקרא."])
        self.assertEqual(read("(מה נקרא)?", "(מה נקרא)"), ["(מה נקרא)?"])
        for first, text, *rest in (("הספר נקרא.", "הספר נקרא", 70.0),       # a speck, for all Tesseract knows
                                   ("הספר נקרא.", "הספר נקרא", 93.0, False),  # a reader this was not measured with
                                   ("הספר נקרא.", "הספר נקרע"),              # other letters
                                   ("הספר נקרא.", "הספר נקרא,"),             # the model saw another mark
                                   ("הספר נקרא...", "הספר נקרא"),            # a dot leader
                                   ("הספר. נקרא", "הספר נקרא"),              # not the end of the line
                                   ("ספר א.", "ספר א"),                      # one letter: a list label
                                   ("עמוד 12.", "עמוד 12")):                 # a number
            with self.subTest(first=first, text=text):
                self.assertEqual(read(first, text, *rest), [text])

    def test_a_line_tesseract_read_as_blank_is_not_read(self) -> None:
        image = Image.new("L", (100, 60), 255)
        doc = self.doc()
        with mock.patch("heocr.contract.time_up", return_value=False):
            self.assertEqual(texts(doc, image, [OcrLine("  ", [10.0, 10.0, 50.0, 20.0]), OcrLine("a", [10.0, 30.0, 50.0, 40.0])]),
                             ["", "קרא"])
        self.assertEqual(doc._crnn.recognize.call_count, 1)

    def test_a_doubtful_line_keeps_tesseracts_text_and_a_group_with_none_read_is_left_alone(self) -> None:
        image = Image.new("L", (100, 60), 255)
        lines = [OcrLine("אבג", [10.0, 10.0, 50.0, 20.0]), OcrLine("דהו", [10.0, 30.0, 50.0, 40.0])]
        doc = self.doc()
        doc._crnn.recognize.side_effect = [None, "קרא"]
        with mock.patch("heocr.contract.time_up", return_value=False):
            self.assertEqual(texts(doc, image, lines), ["אבג", "קרא"])
            doc._crnn.recognize.side_effect = [None, None]
            self.assertIsNone(crnn.reread_lines(doc, image, lines))
            doc._crnn.recognize.side_effect = None
            self.assertEqual(texts(doc, image, [OcrLine("", [10.0, 10.0, 50.0, 20.0])]), [""])

    def test_an_unreadable_box_or_expired_time_leaves_the_group_to_tesseract(self) -> None:
        image = Image.new("L", (100, 60), 255)
        doc = self.doc()
        with mock.patch("heocr.contract.time_up", return_value=False):
            self.assertIsNone(crnn.reread_lines(doc, image, [OcrLine("a", [10.0, 10.0, 10.0, 20.0])]))
            self.assertIsNone(crnn.reread_lines(doc, image, [OcrLine("a", [200.0, 10.0, 300.0, 20.0])]))
        with mock.patch("heocr.contract.time_up", return_value=True):
            self.assertIsNone(crnn.reread_lines(doc, image, [OcrLine("a", [1.0, 1.0, 50.0, 20.0])]))


class HeadedRowsTest(unittest.TestCase):
    def test_row_major_table_uses_the_full_line_reading(self) -> None:
        from heocr.pdf.ocrrows import Piece, TableRows

        words = [OcrWord(text, [x, 10, x + 12, 20], 90)
                 for x, text in ((136, "חשבון"), (119, "משפחתי"), (72, "55"), (30, "110"))]
        line = OcrLine("חשבון משפחתי 55 110", [30, 10, 148, 20], [90] * 4, words=words)
        label, count, amount = (Piece(line, part) for part in (words[:2], words[2:3], words[3:]))
        table = TableRows([[[label], [count], [amount]]], [line], row_major=True)
        image = Image.new("L", (160, 50), 255)
        doc = SimpleNamespace()
        reading = crnn.LineReading("חשבון שגרתי 55 110", confidence=.98)
        with mock.patch.object(crnn, "reread_lines", return_value=[reading]) as read:
            cells = crnn.read_row_tables(doc, image, [table])
        read.assert_called_once_with(doc, image, [line], whole_rows=True)
        self.assertEqual({key: value[0] for key, value in cells.items()},
                         {id(label): "חשבון שגרתי", id(count): "55", id(amount): "110"})

        with mock.patch.object(crnn, "reread_lines",
                               return_value=[reading._replace(text="חשבוןשגרתי 55 110")]):
            self.assertEqual(crnn.read_row_tables(doc, image, [table]), {})


class FormEntryTest(unittest.TestCase):
    """The entries are found on the blue-only mask, so the CRNN must read that mask, not the page."""

    def test_the_crnn_reads_the_blue_only_crop_not_the_printed_page(self) -> None:
        from PIL import ImageDraw

        from heocr.ocr.tesseract import OcrResult, OcrWord
        from heocr.pdf.formtext import recover_colored_form_entries

        rgb = Image.new("RGB", (800, 400), (255, 255, 255))
        draw = ImageDraw.Draw(rgb)
        boxes = [(300, 40, 420, 56), (300, 120, 420, 136), (300, 200, 420, 216)]
        for box in boxes:
            draw.rectangle(box, fill=(0, 0, 200))
        draw.rectangle((250, 36, 330, 60), fill=(0, 0, 0))      # a printed label overlapping the first entry
        draw.rectangle((40, 300, 700, 390), fill=(0, 0, 0))     # enough black print for the ink test
        texts = ["אבגד", "הוזח", "טיכל"]

        class Engine:
            psm, lang = 3, "heb"

            def __init__(self):
                self.rereads = 0

            def recognize(self, image, dpi=None, psm=None):
                if psm == 11:
                    return OcrResult([OcrLine(t, list(map(float, b)), [90.0], words=[OcrWord(t, list(map(float, b)), 90.0)])
                                      for t, b in zip(texts, boxes)])
                text, box = texts[self.rereads], boxes[self.rereads]
                self.rereads += 1
                return OcrResult([OcrLine(text, list(map(float, box)), [90.0], words=[OcrWord(text, list(map(float, box)), 90.0)])])

        crops = []
        reader = mock.Mock()
        many_from_one(reader)
        reader.recognize.side_effect = lambda crop: (crops.append(crop.copy()), "קרנן")[1]
        marks: list = []
        entries = recover_colored_form_entries(Engine(), rgb, rgb.convert("L"), OcrResult([]), [], 150, lambda: False,
                                               crnn=reader, crnn_read=marks)
        self.assertEqual([e.text for e in entries], ["קרנן"] * 3)
        self.assertEqual(len(marks), 3)
        first = crops[0]
        histogram = first.histogram()
        self.assertEqual(histogram[0] + histogram[255], first.width * first.height)   # a mask: no grey
        self.assertLess(histogram[0], 121 * 17 + 40)     # about the blue rectangle, not the 80x24 label too
        # a reader that is not confident reads nothing: the entries stay Tesseract's
        doubtful = mock.Mock()
        many_from_one(doubtful)
        doubtful.recognize.return_value = None
        marks = []
        kept = recover_colored_form_entries(Engine(), rgb, rgb.convert("L"), OcrResult([]), [], 150, lambda: False,
                                            crnn=doubtful, crnn_read=marks)
        self.assertEqual(([e.text for e in kept], marks), (texts, []))
        # without a reader, the entries are Tesseract's, unchanged
        plain = recover_colored_form_entries(Engine(), rgb, rgb.convert("L"), OcrResult([]), [], 150, lambda: False)
        self.assertEqual([e.text for e in plain], texts)


class PageGateTest(unittest.TestCase):
    def test_a_reader_that_trusts_no_line_leaves_the_pages_text_to_tesseract(self) -> None:
        from tests.synth.pdf import PdfPage, lines_block, make_pdf

        scan = PdfPage(images=[(0, 0, 595, 842)], image_gray=0xFF)
        digital = PdfPage(lines=lines_block(["בגינה צומחים פרחים", "החלון פונה מערבה"]))
        pdf = make_pdf([scan, digital])
        options = {"tesseract": FAKE, "ocr_model": "heb", "check_numbers": False}
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(os.environ, {"FAKE_TESSDATA": directory}):
            os.environ.pop("TESSDATA_PREFIX", None)
            (Path(directory) / "heb.traineddata").write_bytes(b"fake heb model")
            baseline = heocr.extract(pdf, **options)
            with mock.patch("heocr.ocr.crnn.CrnnReader") as constructor:
                reader = constructor.return_value
                many_from_one(reader)
                reader.recognize.return_value = None
                reader.version, reader.sha256 = "onnxruntime test", "0" * 64
                gated = heocr.extract(pdf, **options, crnn_model="local.onnx", crnn_sha256="0" * 64)
        for old, new in zip(baseline.blocks, gated.blocks, strict=True):
            self.assertEqual([line.text for line in old.lines or []], [line.text for line in new.lines or []])
            if old.source == "ocr":
                self.assertIn("crnn_low_confidence", new.flags)
                self.assertNotEqual((new.ocr or {}).get("engine"), "crnn")
        self.assertEqual(heocr.validate(gated.to_dict()), [])


class CellReadingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        tessdata = Path(self.tmp.name) / "tessdata"
        tessdata.mkdir()
        (tessdata / "heb.traineddata").write_bytes(b"fake heb model")
        cells = Path(self.tmp.name) / "cells.json"
        cells.write_text(json.dumps({str(k): v for k, v in TEXTS.items()}), encoding="utf-8")
        patcher = mock.patch.dict(os.environ, {"FAKE_TESSDATA": str(tessdata), "FAKE_CELLS": str(cells)})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("TESSDATA_PREFIX", None)

    def test_default_table_reading_is_unchanged_and_cells_carry_no_crnn_flag(self) -> None:
        doc = heocr.extract(scanned_pdf(scan(LEVELS)), tesseract=FAKE)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual([[c.text for c in row] for row in table.cells],
                         [["שם", "תפקיד", "סכום"], ["ספק א", "מנהל", "100"], ["ספק ב", "עובד", "200"]])
        self.assertTrue(all("crnn_cell_read" not in c.flags for row in table.cells for c in row))

    def test_a_mostly_latin_cell_stays_tesseracts_with_its_label(self) -> None:
        Path(os.environ["FAKE_CELLS"]).write_text(json.dumps({str(k): "Flat 12 unit" if text == "מנהל" else text for k, text in TEXTS.items()}), encoding="utf-8")
        with mock.patch("heocr.ocr.crnn.CrnnReader") as constructor:
            reader = constructor.return_value
            many_from_one(reader)
            reader.recognize.return_value = "Flat 17 unit"
            reader.version = "onnxruntime test"
            reader.sha256 = "0" * 64
            doc = heocr.extract(scanned_pdf(scan(LEVELS)), tesseract=FAKE, crnn_model="local.onnx", crnn_sha256="0" * 64)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        cell, = [c for row in table.cells for c in row if c.text == "Flat 12 unit"]
        self.assertNotIn("crnn_cell_read", cell.flags)
        self.assertIn("number_readers_differ", cell.flags)
        self.assertIn(("12", "17", False), [(e["first"], e["second"], e["used"]) for e in table.checks["number_readings"]])
        self.assertTrue(all(reading["model"] != "crnn" for reading in cell.readings or ()))

    def test_short_reading_needs_a_broad_mark_when_the_line_reader_is_silent(self) -> None:
        # Same reading and confidence, different ink. Use the middle cell of a synthetic grid.
        for sign, wide, flagged in (("x", True, True), ("x", False, False), ("ה", True, True), ("ה", False, False),
                                   ("אב", False, False), ("+", False, False), ("-", True, False), ("..", True, False),
                                   ("7", True, False), ("מנהל", True, False)):
            image = scan(LEVELS)
            draw = ImageDraw.Draw(image)
            draw.rectangle((px(240), px(345), px(360), px(375)), fill=255)
            if sign == "+":
                # The fake reader keys the label on grey level 80. Give it a heavy printed plus.
                draw.line((px(295), px(360), px(305), px(360)), fill=80, width=px(2))
                draw.line((px(300), px(355), px(300), px(365)), fill=80, width=px(2))
            else:
                radius = 10 if wide else 2
                for slope in (-1, 1):
                    draw.line((px(300 - radius), px(360 - radius * slope), px(300 + radius), px(360 + radius * slope)),
                              fill=80, width=3)
            cells = {str(k): sign if text == "מנהל" else text for k, text in TEXTS.items()}
            Path(os.environ["FAKE_CELLS"]).write_text(json.dumps(cells), encoding="utf-8")
            with self.subTest(sign=sign, wide=wide), mock.patch("heocr.ocr.crnn.CrnnReader") as constructor:
                reader = constructor.return_value
                many_from_one(reader)
                reader.recognize.return_value = None  # it saw nothing it could read
                reader.settles_words = False  # This stub cannot reread the other cells for decimal points.
                reader.version = "onnxruntime test"
                reader.sha256 = "0" * 64
                doc = heocr.extract(scanned_pdf(image), tesseract=FAKE, crnn_model="local.onnx", crnn_sha256="0" * 64)
                (table,) = [b for b in doc.blocks if b.kind == "table"]
                cell = table.cells[1][1]
                self.assertEqual(cell.text, sign)
                self.assertEqual("table_cell_unconfirmed" in cell.flags, flagged)
                self.assertEqual(any((entry.detail or "").startswith("row 1, column 1: a sign or two") for entry in doc.unread), flagged)

    def test_with_a_crnn_model_the_cells_are_read_by_it(self) -> None:
        with mock.patch("heocr.ocr.crnn.CrnnReader") as constructor:
            reader = constructor.return_value
            many_from_one(reader)
            reader.recognize.return_value = "קרנן"
            reader.version = "onnxruntime test"
            reader.sha256 = "0" * 64
            doc = heocr.extract(scanned_pdf(scan(LEVELS)), tesseract=FAKE, crnn_model="local.onnx", crnn_sha256="0" * 64)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        cells = [c for row in table.cells for c in row]
        self.assertEqual(len(cells), 9)
        self.assertTrue(all(c.text == "קרנן" and "crnn_cell_read" in c.flags for c in cells))
        self.assertGreaterEqual(reader.recognize.call_count, 9)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        self.assertNotIn("local.onnx", doc.to_json())


class TableReaderScope(unittest.TestCase):
    def setUp(self):
        self.engine = SimpleNamespace(lang="heocr_modern_measured")
        self.doc = SimpleNamespace(_ocr_settings={"line_reader": True}, _ocr_engines={}, _crnn=None, components={}, flags=[])

    def test_scoped_and_cached(self):
        original = self.doc._crnn = SimpleNamespace(sha256=models.LINE_READER.sha256)
        with mock.patch.object(models, "locate", return_value=Path("installed.onnx")), mock.patch.object(crnn, "CrnnReader") as load:
            for _ in range(2):
                table = crnn.table_document(self.doc, self.engine)
                self.assertIs(table._crnn, load.return_value)
                self.assertIs(self.doc._crnn, original)
                self.assertIs(crnn.table_document(table, self.engine), table)
            load.assert_called_once_with(Path("installed.onnx"), models.TABLE_LINE_READER.sha256)

    def test_without_settings_keeps_document(self):
        doc = SimpleNamespace()
        self.assertIs(crnn.table_document(doc, self.engine), doc)

    def test_first_use_downloads_once_and_checks_the_pin(self):
        model = models.TABLE_LINE_READER
        self.assertIs(models.other_files()[models.internal_model_name(model.public_id)], model)
        self.assertIn("/resolve/" + model.hf_revision + "/", model.url)
        with mock.patch.dict(os.environ, HF_HUB_OFFLINE="0"), mock.patch.object(
            models, "download", return_value=Path("cell.onnx")
        ) as fetch, mock.patch.object(crnn, "CrnnReader") as load:
            for _ in range(2):
                self.assertIs(crnn.table_document(self.doc, self.engine)._crnn, load.return_value)
            fetch.assert_called_once_with("heocr-reader-table-v1.2", timeout=10)
            load.assert_called_once_with(Path("cell.onnx"), model.sha256)

    def test_offline_and_deadline_never_fetch_and_failure_falls_back_once(self):
        with mock.patch.object(models, "download", side_effect=TimeoutError) as fetch:
            for offline, deadline in (("YES", None), ("0", 0)):
                self.doc._ocr_engines.clear()
                self.doc._deadline = deadline
                with mock.patch.dict(os.environ, HF_HUB_OFFLINE=offline):
                    self.assertIs(crnn.table_document(self.doc, self.engine), self.doc)
            fetch.assert_not_called()
            self.doc._deadline = None
            self.doc._ocr_engines.clear()
            with mock.patch.dict(os.environ, HF_HUB_OFFLINE="0"):
                for _ in range(2):
                    self.assertIs(crnn.table_document(self.doc, self.engine), self.doc)
            fetch.assert_called_once()
            self.assertFalse(self.doc.components)

    def test_missing_or_corrupt(self):
        with tempfile.TemporaryDirectory() as root, mock.patch("heocr.models.cache_dir", return_value=Path(root)):
            self.assertIs(crnn.table_document(self.doc, self.engine), self.doc)
            self.doc._ocr_engines.clear()
            (Path(root) / "heocr-reader-table-v1.2.onnx").write_bytes(b"wrong")
            self.assertIs(crnn.table_document(self.doc, self.engine), self.doc)
            self.assertFalse(self.doc.components)

    def test_other_routes_and_overrides(self):
        with mock.patch.object(crnn, "CrnnReader") as load:
            self.assertIs(crnn.table_document(self.doc, SimpleNamespace(lang="heocr_pointed")), self.doc)
            for settings in ({"line_reader": False}, {"line_reader": True, "crnn_model": "custom"}):
                self.doc._ocr_settings = settings
                self.assertIs(crnn.table_document(self.doc, self.engine), self.doc)
            self.doc._ocr_settings = {"line_reader": True}
            self.doc._crnn = object()
            self.assertIs(crnn.table_document(self.doc, self.engine), self.doc)
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
