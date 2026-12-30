"""A page decision never runs a second page OCR or sends an unselected crop to another model."""
import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from heocr import cli, extract, models
from heocr.contract import Block, Document, Line
from heocr.ocr import auto_pointed as auto, crnn


def words(marked, total):
    return " ".join(["בַּיִת"] * marked + ["בית"] * (total - marked))


def page(*texts):
    lines = [Line(text, [1, i * 10, 41, i * 10 + 9]) for i, text in enumerate(texts)]
    block = Block("text", text="\n".join(texts), lines=lines, source="ocr")
    return block, [(block, line) for line in lines], [line.bbox for line in lines]


class AutoPointedTest(unittest.TestCase):
    def setUp(self):
        self.doc = Document("0" * 64, 0, "png", "")
        self.image = Image.new("L", (50, 50), 255)
        self.reader = SimpleNamespace(alphabet=set("ביתאדג ִַָּ"), settles_words=False,
                                      read_many=Mock(), min_confidence=0.1, sha256=models.FULLYPOINTED_LINE_READER.sha256)
        self.original_loader = crnn._fullypointed_reader
        self.loader = self.enterContext(patch.object(crnn, "_fullypointed_reader", return_value=self.reader))

    def apply(self, texts, indexes=None, **kwargs):
        b, pairs, boxes = page(*texts)
        signals = {}
        chosen = list(range(len(texts))) if indexes is None else indexes
        auto.reread(self.doc, signals, [b], self.image, pairs, boxes, chosen, [texts[i] for i in chosen], **kwargs)
        return signals["ocr_pointed_reader"], b

    def test_count_hebrew_runs_only(self):
        self.assertEqual(auto.measure("אָ אֵב־בית ABC123 דָּג א֖ב בֿב אְֽב"), (3, 6))
        self.assertEqual(auto.measure("אב֑ גדֽ הוׁ זחּ טיְ"), (3, 5))
        self.assertEqual(auto.measure(""), (0, 0))

    def test_short_and_sparse_pages_never_touch_the_other_file(self):
        for marked, total, reason in ((19, 19, "too_few_words"), (60, 100, "below_threshold"),
                                      (0, 20, "below_threshold"), (0, 0, "too_few_words")):
            first = words(marked, total)
            signal, b = self.apply([first])
            self.assertEqual(signal["reason"], reason)
            self.assertEqual((signal["words"], signal["marked"]), (total, marked))
            self.assertEqual(b.text, first)
        self.assertEqual(self.apply([words(20, 20)], [])[0]["reason"], "no_pointed_lines")
        self.loader.assert_not_called()

    def test_boundary_and_missing_file(self):
        self.loader.return_value = None
        for text in (words(61, 100), words(20, 20)):
            signal, b = self.apply([text])
            self.assertEqual(signal["reader"], "pointed")
            self.assertEqual(signal["reason"], "model_unavailable")
            self.assertEqual(b.text, text)
        self.assertEqual(self.doc.flags, [])

    def test_chosen_boxes_only_and_keep_weak_line(self):
        first = [words(10, 10), words(10, 10), words(10, 10)]
        other = words(8, 10)
        self.reader.read_many.return_value = [crnn.LineReading(other, confidence=.7999), crnn.LineReading(other, confidence=.8)]
        with patch.object(self.image, "crop", wraps=self.image.crop) as crop:
            signal, b = self.apply(first, [0, 2])
        self.assertEqual([x.args[0] for x in crop.call_args_list], [[1, 0, 41, 9], [1, 20, 41, 29]])
        self.assertEqual(self.reader.read_many.call_count, 1)
        self.assertEqual(self.reader.read_many.call_args.kwargs["convention_evidence"], [first[0], first[2]])
        self.assertEqual(signal["changed"], 1)
        self.assertEqual(b.text, "\n".join([first[0], first[1], other]))
        self.assertEqual(b.lines[2].bbox, [1, 20, 41, 29])
        # The very next page of this same document is bare.
        self.assertEqual(self.apply([words(0, 80)])[0]["reader"], "pointed")
        self.reader.read_many.assert_called_once()

    def test_refusal_empty_and_failure_leave_the_first_lines(self):
        text = words(30, 30)
        for reading in (None, crnn.LineReading("", confidence=.99), crnn.LineReading("אחר", confidence=None)):
            self.reader.read_many.return_value = [reading]
            self.assertEqual(self.apply([text])[1].text, text)
        self.reader.read_many.side_effect = ValueError("invented inference error")
        signal, b = self.apply([text])
        self.assertEqual(signal["reason"], "read_failed")
        self.assertEqual(b.text, text)

    def test_only_one_inference_on_the_marks_path(self):
        text, other = words(22, 22), words(21, 22)

        def read(crops, *, logits_out, **kwargs):
            logits_out.append(object())
            return [crnn.LineReading(other, confidence=.99)]

        self.reader.read_many.side_effect = read
        signal, b = self.apply([text], mode="arbitrate", sure=[.8])
        self.assertEqual(b.text, other)
        self.assertEqual(signal["changed"], 1)
        self.reader.read_many.assert_called_once()

    def test_ordinary_reader_override_and_disable(self):
        parse = cli._parser().parse_args
        for argv, option in (([], True), (["--no-ocr-pointed"], False),
                             (["--ocr-pointed", "pointed"], "pointed"), (["--ocr-pointed", "fullypointed"], "fullypointed")):
            self.assertEqual(parse(argv).ocr_pointed, option)
            doc = extract(b"invented text", ocr_pointed=option)
            self.assertEqual(doc._auto_pointed, option is True)
            if isinstance(option, str):
                self.assertEqual(doc.options["ocr"]["pointed_reader"], option)
            self.assertEqual(doc._ocr_settings.get("detect_pointed", False), option is not False)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse(["--no-ocr-pointed", "--ocr-pointed", "pointed"])

    def test_automatic_reader_is_local_and_uses_code_limit(self):
        # Use the real loader here, with invented model handles and no network.
        with patch.object(models, "locate", return_value="invented"), patch.object(crnn, "CrnnReader", return_value=self.reader), \
                patch("heocr.ocr.nakdan.installed_prior", return_value=None), patch.object(models, "download") as download:
            reader = self.original_loader(self.doc, automatic=True)
            self.assertEqual(reader.min_confidence, .80)
            download.assert_not_called()

    def test_automatic_missing_model_is_silent_and_cached(self):
        with patch.object(models, "locate", side_effect=models.ModelError("absent")) as locate, \
                patch.object(models, "download") as download:
            for _ in range(2):
                self.assertIsNone(self.original_loader(self.doc, automatic=True))
            locate.assert_called_once()
            download.assert_not_called()
            self.assertEqual(self.doc.flags, [])
            self.assertEqual(self.doc.components, {})

    def test_scan_evidence_is_local_and_excludes_camera_images(self):
        from heocr.pdf.reader import _auto_pointed_scan

        self.doc._auto_pointed = True

        def eligible(page=None, flags=(), **options):
            args = dict(scanned=True, camera_jpeg=False, photo_turn=None, rectified=[])
            args.update(options)
            return _auto_pointed_scan(self.doc, page, {"dpi": 300, "image_format": "png"}, flags, 600, 800, **args)

        self.assertTrue(eligible())
        self.assertTrue(eligible(page=object()))
        self.assertFalse(eligible(flags=["dpi_assumed"]))
        for option in (dict(camera_jpeg=True), dict(photo_turn=90), dict(rectified=[1]), dict(scanned=False)):
            self.assertFalse(eligible(**option))
        self.doc._photo = True
        self.assertFalse(eligible(page=object()))
        self.doc._photo = False
        self.assertTrue(eligible())
        self.doc._auto_pointed = False
        self.assertFalse(eligible())

    def test_direct_route_reuses_the_same_boxes_and_orders(self):
        original = words(0, 12)
        marked = words(12, 12)
        block, pairs, boxes = page(original, original)
        self.doc._crnn = SimpleNamespace(
            sha256=models.POINTED_LINE_READER.sha256, alphabet=self.reader.alphabet,
            convention_aware=True, settles_words=False, version="invented",
            read_many=Mock(return_value=[crnn.LineReading(marked, confidence=.95)] * 2))
        self.reader.read_many.return_value = [crnn.LineReading(words(9, 12), confidence=.91), None]
        signals = {}
        with patch.object(self.image, "crop", wraps=self.image.crop) as crop:
            crnn.read_page_lines(self.doc, [block], self.image, 1, selection=signals)
        self.assertEqual([c.args[0] for c in crop.call_args_list[:2]], [c.args[0] for c in crop.call_args_list[-2:]])
        self.assertEqual([line.bbox for line in block.lines], boxes)
        self.assertEqual([line.text for line in block.lines], [words(9, 12), marked])
        self.assertEqual(signals["ocr_pointed_reader"]["changed"], 1)
        self.doc._crnn.read_many.assert_called_once()
        self.reader.read_many.assert_called_once()
