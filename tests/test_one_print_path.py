"""One page path for all print: the per-page pointed probe and the letter-gated pass (invented images and strings)."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from heocr import extract
from heocr.models import LINE_READER
from heocr.ocr import crnn, pieces as found
from heocr.ocr.crnn import LineReading
from heocr.ocr.tesseract import OcrLine, OcrWord

PLAIN = "הילד הלך לגן עם אמא"
POINTED = "הַיֶּלֶד הָלַךְ לַגַּן עִם אִמָּא"
SOME = "הַיֶּלֶד הלך לגן עם אמא"  # three pointed letters, then none
OTHER_LETTERS = "הַיֶּלֶד הָלַךְ לַגַּן עִם אַבָּא"


class _Reader:
    """A line reader that reads every crop as the next text it was given, with the confidence given."""

    def __init__(self, texts, confidence=0.9, sha=LINE_READER.sha256):
        self.texts, self.confidence, self.sha256, self.crops = list(texts), confidence, sha, []
        self.alphabet = frozenset(POINTED + OTHER_LETTERS + " 0123456789")

    def read_many(self, crops, **options):
        self.crops.append([crop.size for crop in crops])
        return [LineReading(self.texts.pop(0), confidence=self.confidence) for _ in crops]


def _doc(on=True):
    return SimpleNamespace(options={}, flags=[], components={}, _ocr_engines={}, _deadline=None, _pointed_pass=on,
                           _pointed_probe=None)


def _crop(_):
    return Image.new("L", (40, 12), 255)


class ProbeTest(unittest.TestCase):
    def test_five_lines_spread_evenly_over_lines_with_hebrew(self):
        texts = [PLAIN if i % 3 else "12" for i in range(15)]  # every third line is a page number: not probed
        chosen = crnn._probe_indexes(texts)
        self.assertEqual(len(chosen), crnn.POINTED_PROBE_LINES)
        self.assertEqual((chosen[0], chosen[-1]), (1, 14))
        self.assertTrue(all(texts[i] == PLAIN for i in chosen))
        self.assertEqual(crnn._probe_indexes([PLAIN, "אב", PLAIN]), [0, 2])

    def test_marks_appear_by_density_or_in_a_few_lines(self):
        def appear(texts):
            return crnn.marks_appear([LineReading(text) for text in texts])[0]

        self.assertTrue(appear([POINTED] * 5))
        self.assertFalse(appear([PLAIN] * 5))
        self.assertFalse(appear([POINTED]))  # too few letters for the density rule, one marked line
        self.assertTrue(appear([SOME, SOME, PLAIN, PLAIN, PLAIN]))  # partly pointed prose
        self.assertFalse(appear([SOME, PLAIN, PLAIN, PLAIN, PLAIN]))

    def test_marks_appear_uses_the_route_constants(self):
        from heocr.ocr import routes

        with patch.object(routes, "POINTED_MIN_DENSITY", 0.99):
            self.assertFalse(crnn.marks_appear([LineReading(PLAIN)] * 4 + [LineReading(POINTED)])[0])


class PassTest(unittest.TestCase):
    def _page(self, firsts, seconds, confidence=0.9, doc=None):
        doc = doc or _doc()
        reader = _Reader(seconds, confidence)
        with patch.object(crnn, "_local_pointed_reader", lambda d: reader):
            chosen, signal = crnn.pointed_page(doc, _crop, firsts)
        return doc, reader, chosen, signal

    def test_no_marks_change_nothing_and_read_only_the_probe(self):
        firsts = [(PLAIN, 0.8)] * 8
        doc, reader, chosen, signal = self._page(firsts, [PLAIN] * 5)
        self.assertEqual((chosen, signal, doc.flags), ([None] * 8, None, []))
        self.assertEqual([len(sizes) for sizes in reader.crops], [5])

    def test_letter_gate_takes_marks(self):
        firsts = [(PLAIN, 0.8)] * 6 + [("שלום", 0.8)]
        doc, reader, chosen, signal = self._page(firsts, [POINTED] * 5 + [POINTED] * 6 + ["שָׁלוֹם"])
        self.assertEqual([c.text if c else None for c in chosen], [POINTED] * 6 + ["שָׁלוֹם"])
        self.assertEqual([len(sizes) for sizes in reader.crops], [5, 7])  # the probe, then every line
        self.assertEqual(doc.flags, ["pointed_lines_reread"])
        self.assertEqual((signal["lines"], signal["taken_same_letters"], signal["taken_by_confidence"]), (7, 7, 0))
        self.assertEqual(signal["probe_lines"], 5)

    def test_other_letters_need_a_clearly_surer_reading(self):
        for first, taken in ((0.80, True), (0.86, False), (None, False)):
            with self.subTest(first=first):
                firsts = [(PLAIN, 0.5)] * 5 + [(PLAIN, first)]
                _, _, chosen, _ = self._page(firsts, [POINTED] * 5 + [POINTED] * 5 + [OTHER_LETTERS], confidence=0.9)
                self.assertEqual(chosen[5] is not None, taken)
                self.assertEqual(chosen[0].text, POINTED)

    def test_numbers_and_empty_readings_never_come_from_the_arbitration(self):
        firsts = [(PLAIN, 0.5)] * 5 + [("סעיף 12 לחוק", 0.1), ("סעיף לחוק", 0.1), ("אבג", 0.1)]
        _, _, chosen, _ = self._page(firsts, [POINTED] * 5 + [POINTED] * 5 + ["סָעִיף 13 לַחוֹק", " ", "אבג"])
        self.assertEqual(chosen[5:], [None, None, None])

    def test_off_without_the_reader_option_or_default_mode(self):
        firsts = [(PLAIN, 0.8)] * 5
        for doc, reader in ((_doc(), None), (_doc(on=False), _Reader([POINTED] * 10))):
            with self.subTest(on=doc._pointed_pass), patch.object(crnn, "_local_pointed_reader", lambda d: reader):
                self.assertEqual(crnn.pointed_page(doc, _crop, firsts), ([None] * 5, None))
        doc = _doc()
        doc.options["crnn"] = {"pointed_lines": False}
        self.assertEqual(self._page(firsts, [POINTED] * 10, doc=doc)[2:], ([None] * 5, None))

    def test_scan_lines_keep_the_modern_reading_when_marks_do_not_appear(self):
        doc = _doc()
        lines = [SimpleNamespace(text=PLAIN, _words=((PLAIN, 80.0),))] * 5
        readings = [LineReading(PLAIN, confidence=0.8)] * 4 + [None]
        with patch.object(crnn, "_local_pointed_reader", lambda d: _Reader([PLAIN] * 5)):
            self.assertIsNone(crnn._pointed_page_lines(doc, _Reader([]), Image.new("L", (50, 50)), [(0, 0, 9, 9)] * 5,
                                                       lines, readings))
        self.assertIsNone(doc._pointed_probe)
        with patch.object(crnn, "_local_pointed_reader", lambda d: _Reader([POINTED] * 10)):
            out = crnn._pointed_page_lines(doc, _Reader([]), Image.new("L", (50, 50)), [(0, 0, 9, 9)] * 5, lines, readings)
        self.assertEqual([r.text for r in out], [POINTED] * 5)  # a line the modern reader left to Tesseract too
        self.assertEqual(out[0].confidence, 0.8)  # a reading that only gained marks keeps its own scores
        self.assertEqual(doc._pointed_probe["taken_same_letters"], 5)
        other = _Reader([], sha="0" * 64)
        self.assertIsNone(crnn._pointed_page_lines(doc, other, Image.new("L", (9, 9)), [(0, 0, 5, 5)], lines[:1], readings[:1]))


class PhotoTest(unittest.TestCase):
    def test_pieces_are_read_from_the_cuts_the_line_model_sees(self):
        image = Image.new("RGB", (400, 300), "white")
        tilted = [found.Piece((200.0, 40.0 + 40 * i), 300.0, 20.0, 0.08) for i in range(6)]
        read = [(OcrLine(PLAIN, piece.bbox(), [70.0] * 5, (str(i), "0"),
                         [OcrWord(word, [10 * k, 0, 10 * k + 9, 9], 70.0) for k, word in enumerate(PLAIN.split())]), i)
                for i, piece in enumerate(tilted)]
        gray = image.convert("L")
        expected = [found.cut(gray, piece, found._near(tilted, i), 255)[0].size for i, piece in enumerate(tilted)]
        reader = _Reader([POINTED] * 5 + [POINTED] * 6)
        doc = _doc()
        with patch.object(crnn, "_local_pointed_reader", lambda d: reader):
            out, signal = crnn.pointed_pieces(doc, image, tilted, read)
        self.assertEqual(reader.crops[1], expected)  # the straightened piece, not a crop of its box
        self.assertNotEqual(expected[0], tuple(int(v) for v in (tilted[0].bbox()[2] - tilted[0].bbox()[0],
                                                                tilted[0].bbox()[3] - tilted[0].bbox()[1])))
        self.assertEqual([line.text for line, _ in out], [POINTED] * 6)
        self.assertEqual([i for _, i in out], list(range(6)))
        line = out[0][0]
        self.assertEqual([w.bbox for w in line.words], [w.bbox for w in read[0][0].words])  # each word keeps its box
        self.assertEqual(line.confidences, [70.0] * 5)
        self.assertEqual(signal["taken_same_letters"], 6)

    def test_unpointed_photo_and_missing_reader_leave_the_reading(self):
        piece = found.Piece((100.0, 40.0), 150.0, 20.0, 0.0)
        read = [(OcrLine(PLAIN, piece.bbox(), [70.0] * 5, ("0", "0"), []), 0)]
        for reader in (_Reader([PLAIN]), None):
            with self.subTest(reader=reader), patch.object(crnn, "_local_pointed_reader", lambda d: reader):
                out, signal = crnn.pointed_pieces(_doc(), Image.new("L", (300, 100), 255), [piece], read)
            self.assertIs(out, read)
            self.assertIsNone(signal)


class RoutingTest(unittest.TestCase):
    def _extract(self, **kwargs):
        from io import BytesIO

        out = BytesIO()
        Image.new("L", (300, 200), 250).save(out, "PNG")
        with patch("heocr.pdf.reader._ocr_page"):
            return extract(out.getvalue(), **kwargs)

    def test_only_the_default_model_probes_pages(self):
        with patch("heocr.ocr.routes.pointed_line_reader_here", return_value=True):
            self.assertTrue(self._extract()._pointed_pass)
            for kwargs in ({"ocr_pointed": False}, {"ocr_model": "pointed"}, {"ocr_model": "old-print"}):
                with self.subTest(kwargs=kwargs):
                    self.assertFalse(self._extract(**kwargs)._pointed_pass)

    def test_with_the_reader_here_the_document_is_not_switched(self):
        from heocr.ocr import pointed_hint

        with (patch("heocr.ocr.routes.pointed_line_reader_here", return_value=True),
              patch.object(pointed_hint, "sample") as sample):
            doc = self._extract()
        sample.assert_not_called()
        self.assertEqual(doc._ocr_settings["model"], "heocr_modern_measured")
        self.assertIsNone(doc._pointed_evidence)
        self.assertNotIn("suggestion", doc.options["ocr"].get("model_route", {}))

    def test_without_the_reader_the_pass_is_off_and_the_hint_runs(self):
        from heocr.ocr import pointed_hint

        with (patch("heocr.ocr.routes.pointed_line_reader_here", return_value=False),
              patch.object(pointed_hint, "sample", return_value=(0, 0)) as sample):
            doc = self._extract()
        sample.assert_called()
        self.assertFalse(doc._pointed_pass)


if __name__ == "__main__":
    unittest.main()
