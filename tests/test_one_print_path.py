"""One page path for all print: the per-page pointed probe and the marks put onto the first reading (invented images and strings)."""
import os
import unicodedata
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from heocr import extract
from heocr.contract import Block, Line
from heocr.models import LINE_READER
from heocr.ocr import crnn, pieces as found
from heocr.ocr.crnn import LineReading
from heocr.ocr.tesseract import OcrLine, OcrWord
from tests.test_pointed_marks import ALPHABET, frames_of, model_view

PLAIN = "הילד הלך לגן עם אמא"
POINTED = "הַיֶּלֶד הָלַךְ לַגַּן עִם אִמָּא"
SOME = "הַיֶּלֶד הלך לגן עם אמא"  # three pointed letters, then none
OTHER_LETTERS = "הַיֶּלֶד הָלַךְ לַגַּן עִם אַבָּא"


class _Reader:
    """A pointed line reader: ``read_many`` (the probe) reads every crop as the next of ``texts``; ``frames_many`` gives,
    for every crop, the frames of a model that sees the next of ``seen`` (logical pointed text)."""

    def __init__(self, texts, seen=(), confidence=0.9, sha=LINE_READER.sha256):
        self.texts, self.seen, self.confidence, self.sha256, self.crops = list(texts), list(seen), confidence, sha, []
        self.alphabet = ALPHABET

    def read_many(self, crops, **options):
        self.crops.append([crop.size for crop in crops])
        out = [self.texts.pop(0) for _ in crops]
        return [text if isinstance(text, LineReading) else LineReading(text, confidence=self.confidence) for text in out]

    def frames_many(self, crops, **options):
        self.crops.append([crop.size for crop in crops])
        return [frames_of(model_view(self.seen.pop(0))) for _ in crops]


def nfd(texts):
    return [unicodedata.normalize("NFD", text) for text in texts]


def _doc(on=True, letters=None):
    return SimpleNamespace(options={"crnn": {"pointed_letters": letters}} if letters else {}, flags=[], _keep_points=False, components={}, _ocr_engines={}, _deadline=None, _pointed_pass=on,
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
    def _page(self, firsts, probe, seen=(), doc=None):
        doc = doc or _doc(letters="keep")  # the marks step alone; ArbitrateTest has the whole lines
        reader = _Reader(probe, seen)
        with patch.object(crnn, "_local_pointed_reader", lambda d: reader):
            texts, signal = crnn.pointed_page(doc, _crop, firsts)
        return doc, reader, texts, signal

    def test_no_marks_change_nothing_and_read_only_the_probe(self):
        firsts = [PLAIN] * 8
        doc, reader, texts, signal = self._page(firsts, [PLAIN] * 5)
        self.assertEqual((texts, signal, doc.flags), (firsts, None, []))
        self.assertEqual([len(sizes) for sizes in reader.crops], [5])

    def test_marks_go_onto_every_line(self):
        firsts = [PLAIN] * 6 + ["שלום"]
        doc, reader, texts, signal = self._page(firsts, [POINTED] * 5, [POINTED] * 6 + ["שָׁלוֹם"])
        self.assertEqual(nfd(texts), nfd([POINTED] * 6 + ["שָׁלוֹם"]))
        self.assertEqual([len(sizes) for sizes in reader.crops], [5, 7])  # the probe, then every line's frames
        self.assertEqual(doc.flags, ["pointed_lines_reread"])
        self.assertEqual((signal["lines"], signal["lines_constrained"], signal["lines_left"]), (7, 7, 0))
        self.assertEqual(signal["marks_added"], 6 * 14 + 3)
        self.assertGreater(signal["mean_align"], crnn.LINE_ALIGN_MIN)
        self.assertEqual(signal["probe_lines"], 5)

    def test_the_marks_step_never_changes_letters(self):
        firsts = [PLAIN] * 5 + [PLAIN, "סעיף 12, לחוק", "אבג"]
        seen = [POINTED] * 5 + [OTHER_LETTERS, "סָעִיף 13 לַחוֹק", "קַקַק"]
        _, _, texts, signal = self._page(firsts, [POINTED] * 5, seen)
        self.assertEqual([crnn._strip_marks(text) for text in texts], firsts)
        self.assertEqual(nfd(texts[5:7]), nfd(["הַיֶּלֶד הָלַךְ לַגַּן עִם אַמא", "סָעִיף 12, לַחוֹק"]))  # מ unseen: no marks
        self.assertEqual(texts[7], "אבג")  # the pointed model sees other letters: the line stays
        self.assertEqual((signal["lines_constrained"], signal["lines_left"]), (7, 1))

    def test_off_without_the_reader_option_or_default_mode(self):
        firsts = [PLAIN] * 5
        for doc, reader in ((_doc(), None), (_doc(on=False), _Reader([POINTED] * 5, [POINTED] * 5))):
            with self.subTest(on=doc._pointed_pass), patch.object(crnn, "_local_pointed_reader", lambda d: reader):
                self.assertEqual(crnn.pointed_page(doc, _crop, firsts), (firsts, None))
        doc = _doc()
        doc.options["crnn"] = {"pointed_lines": False}
        self.assertEqual(self._page(firsts, [POINTED] * 5, [POINTED] * 5, doc=doc)[2:], (firsts, None))


class KeptPointsTest(unittest.TestCase):
    def test_extra_points_must_belong_to_the_same_letters(self):
        self.assertTrue(crnn._adds_points("בָּרָא", "בָרא"))
        self.assertFalse(crnn._adds_points("בָּרא", "ברָא"))
        self.assertFalse(crnn._adds_points("בַָרא", "בָרא"))
        self.assertFalse(crnn._adds_points("בָרא ּשם", "בָרא שם"))
        self.assertFalse(crnn._adds_points("ָברא", "ברא"))
        self.assertFalse(crnn._adds_points("בָרא 4", "ברא 5"))

    def test_detached_hebrew_folios_survive_both_line_readers(self):
        from heocr.ocr.tesseract import OcrResult
        from heocr.pdf.reader import _ocr_blocks

        def row(top, right, left, gap):
            words = [OcrWord(right, [30 + gap, top, 50 + gap, top + 10], 80),
                     OcrWord(left, [10, top, 30, top + 10], 80)]
            return OcrLine(right + " " + left, [10, top, 50 + gap, top + 10], [80, 80], words=words)

        rows = [row(10, "שירים", "יב", 50), row(35, "שירים", "יב", 50), row(60, "יב", "שירים", 50)]
        reader = Mock(sha256="0" * 64, alphabet=tuple("אבגדהוזחטיךכלםמןנסעףפץצקרשת "))
        reader.read_many.return_value = [LineReading("שירים")] * len(rows)
        engine = SimpleNamespace(version="test", lang="heb", psm=3)
        page = Image.new("L", (120, 90), 255)
        for hidden in (False, True):
            doc = _doc()
            doc._ocr_settings, doc._photo, doc._crnn, doc._keep_points, doc.blocks = {}, False, reader, hidden, []
            _ocr_blocks(doc, 0, engine, OcrResult(rows), 1)
            crnn.read_page_lines(doc, doc.blocks, page, 1)
            block, = doc.blocks
            expected = ["שירים יב", "שירים", "יב שירים"] if hidden else ["שירים"] * 3
            self.assertEqual([line.text for line in block.lines], expected)
        with patch.object(crnn, "marks_onto", return_value=(["שִירים", "שִירים"], {})):
            crnn._mark_page_lines(doc, (None, [0, 2], None, None, None), [(block, line) for line in block.lines],
                                  page, [line.bbox for line in block.lines])
        self.assertEqual([line.text for line in block.lines], expected)
        doc.blocks = []
        title = row(60, "אב", "שירים", 50)
        title.bbox[2] = title.words[0].bbox[2] = 140
        _ocr_blocks(doc, 0, engine, OcrResult([row(10, "שירים", "יב", 3), title]), 1)
        self.assertFalse(any(line._scan_folio for line in doc.blocks[0].lines))

        doc.blocks = []
        _ocr_blocks(doc, 0, engine, OcrResult([row(10, "אב", ".", 50), row(60, ":", "גם", 50)]), 1)
        self.assertFalse(any(line._scan_folio for line in doc.blocks[0].lines))

    def test_sentence_stops_on_scans(self):
        self.assertTrue(crnn._lost_in_scan("די!", "די."))
        self.assertTrue(crnn._lost_in_scan("מדוע? עוד", "מדוע. עוד"))
        self.assertTrue(crnn._lost_in_scan("דַּי !", "די."))
        self.assertFalse(crnn._lost_in_scan('״משל״! סוף', '״משל״ סוף'))
        self.assertTrue(crnn._lost_in_scan('האם ראית "מגדל"?.', 'האם ראית "מגדל".'))
        self.assertTrue(crnn._lost_in_scan("לאן הלכ ילד?", "לאן הלכת ילד."))
        self.assertFalse(crnn._lost_in_scan("לפני שכ? הילדים באו", "לפני שכל הילדים באו"))  # the mark stood for a letter
        self.assertFalse(crnn._lost_in_scan("!) הערה", ") הערה"))
        self.assertFalse(crnn._lost_in_scan("!) די!", ") די!"))
        self.assertFalse(crnn._lost_in_scan("!", ""))
        self.assertFalse(crnn._lost_in_scan("ש?ום", "שלום"))

    def test_kept_lines_give_the_pointed_reader_the_page_readers_confidence(self):
        doc = _doc()
        doc._keep_points = True
        reader = SimpleNamespace(sha256=LINE_READER.sha256)
        lines = [Line(t, [0, 0, 20, 10], _words=((t, 54.0),)) for t in (SOME, PLAIN)]
        readings = [LineReading(PLAIN, confidence=0.99), LineReading(PLAIN, confidence=0.97)]
        with patch.object(crnn, "probe_page", return_value=(object(), {})) as probe:
            plan = crnn._pointed_plan(doc, reader, None, [], lines, readings)
        self.assertEqual(probe.call_args.args[2], [SOME, PLAIN])
        self.assertEqual(plan[3], [0.54, 0.97])

    def test_fallback_only_marks_bare_lines_on_a_scan_with_hidden_text(self):
        doc = _doc()
        reader = SimpleNamespace(sha256=LINE_READER.sha256)
        lines = [Line(text, [0, 0, 20, 10]) for text in (SOME, PLAIN)]
        readings = [LineReading(SOME), LineReading(SOME)]
        with patch.object(crnn, "probe_page", return_value=None), patch.object(crnn, "_local_pointed_reader", return_value=reader):
            self.assertEqual(crnn._pointed_plan(doc, reader, None, [], lines, readings)[1], [0, 1])
            doc._keep_points = True
            self.assertEqual(crnn._pointed_plan(doc, reader, None, [], lines, readings)[1], [1])
            self.assertIsNone(crnn._pointed_plan(doc, reader, None, [], lines[:1], readings[:1]))

    def test_a_pause_stays_a_pause(self):
        for first, second, lost in (("אמר…", "אמר.", True), ("אמר . . .", "אמר", True), ("אמר ....", "אמר.", True), ("אמר...", "אמר…", False),
                                    ("אמר ..", "אמר.", False), ("פרק א . . . . . . . . 7", "פרק א 7", False)):
            with self.subTest(first=first):
                self.assertEqual(crnn._lost_in_scan(first, second), lost)
        for first, second, kept in (("שָם…", "שָׁם.", "שָׁם…"), ('שָם..."', 'שָׁם."', 'שָׁם..."'), ("שָם . . .", "שָׁם", "שָׁם . . ."),
                                    ("שָם… אַךְ", "שָׁם. אַךְ", "שָׁם… אַךְ"),
                                    ("זָח… לכד", "זֶה. לָמַד", "זֶה. לָמַד"), ("שָם.", "שָׁם,", "שָׁם,")):
            with self.subTest(first=first):
                self.assertEqual(crnn._keep_pauses(first, second), kept)

    def test_pointed_reader_can_correct_a_line_but_not_drop_its_pause_or_swap_figures(self):
        doc = _doc()
        doc._keep_points = True
        texts = ["שָם…", "שָם 34 56"]
        lines = [Line(t, [0, 0, 20, 10]) for t in texts]
        block = Block("text", "\n".join(texts), page=0, lines=lines, source="ocr")
        with patch.object(crnn, "marks_onto", return_value=(["שָם.", "שָם 56 34"], {})):
            crnn._mark_page_lines(doc, (None, [0, 1], None, None, None), [(block, line) for line in lines],
                                  _crop(0), [(0, 0, 20, 10)] * 2)
        self.assertEqual(block.text, "שָם…\nשָם 34 56")

    def test_extra_points_do_not_undo_a_correction_to_a_word(self):
        doc = _doc()
        doc._keep_points = True
        line = Line("כָּתַב:", [0, 0, 20, 10])
        block = Block("text", line.text, page=0, lines=[line], source="ocr")
        with patch.object(crnn, "marks_onto", return_value=(["כָתבו"], {})):
            crnn._mark_page_lines(doc, (None, [0], None, None, None), [(block, line)], _crop(0), [(0, 0, 20, 10)])
        self.assertEqual(block.text, "כָתבו")

    def test_a_scan_with_hidden_text_keeps_extra_points_on_the_same_text(self):
        texts = ["זוֹ אבן", "זוֹ אבן", PLAIN, "סֵפֶר פתוח"]
        read = ["זו אבן", "זוֹ אֶבֶן", POINTED, "ספר פָתוח"]
        for keep, first in ((True, texts[0]), (False, read[0])):
            lines = [Line(text, [10, 20 * i, 90, 20 * i + 12]) for i, text in enumerate(texts)]
            block = Block("text", "\n".join(texts), page=0, bbox=[10, 0, 90, 80], lines=lines, source="ocr")
            doc = _doc()
            doc._keep_points = keep
            with self.subTest(keep=keep), patch.object(crnn, "marks_onto", return_value=(list(read), {})):
                crnn._mark_page_lines(doc, (None, list(range(len(lines))), None, None, None), [(block, line) for line in lines],
                                      Image.new("L", (100, 80), 255), [(0, 0, 10, 10)] * len(lines))
                self.assertEqual([line.text for line in lines], [first, *read[1:]])
                self.assertEqual(block.text, "\n".join([first, *read[1:]]))


class ArbitrateTest(unittest.TestCase):
    """The default, "arbitrate": the pointed reader's own line replaces the marked first reading only where (a) it
    is surer by the margin, (b) sure in itself and (c) its Hebrew letters are as many, give or take one."""

    def _line(self, first_sure, second, second_sure, mode="arbitrate", env=None):
        doc = _doc()
        if mode:
            doc.options["crnn"] = {"pointed_letters": mode}
        firsts = [PLAIN] * 6
        reader = _Reader([POINTED] * 5 + [LineReading(POINTED, confidence=0.5)] * 5 + [LineReading(second, confidence=second_sure)],
                         [POINTED] * 6)
        with patch.object(crnn, "_local_pointed_reader", lambda d: reader), patch.dict(os.environ, env or {}):
            texts, signal = crnn.pointed_page(doc, _crop, firsts, [0.5] * 5 + [first_sure])
        return texts[5], signal

    def test_all_three_take_the_pointed_reading(self):
        text, signal = self._line(0.80, OTHER_LETTERS, 0.95)
        self.assertEqual(text, OTHER_LETTERS)
        self.assertEqual(signal["lines_arbitrated"], 1)
        self.assertEqual(nfd([self._line(0.80, OTHER_LETTERS, 0.95, mode=None, env={"HEOCR_POINTED_LETTERS": "keep"})[0]]),
                         nfd([POINTED]))

    def test_with_a_roomier_cut_the_letters_come_from_the_first_cut_and_the_marks_from_the_roomier_one(self):
        doc, firsts, roomy = _doc(), [PLAIN] * 6, lambda _: Image.new("L", (40, 15), 255)
        other = "".join(c for c in OTHER_LETTERS if not unicodedata.category(c).startswith("M"))
        for name, seen, last in (("its letters fit", OTHER_LETTERS, OTHER_LETTERS), ("they do not", "א", other)):
            reader = _Reader([POINTED] * 5 + [LineReading(POINTED, confidence=0.5)] * 5 + [LineReading(other, confidence=0.95)],
                             [POINTED] * 5 + [seen])
            with self.subTest(name), patch.object(crnn, "_local_pointed_reader", lambda d: reader):
                texts, signal = crnn.pointed_page(doc, _crop, firsts, [0.8] * 6, roomy)
                self.assertEqual(nfd(texts), nfd([POINTED] * 5 + [last]))
                self.assertEqual(signal["lines_arbitrated"], 1)
                self.assertEqual([{size[1] for size in crops} for crops in reader.crops], [{12}, {12}, {15}])  # probe, letters, marks

    def test_a_letter_the_roomier_cut_writes_no_mark_on_keeps_its_own(self):
        self.assertEqual(crnn._with_unwritten("גשׁה וּב־", "גְשָׁה וּבַ־"), "גְשׁה וּבַ־")
        self.assertEqual(crnn._with_unwritten("אָב", "אַבג"), "אָב")  # other letters: left alone

    def test_each_condition_blocks(self):
        longer = OTHER_LETTERS + " שלו"
        for name, first_sure, second, second_sure in (("a: not surer by the margin", 0.92, OTHER_LETTERS, 0.95),
                                                      ("a: no first confidence", None, OTHER_LETTERS, 0.95),
                                                      ("b: not sure in itself", 0.50, OTHER_LETTERS, 0.85),
                                                      ("c: three letters more", 0.50, longer, 0.99)):
            with self.subTest(name):
                text, signal = self._line(first_sure, second, second_sure)
                self.assertEqual(nfd([text]), nfd([POINTED]))  # the constrained line, letters as first read
                self.assertEqual(signal["lines_arbitrated"], 0)
        self.assertEqual(self._line(0.5, PLAIN[:-1] + "ה", 0.99)[0], PLAIN[:-1] + "ה")  # one letter other: (c) holds

    def test_arbitrate_is_the_default(self):
        for mode in (None, "anything"):
            with self.subTest(mode=mode):
                text, signal = self._line(0.80, OTHER_LETTERS, 0.95, mode=mode, env={"HEOCR_POINTED_LETTERS": ""})
                self.assertEqual(text, OTHER_LETTERS)
                self.assertEqual(signal["lines_arbitrated"], 1)

    def test_keep_never_takes_a_whole_line(self):
        text, signal = self._line(0.80, OTHER_LETTERS, 0.95, mode="keep")
        self.assertEqual(nfd([text]), nfd([POINTED]))
        self.assertNotIn("lines_arbitrated", signal)


class UnionTest(unittest.TestCase):
    """The experimental "union" arm: arm C plus the modern line reader's own dagesh where both readings have the letter."""

    def test_dagesh_only_on_agreeing_letters(self):
        # The modern reader reads "בּית" for the first "בית ספר": its dagesh goes onto the bet.
        self.assertEqual(crnn.union_dagesh("בית ספר", "בּית"), ("בּית ספר", 1))
        text, added = crnn.union_dagesh("בַית", "כּית")  # a kaf where the first reading has bet: no letter match there
        self.assertEqual((text, added), ("בַית", 0))
        self.assertEqual(crnn.union_dagesh("שָׁבת", "שבּת"), ("שָׁבּת", 1))  # the same letters, its dagesh on the bet
        self.assertEqual(nfd([crnn.union_dagesh("בַית", "בַּית")[0]]), nfd(["בַּית"]))  # in canonical order

    def test_never_on_het_ayin_rafe_or_a_letter_with_dagesh(self):
        self.assertEqual(crnn.union_dagesh("חעב", "חּעּב"), ("חעב", 0))
        self.assertEqual(crnn.union_dagesh("ב\u05bfת", "בּת"), ("ב\u05bfת", 0))
        self.assertEqual(crnn.union_dagesh("בּת", "בּת"), ("בּת", 0))
        self.assertEqual(crnn.union_dagesh("בת", None), ("בת", 0))

    def test_letters_never_change(self):
        for text, modern in (("סעיף 12, (בית) AB", "סעיּף 13 בּית"), ("é בית", "בּית"), ("", "בּ")):
            self.assertEqual(crnn._strip_marks(crnn.union_dagesh(text, modern)[0]), crnn._strip_marks(text))

    def _page(self, probe, mode="union"):
        doc = _doc()
        doc.options["crnn"] = {"pointed_letters": mode}
        reader = _Reader(probe, [POINTED.replace("\u05bc", "")] * 6)  # the pointed model sees no dagesh
        modern = _Reader([PLAIN.replace("גן", "גּן")] * 6)
        with (patch.object(crnn, "_local_pointed_reader", lambda d: reader),
              patch.object(crnn, "line_reader_for", lambda d, model: modern)):
            texts, signal = crnn.pointed_page(doc, _crop, [PLAIN] * 6)
        return texts, signal

    def test_a_photo_page_reads_the_modern_reader_where_the_probe_fired(self):
        texts, signal = self._page([POINTED] * 5)
        self.assertEqual(nfd(texts), nfd([POINTED.replace("\u05bc", "").replace("גַ", "גַּ")] * 6))
        self.assertEqual(signal["dagesh_added"], 6)
        self.assertEqual(self._page([PLAIN] * 5), ([PLAIN] * 6, None))  # no probe, no dagesh
        self.assertNotIn("dagesh_added", self._page([POINTED] * 5, mode="keep")[1])


class ScanPageTest(unittest.TestCase):
    """Through ``read_page_lines``: the marks go onto the lines as the page settled them, last."""

    def _read(self, modern, probe, seen, tesseract=None, mode=None):
        from heocr.contract import Block, Line

        tesseract = tesseract or modern
        lines = [Line(text, [10, 20 * i, 90, 20 * i + 12], _words=tuple((word, 80.0) for word in text.split()))
                 for i, text in enumerate(tesseract)]
        block = Block("text", "\n".join(tesseract), page=0, bbox=[10, 0, 90, 200], lines=lines, source="ocr",
                      ocr={"engine": "tesseract", "words": 7, "mean_confidence": 91.0})
        reader = Mock(sha256=LINE_READER.sha256, version="test", alphabet=ALPHABET, convention_aware=False)
        reader.read_many.return_value = [LineReading(text, confidence=0.9) for text in modern]
        doc = _doc()
        if mode:
            doc.options["crnn"] = {"pointed_letters": mode}
        doc._crnn, doc.unread = reader, []
        pointed = _Reader(probe, seen)
        with patch.object(crnn, "_local_pointed_reader", lambda d: pointed):
            crnn.read_page_lines(doc, [block], Image.new("L", (100, 220), 255), 1.0)
        return doc, block, pointed

    def test_a_pointed_page_gets_marks_and_keeps_its_letters(self):
        doc, block, pointed = self._read([PLAIN] * 4 + ["סעיף 12 לחוק"], [POINTED] * 5, [POINTED] * 4 + ["סָעִיף 12 לַחוֹק"],
                                         mode="keep")
        self.assertEqual(nfd(line.text for line in block.lines), nfd([POINTED] * 4 + ["סָעִיף 12 לַחוֹק"]))
        self.assertEqual(block.text, "\n".join(line.text for line in block.lines))
        self.assertEqual(doc._pointed_probe["lines_constrained"], 5)
        self.assertIn("pointed_lines_reread", doc.flags)

    def test_union_takes_the_modern_readings_dagesh_on_scan_pages(self):
        modern = [PLAIN.replace("גן", "גּן")] * 5
        doc, block, _ = self._read(modern, [POINTED] * 5, [POINTED.replace("\u05bc", "")] * 5, tesseract=[PLAIN] * 5, mode="union")
        self.assertEqual(nfd(line.text for line in block.lines), nfd([POINTED.replace("\u05bc", "").replace("גַ", "גַּ")] * 5))
        self.assertEqual(doc._pointed_probe["dagesh_added"], 5)
        # No probe: the older rule for lines the modern reader marked, always arm C; the pointed model sees no marks there.
        doc, block, _ = self._read(modern, [PLAIN] * 5, [PLAIN] * 5, tesseract=[PLAIN] * 5, mode="union")
        self.assertEqual([line.text for line in block.lines], [PLAIN] * 5)
        self.assertIsNone(doc._pointed_probe)

    def test_a_page_without_marks_reads_as_before(self):
        doc, block, pointed = self._read([PLAIN] * 5, [PLAIN] * 5, [])
        self.assertEqual([line.text for line in block.lines], [PLAIN] * 5)
        self.assertIsNone(doc._pointed_probe)
        self.assertEqual([len(sizes) for sizes in pointed.crops], [5])  # the probe alone

    def test_the_older_rule_adds_marks_to_lines_the_modern_reader_saw_marks_in(self):
        doc = _doc(on=False)
        modern = ["בַית ספר", "שלום לכם"]
        from heocr.contract import Block, Line

        lines = [Line(text, [10, 20 * i, 90, 20 * i + 12], _words=()) for i, text in enumerate(modern)]
        block = Block("text", "\n".join(modern), page=0, bbox=[10, 0, 90, 200], lines=lines, source="ocr", ocr={})
        reader = Mock(sha256=LINE_READER.sha256, version="test", alphabet=ALPHABET, convention_aware=False)
        reader.read_many.return_value = [LineReading(text, confidence=0.9) for text in modern]
        doc._crnn, doc.unread = reader, []
        pointed = _Reader([], ["בַּיִת סֵפֶר"])
        with patch.object(crnn, "_local_pointed_reader", lambda d: pointed):
            crnn.read_page_lines(doc, [block], Image.new("L", (100, 220), 255), 1.0)
        self.assertEqual(nfd(line.text for line in block.lines), nfd(["בַּיִת סֵפֶר", "שלום לכם"]))  # only the marked line
        self.assertEqual(doc.flags, ["pointed_lines_reread"])
        self.assertIsNone(doc._pointed_probe)


class PhotoTest(unittest.TestCase):
    def test_pieces_are_read_from_the_cuts_the_line_model_sees(self):
        image = Image.new("RGB", (400, 300), "white")
        tilted = [found.Piece((200.0, 40.0 + 40 * i), 300.0, 20.0, 0.08) for i in range(6)]
        read = [(OcrLine(PLAIN, piece.bbox(), [70.0] * 5, (str(i), "0"),
                         [OcrWord(word, [10 * k, 0, 10 * k + 9, 9], 70.0) for k, word in enumerate(PLAIN.split())]), i)
                for i, piece in enumerate(tilted)]
        gray = image.convert("L")
        expected = [found.cut(gray, piece, found._near(tilted, i), 255)[0].size for i, piece in enumerate(tilted)]
        reader = _Reader([POINTED] * 5, [POINTED] * 6)
        doc = _doc(letters="keep")
        with patch.object(crnn, "_local_pointed_reader", lambda d: reader):
            out, signal = crnn.pointed_pieces(doc, image, tilted, read)
        self.assertEqual(reader.crops[1], expected)  # the straightened piece, not a crop of its box
        self.assertNotEqual(expected[0], tuple(int(v) for v in (tilted[0].bbox()[2] - tilted[0].bbox()[0],
                                                                tilted[0].bbox()[3] - tilted[0].bbox()[1])))
        self.assertEqual(nfd(line.text for line, _ in out), nfd([POINTED] * 6))
        self.assertEqual([i for _, i in out], list(range(6)))
        line = out[0][0]
        self.assertEqual(nfd(w.text for w in line.words), nfd(POINTED.split()))
        self.assertEqual([w.bbox for w in line.words], [w.bbox for w in read[0][0].words])  # each word keeps its box
        self.assertEqual(line.confidences, [70.0] * 5)
        self.assertEqual(signal["lines_constrained"], 6)

    def test_the_marks_get_room_below_only_when_asked(self):
        pieces = [found.Piece((200.0, 40.0 + 40 * i), 300.0, 20.0, 0.0) for i in range(6)]
        read = [(OcrLine(PLAIN, piece.bbox(), [70.0] * 5, (str(i), "0"), []), i) for i, piece in enumerate(pieces)]
        tight = 20 + 2 * round(20 * found.MARGIN_SIDES)
        for option, env, room in ((None, "", 0), (None, "1", 1), (True, "", 1), (False, "1", 0), (None, "0", 0), (False, "cut", 0), ("all", "", 0)):
            doc = _doc()
            if option is not None:
                doc.options["crnn"] = {"pointed_room": option}
            reader = _Reader([POINTED] * 11, [POINTED] * 6)
            below = []
            real = found.cut
            with (self.subTest(option=option, env=env), patch.dict(os.environ, {"HEOCR_POINTED_ROOM": env}),
                  patch.object(crnn, "_local_pointed_reader", lambda d: reader),
                  patch.object(found, "cut", lambda *a: below.append(a[4] if len(a) > 4 else 0.0) or real(*a))):
                self.assertEqual(crnn.pointed_room(doc), bool(room))
                crnn.pointed_pieces(doc, Image.new("L", (400, 300), 255), pieces, read)
                self.assertEqual(sorted(set(below)), [0.0, found.POINTED_BELOW][: 1 + room])  # by default no other cut is made
                heights = [{size[1] for size in crops} for crops in reader.crops]
                self.assertEqual(heights, [{tight}, {tight}, {tight + room * round(20 * found.POINTED_BELOW)}])

    def test_only_a_line_cut_through_gets_room_below(self):
        pieces = [found.Piece((200.0, 40.0 + 40 * i), 300.0, 20.0, 0.0) for i in range(6)]
        read = [(OcrLine(PLAIN, piece.bbox(), [70.0] * 5, (str(i), "0"), []), i) for i, piece in enumerate(pieces)]
        image = Image.new("L", (400, 300), 255)
        image.paste(0, (100, 112, 104, 136))  # a mark of the third line goes on past the lower edge of its cut
        tight = 20 + 2 * round(20 * found.MARGIN_SIDES)
        for option, env in (("cut", ""), (None, "cut"), ("cut", "1")):
            doc, reader = _doc(), _Reader([POINTED] * 11, [POINTED] * 6)
            if option is not None:
                doc.options["crnn"] = {"pointed_room": option}
            with (self.subTest(option=option, env=env), patch.dict(os.environ, {"HEOCR_POINTED_ROOM": env}),
                  patch.object(crnn, "_local_pointed_reader", lambda d: reader)):
                self.assertEqual(crnn.pointed_room(doc), "cut")
                crnn.pointed_pieces(doc, image, pieces, read)
                self.assertEqual([size[1] - tight for size in reader.crops[-1]], [0, 0, round(20 * found.POINTED_BELOW), 0, 0, 0])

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

    def test_sustained_marks_switch_the_document_with_the_reader_here_too(self):
        from heocr.ocr import pointed_hint

        with (patch("heocr.ocr.routes.pointed_line_reader_here", return_value=True),
              patch("heocr.ocr._released_model_missing", return_value=False),
              patch.object(pointed_hint, "sample", return_value=(9, 9))):
            doc = self._extract()
        self.assertEqual(doc._ocr_settings["model"], "heocr_pointed")  # letters too, as in 0.4.22
        self.assertEqual(doc._pointed_evidence, {"sampled_pages": [0], "marked_lines": 9, "checked_lines": 9})
        self.assertFalse(doc._pointed_pass)  # no page is probed as well

    def test_a_document_not_switched_is_probed_page_by_page(self):
        from heocr.ocr import pointed_hint

        for name, seen, missing in (("too few marked lines", (9, 2), False), ("no pointed model", (9, 9), True)):
            with (self.subTest(name), patch("heocr.ocr.routes.pointed_line_reader_here", return_value=True),
                  patch("heocr.ocr._released_model_missing", return_value=missing),
                  patch.object(pointed_hint, "sample", return_value=seen)):
                doc = self._extract()
                self.assertTrue(doc._pointed_pass)
                self.assertEqual(doc._ocr_settings["model"], "heocr_modern_measured")
                self.assertIsNone(doc._pointed_evidence)
                self.assertNotIn("suggestion", doc.options["ocr"].get("model_route", {}))

    def test_without_the_reader_the_pass_is_off_and_the_hint_runs(self):
        from heocr.ocr import pointed_hint

        with (patch("heocr.ocr.routes.pointed_line_reader_here", return_value=False),
              patch("heocr.models.older_pointed_reader_here", return_value=False),
              patch.object(pointed_hint, "sample", return_value=(0, 0)) as sample):
            doc = self._extract()
        sample.assert_called()
        self.assertFalse(doc._pointed_pass)


if __name__ == "__main__":
    unittest.main()
