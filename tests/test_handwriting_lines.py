"""Handwritten one-line images at default settings (0.4.8.4), on invented input and a stand-in reader."""
from io import BytesIO
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from heocr import extract
from heocr.cli import _parser as build_parser
from heocr.contract import Block, Document, Line, Page, Unread
from heocr.ocr import handwriting_lines


class StandIn:
    def __init__(self, text, confidence=0.9):
        self.text, self.confidence, self.calls = text, confidence, 0

    def read(self, image):
        self.calls += 1
        return self.text, self.confidence


SECOND_READING = handwriting_lines._second_reading


def second_agrees(test):
    """v1.2, the second opinion, reads each line as the stand-in reader does: tests that are not about it see no change."""
    def agree(doc, image):
        reader = handwriting_lines._reader(doc)
        return (reader.text, reader.confidence) if isinstance(reader, StandIn) else reader.read(image)  # a stand-in counts its own reads only
    second = patch.object(handwriting_lines, "_second_reading", side_effect=agree)
    second.start()
    test.addCleanup(second.stop)


def document(settings=True):
    doc = Document(sha256="0" * 64, size=1, format="png", format_evidence="test")
    doc._ocr_settings = {"model": "heocr_modern_measured"}
    doc._handwriting_lines = settings
    doc.options["ocr"] = {}
    return doc


def printed(doc, text, *, line_crop, score=None):
    page = Page(0, 300.0, 40.0, "scan", "ocr", {"ocr_line_crop": True} if line_crop else {}, {"status": "ocr"}, [])
    doc.pages.append(page)
    if text:
        doc.blocks.append(Block(kind="text", source="ocr", tool="tesseract", page=0, text=text, lines=[Line(text, [0, 0, 300, 40])]))
    else:
        doc.unread.append(Unread(scope="page", reason="ocr_found_no_text", page=0, detail="invented"))
        page.flags.append("ocr_found_no_text")
    if score is not None:
        doc.options["ocr"]["model_route"] = {"domain": "modern-documents", "scores": {"modern-documents": score}}
    return page


def line(width=600, height=60):
    return Image.new("L", (width, height), 250)


def two_lines():
    image = Image.new("L", (600, 120), 235)
    for top in (20, 70):
        image.paste(30, (40, top, 560, top + 25))
    return image


class LineBandsTest(TestCase):
    def test_bands_top_down_one_per_line(self):
        from heocr.ocr.line_crop import line_bands

        bands = line_bands(two_lines())
        self.assertEqual(len(bands), 2)
        self.assertLess(bands[0][1], bands[1][1])
        self.assertTrue(bands[0][0] <= 20 and bands[0][1] >= 45 and bands[1][0] <= 70 and bands[1][1] >= 95)
        one = line()
        one.paste(0, (40, 20, 560, 40))
        self.assertEqual(len(line_bands(one)), 1)
        self.assertEqual(line_bands(line()), [])


class LineReading:
    def __init__(self, text, confidence):
        self.text, self.confidence = text, confidence


class ReconsiderTest(TestCase):
    def setUp(self):  # these pictures are blank stand-ins for a line: test_writing_ink.py tests what an image can hold
        guard = patch.object(handwriting_lines.writing_ink, "judge", return_value=handwriting_lines.writing_ink.YES)
        guard.start()
        self.addCleanup(guard.stop)
        second_agrees(self)

    def run_with(self, doc, reader, image=None, print_line=None):
        printed_line = (print_line, "onnxruntime stand-in") if print_line else None
        with patch.object(handwriting_lines, "_reader", return_value=reader), \
                patch.object(handwriting_lines, "_print_line", return_value=printed_line) as consulted:
            handwriting_lines.reconsider(doc, 0, image or line(), 1.0, 0, 0, 0)
        return consulted

    def test_a_line_the_reader_before_would_have_left_on_print_is_marked(self):
        # v1.7 is surer than v1.2 on print too: when v1.2 would not have taken the line, the new reading is kept and marked
        for second, marks in ((("", 0.3), ["handwriting_line_unsure"]), (("שלום", 0.3), []), (None, ["handwriting_line_unsure"])):
            with self.subTest(second=second), patch.object(handwriting_lines, "_second_reading", return_value=second) as asked:
                doc = document()
                page = printed(doc, "", line_crop=False)
                self.run_with(doc, StandIn("שלום רב לכם", 0.95))
                self.assertEqual([block.text for block in doc.blocks], ["שלום רב לכם"])
                self.assertEqual([entry.reason for entry in doc.unread], marks)
                self.assertEqual(page.signals["handwriting_lines"]["second_opinion"], None if second is None else 0.3)
                self.assertEqual(asked.call_count, 1)

    def test_a_line_kept_on_print_asks_no_second_opinion(self):
        with patch.object(handwriting_lines, "_second_reading") as asked:
            doc = document()
            printed(doc, "", line_crop=False)
            self.run_with(doc, StandIn("שלום רב לכם", 0.6), print_line=LineReading("ספר טוב מאוד לכם", 0.95))
        self.assertEqual(doc.blocks[0].text, "ספר טוב מאוד לכם")
        asked.assert_not_called()

    def test_without_the_reader_before_every_line_taken_is_marked(self):
        from heocr.models import ModelError
        doc = document()
        with patch("heocr.ocr.crnn._specialist_path", side_effect=ModelError("not downloaded")):
            self.assertIsNone(SECOND_READING(doc, line()))
            self.assertIsNone(SECOND_READING(doc, line()))  # tried once a document
        self.assertEqual(doc.flags.count("handwriting_check_unavailable"), 1)

    def test_a_band_the_reader_before_reads_less_surely_than_print_is_marked(self):
        for second, marks in ((("כתב יד", 0.4), ["handwriting_line_unsure"]), (("כתב יד", 0.8), [])):
            with self.subTest(second=second), patch.object(handwriting_lines, "_second_reading", return_value=second):
                doc = document()
                printed(doc, "", line_crop=False)
                bands = iter([LineReading("שורה ראשונה כאן", 0.9), LineReading("שורה שנייה כאן", 0.5)])
                with patch.object(handwriting_lines, "_reader", return_value=StandIn("כתב יד", 0.8)), \
                        patch.object(handwriting_lines, "_print_line", side_effect=lambda doc, image: (next(bands), "onnxruntime stand-in")):
                    handwriting_lines.reconsider(doc, 0, two_lines(), 1.0, 0, 0, 0)
                self.assertEqual([block.text for block in doc.blocks], ["שורה ראשונה כאן", "כתב יד"])
                self.assertEqual([entry.reason for entry in doc.unread], marks)

    def test_the_nc_reader_has_no_second_opinion(self):
        with patch.object(handwriting_lines, "_second_reading") as asked:
            doc = document()
            doc._handwriting_nc = True
            printed(doc, "", line_crop=False)
            self.run_with(doc, StandIn("שלום רב לכם", 0.95))
        self.assertEqual([block.text for block in doc.blocks], ["שלום רב לכם"])
        self.assertEqual(doc.unread, [])
        asked.assert_not_called()

    def test_a_surer_print_line_reading_wins_over_the_handwriting_reading(self):
        # 0.4.9: a printed line the page reader could not read (e.g. pointed print) goes to the print line reader
        doc = document()
        page = printed(doc, "", line_crop=False)
        self.run_with(doc, StandIn("שלום רב לכם", 0.6), print_line=LineReading("ספר טוב מאוד לכם", 0.95))
        self.assertEqual([block.text for block in doc.blocks], ["ספר טוב מאוד לכם"])
        self.assertEqual(doc.blocks[0].tool, "onnxruntime stand-in")
        self.assertIn("print_line_reader", doc.blocks[0].flags)
        self.assertIn("print_line_reader", page.flags)
        self.assertNotIn("handwriting_reader", page.flags)
        self.assertEqual(doc.unread, [])
        self.assertTrue(page.signals["print_line"]["chosen"])
        self.assertFalse(page.signals["handwriting_lines"]["chosen"])

    def test_a_less_sure_print_line_reading_keeps_the_handwriting_reading(self):
        doc = document()
        page = printed(doc, "", line_crop=False)
        self.run_with(doc, StandIn("שלום רב לכם", 0.9), print_line=LineReading("ספר טוב מאוד לכם", 0.5))
        self.assertEqual(doc.blocks[0].tool, handwriting_lines.TOOL)
        self.assertFalse(page.signals["print_line"]["chosen"])
        self.assertTrue(page.signals["handwriting_lines"]["chosen"])

    def test_a_print_line_reading_that_is_not_richer_leaves_the_page_reading(self):
        doc = document()
        printed(doc, "ספר טוב מאוד היום", line_crop=True, score=0.2)
        consulted = self.run_with(doc, StandIn("שלום", 0.9), print_line=LineReading("ספר טוב מאוד לכם", 0.99))
        self.assertEqual(consulted.call_count, 1)
        self.assertEqual(doc.blocks[0].text, "ספר טוב מאוד היום")
        self.assertFalse(doc.pages[0].signals["print_line"]["chosen"])
        self.assertFalse(doc.pages[0].signals["handwriting_lines"]["chosen"])

    def test_empty_line_image_takes_the_handwriting_reading(self):
        doc = document()
        page = printed(doc, "", line_crop=False)
        self.run_with(doc, StandIn("שלום רב לכם"))
        self.assertEqual([block.text for block in doc.blocks], ["שלום רב לכם"])
        self.assertEqual(doc.blocks[0].tool, handwriting_lines.TOOL)
        self.assertIn("handwriting_reader", doc.blocks[0].flags)
        self.assertEqual(doc.unread, [])
        self.assertNotIn("ocr_found_no_text", page.flags)
        self.assertEqual(page.signals["handwriting_lines"]["reason"], "line_image_no_text")
        self.assertTrue(page.signals["handwriting_lines"]["chosen"])

    def test_empty_tall_image_is_not_read_as_a_line(self):
        doc = document()
        printed(doc, "", line_crop=False)
        reader = StandIn("שלום רב")
        self.run_with(doc, reader, line(200, 400))
        self.assertEqual(reader.calls, 0)
        self.assertEqual(doc.unread[0].reason, "ocr_found_no_text")

    def test_well_read_print_line_is_kept_when_the_print_line_reader_is_surer(self):
        doc = document()
        printed(doc, "ספר טוב מאוד", line_crop=True, score=0.6)
        self.run_with(doc, StandIn("שלום רב לכם היום", 0.9), print_line=LineReading("ספר טוב מאוד", 0.97))
        self.assertEqual(doc.blocks[0].text, "ספר טוב מאוד")
        self.assertEqual(doc.pages[0].signals["handwriting_lines"]["reason"], "line_crop")
        self.assertFalse(doc.pages[0].signals["print_line"]["chosen"])          # a line read well is not read again by it

    def test_without_a_print_line_reading_a_richer_or_sure_handwriting_reading_wins(self):
        for written, confidence, chosen in (("שלום רב לכם", 0.6, True), ("שלום", 0.9, True), ("שלום", 0.8, True)):  # no print line reading: a weak print reading gives way
            with self.subTest(written=written, confidence=confidence):
                doc = document()
                printed(doc, "ספר טוב", line_crop=True, score=0.4)                  # a weak line-crop reading
                self.run_with(doc, StandIn(written, confidence))
                self.assertEqual(doc.blocks[0].text, written if chosen else "ספר טוב")
                self.assertEqual(doc.pages[0].signals["handwriting_lines"]["chosen"], chosen)

    def test_a_scored_non_weak_crop_requires_sure_handwriting(self):
        threshold = handwriting_lines.SCORED_CROP_HANDWRITING_SURE
        for score, confidence, chosen in (
            (None, 0.99, False),
            (handwriting_lines.WEAK_SCORE, threshold - 0.001, False),
            (handwriting_lines.WEAK_SCORE, threshold, True),
            (0.6, threshold + 0.001, True),
            (handwriting_lines.PRINT_SURE, 0.99, False),
        ):
            with self.subTest(score=score, confidence=confidence):
                doc = document()
                page = printed(doc, "ספר טוב", line_crop=True, score=score)
                written = "שלום רב לכם היום"
                self.run_with(doc, StandIn(written, confidence))
                self.assertEqual(doc.blocks[0].text, written if chosen else "ספר טוב")
                self.assertEqual(page.signals["handwriting_lines"]["chosen"], chosen)

    def test_lines_the_paper_hid_from_the_page_reader_are_read_band_by_band(self):
        doc = document()
        page = printed(doc, "", line_crop=False)
        bands = iter([LineReading("שורה ראשונה כאן", 0.9), LineReading("שורה שנייה כאן", 0.5)])
        reader = StandIn("כתב יד", 0.7)
        with patch.object(handwriting_lines, "_reader", return_value=reader), \
                patch.object(handwriting_lines, "_print_line", side_effect=lambda doc, image: (next(bands), "onnxruntime stand-in")):
            handwriting_lines.reconsider(doc, 0, two_lines(), 1.0, 0, 0, 0)
        self.assertEqual([block.text for block in doc.blocks], ["שורה ראשונה כאן", "כתב יד"])  # top down; the surer reader per band
        self.assertEqual([block.tool for block in doc.blocks], ["onnxruntime stand-in", handwriting_lines.TOOL])
        self.assertLess(doc.blocks[0].bbox[3], doc.blocks[1].bbox[1] + 1)
        self.assertEqual(reader.calls, 2)                                    # each band, never the whole image as one line
        self.assertEqual([entry.reason for entry in doc.unread], ["handwriting_line_unsure"])  # the reader was not sure
        self.assertEqual(doc.unread[0].bbox, doc.blocks[1].bbox)
        self.assertNotIn("ocr_found_no_text", page.flags)
        self.assertIn("ocr_line_bands", page.flags)
        self.assertEqual(page.signals["handwriting_lines"]["bands"], 2)

    def test_a_band_neither_reader_reads_is_reported_unread(self):
        doc = document()
        page = printed(doc, "", line_crop=False)
        bands = iter([(LineReading("שורה ראשונה כאן", 0.9), "onnxruntime stand-in"), None])
        reader = StandIn("", 0.0)  # the handwriting reader reads nothing in either band
        with patch.object(handwriting_lines, "_reader", return_value=reader), \
                patch.object(handwriting_lines, "_print_line", side_effect=lambda doc, image: next(bands)):
            handwriting_lines.reconsider(doc, 0, two_lines(), 1.0, 0, 0, 0)
        self.assertEqual([block.text for block in doc.blocks], ["שורה ראשונה כאן"])
        self.assertEqual([(entry.scope, entry.reason, entry.page) for entry in doc.unread], [("line", "ocr_found_no_text", 0)])
        self.assertGreaterEqual(doc.unread[0].bbox[1], doc.blocks[0].bbox[3] - 1)  # the lower band, below the one read
        self.assertEqual(page.signals["handwriting_lines"]["read"], 1)

    def test_one_band_is_read_as_one_line_as_before(self):
        doc = document()
        printed(doc, "", line_crop=False)
        image = line()
        image.paste(0, (40, 20, 560, 40))
        self.run_with(doc, StandIn("שלום רב לכם"), image)
        self.assertEqual([block.text for block in doc.blocks], ["שלום רב לכם"])
        self.assertNotIn("bands", doc.pages[0].signals["handwriting_lines"])

    def test_a_pointed_print_reading_is_never_replaced(self):
        doc = document()
        printed(doc, "שָׁלוֹם רַב לָכֶם", line_crop=True, score=0.6)
        self.run_with(doc, StandIn("ספר טוב מאוד היום", 0.99))
        self.assertEqual(doc.blocks[0].text, "שָׁלוֹם רַב לָכֶם")
        self.assertFalse(doc.pages[0].signals["handwriting_lines"]["chosen"])

    def test_weak_print_line_keeps_the_richer_reading(self):
        for written, chosen in (("שלום רב לכם", True), ("שלום רב", True), ("שלו רב", True), ("שלום", True), ("...", False)):
            with self.subTest(written=written):
                doc = document()
                printed(doc, "שלו רב", line_crop=True, score=0.3)
                self.run_with(doc, StandIn(written, 0.8))                 # under HANDWRITING_SURE: richness decides
                self.assertEqual(doc.blocks[0].text, written if chosen else "שלו רב")
                self.assertEqual(doc.pages[0].signals["handwriting_lines"]["reason"], "line_crop_weak")

    def test_page_read_as_several_lines_is_not_read_again(self):
        doc = document()
        printed(doc, "ספר", line_crop=False)
        doc.blocks[0].lines[0].bbox = [0, 0, 300, 18]
        doc.blocks[0].lines.append(Line("טוב", [0, 22, 300, 40]))  # two lines that do not overlap
        reader = StandIn("שלום רב לכם")
        self.run_with(doc, reader)
        self.assertEqual(reader.calls, 0)

    def test_a_one_line_page_reading_that_holds_its_ink_is_weighed_only_when_line_shaped(self):
        doc = document()
        printed(doc, "ספר טוב", line_crop=False)
        self.run_with(doc, StandIn("שלום רב לכם", 0.95), image=line(600, 60))
        self.assertEqual(doc.pages[0].signals["handwriting_lines"]["reason"], "line_image_text")  # a line-shaped image
        square = document()
        printed(square, "ספר טוב", line_crop=False)
        self.run_with(square, StandIn("שלום רב לכם", 0.95), image=line(100, 60))
        self.assertEqual(square.blocks[0].text, "ספר טוב")
        self.assertNotIn("handwriting_lines", square.pages[0].signals)

    def test_a_crop_the_router_calls_handwriting_is_weighed_when_no_other_rule_names_it(self):
        for called, reason in ((True, "line_image_router"), (False, None)):
            doc = document()
            printed(doc, "ספר טוב", line_crop=False)
            with patch.object(handwriting_lines.line_router, "handwritten_line", return_value=called):
                self.run_with(doc, StandIn("שלום רב לכם", 0.95), image=line(100, 60))  # not line-shaped: no other rule
            seen = doc.pages[0].signals.get("handwriting_lines", {}).get("reason")
            self.assertEqual(seen, reason)

    def test_plain_print_is_not_swapped_by_the_wider_checks(self):
        # Old print on stained paper: a weak print score, no reading by the print line reader, an unsure handwriting reading.
        for crop, score in ((True, 0.3), (False, None)):
            for plain in (True, False):
                doc = document()
                printed(doc, "ספר טוב", line_crop=crop, score=score)
                with patch.object(handwriting_lines.line_router, "plainly_print", return_value=plain):
                    self.run_with(doc, StandIn("שלים ר", 0.7 if crop else 0.95))
                self.assertEqual(doc.blocks[0].text, "ספר טוב" if plain else "שלים ר")

    def test_a_much_shorter_handwriting_reading_does_not_replace_the_print_reading(self):
        for crop, score in ((True, 0.3), (False, None)):
            doc = document()
            printed(doc, "ספר טוב מאוד לקריאה", line_crop=crop, score=score)
            with patch.object(handwriting_lines.line_router, "plainly_print", return_value=False):
                self.run_with(doc, StandIn("של", 0.8 if crop else 0.93))
            self.assertEqual(doc.blocks[0].text, "ספר טוב מאוד לקריאה")
            self.assertFalse(doc.pages[0].signals["handwriting_lines"]["chosen"])

    def test_a_plain_print_crop_keeps_the_older_rules(self):
        doc = document()
        printed(doc, "ספר", line_crop=True, score=0.3)
        with patch.object(handwriting_lines.line_router, "plainly_print", return_value=True):
            self.run_with(doc, StandIn("שלום רב לכם", 0.8))  # richer than a weak print reading: kept since 0.4.9
        self.assertEqual(doc.blocks[0].text, "שלום רב לכם")

    def test_a_one_line_page_reading_short_for_its_ink_is_kept_unless_the_handwriting_reading_is_richer_or_sure(self):
        doc = document()
        printed(doc, "ספר טוב", line_crop=False)
        doc.pages[0].flags.append("ocr_short_for_ink")
        self.run_with(doc, StandIn("שלום", 0.8))
        self.assertEqual(doc.blocks[0].text, "ספר טוב")
        self.assertEqual(doc.pages[0].signals["handwriting_lines"]["reason"], "line_image")

    def test_unavailable_reader_keeps_the_print_reading(self):
        doc = document()
        printed(doc, "", line_crop=False)
        with patch("heocr.models.locate", side_effect=OSError("missing")):
            handwriting_lines.reconsider(doc, 0, line(), 1.0, 0, 0, 0)
        self.assertIn("handwriting_reader_unavailable", doc.flags)
        self.assertEqual(doc.unread[0].reason, "ocr_found_no_text")


def png(image):
    out = BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


class SettingsTest(TestCase):
    def settings(self, **kwargs):
        seen = {}

        def read_image(body, doc):
            seen.update(on=doc._handwriting_lines, settings=dict(doc._ocr_settings or {}), options=dict(doc.options.get("ocr", {})))

        with patch("heocr.images.read_image", side_effect=read_image):
            extract(png(line()), **kwargs)
        return seen

    def test_on_by_default_and_off_on_request(self):
        on = self.settings()
        self.assertTrue(on["on"])
        self.assertNotIn("handwriting_lines", on["settings"])  # the ordinary reading's settings stay as in 0.4.8.3
        off = self.settings(handwriting_lines=False)
        self.assertFalse(off["on"])
        self.assertIs(off["options"].get("handwriting_lines"), False)

    def test_a_named_model_leaves_it_off(self):
        self.assertFalse(self.settings(ocr_model="old-print")["on"])

    def test_command_line_opt_out(self):
        self.assertTrue(build_parser().parse_args(["x.png"]).handwriting_lines)
        self.assertFalse(build_parser().parse_args(["x.png", "--no-handwriting-lines"]).handwriting_lines)
class AutoLineTests(TestCase):
    def setUp(self):
        second_agrees(self)

    @staticmethod
    def image(stacked=False):
        image = Image.new("L", (360, 50), "white")
        draw = ImageDraw.Draw(image)
        for top in ((4, 29) if stacked else (15,)):
            for x in range(20, 340, 20):
                draw.rectangle((x, top, x + 6, top + 12), fill=0)
        return image

    def test_geometry_requires_one_wide_line(self):
        self.assertTrue(handwriting_lines.is_auto_line(self.image()))
        self.assertFalse(handwriting_lines.is_auto_line(self.image(stacked=True)))
        self.assertFalse(handwriting_lines.is_auto_line(self.image().crop((0, 0, 140, 50))))

    def test_opt_in_uses_the_whole_frame_before_print(self):
        body = BytesIO()
        self.image().save(body, format="PNG")
        reader = Mock()
        reader.read.return_value = ("כתב יד", 0.4)
        with patch.object(handwriting_lines, "_reader", return_value=reader), patch(
                "heocr.ocr.line_crop.read_line_crop", side_effect=AssertionError("print route ran")):
            doc = extract(body.getvalue(), handwriting_auto_line=True)
        self.assertEqual(doc.text.strip(), "כתב יד")
        self.assertEqual(reader.read.call_args.args[0].size, (360, 50))
        self.assertEqual(doc.pages[0].signals["handwriting_auto_line"], {"eligible": True, "chosen": True})

    def test_empty_read_leaves_the_image_for_ordinary_ocr(self):
        doc = document()
        page = Page(0, 360, 50, "T5", "none")
        with patch.object(handwriting_lines, "_reader", return_value=StandIn("")):
            self.assertFalse(handwriting_lines.read_auto_line(doc, page, self.image(), 1.0))
        self.assertEqual(doc.pages, [])
        self.assertEqual(page.signals["handwriting_auto_line"], {"eligible": True, "chosen": False})


class HebrewWordPriorTest(TestCase):
    """Exercise the shipped lookup with invented keys and check its pins."""

    def test_v1_prior_and_character_model(self):
        import gzip
        import hashlib
        import json
        from pathlib import Path

        from heocr.ocr import handwriting_reader as decoder

        path = Path(decoder.__file__).parents[1] / "models_data/heocr_lines_handwriting.priors.json.gz"
        data = json.loads(gzip.decompress(path.read_bytes()))
        char_pin = hashlib.sha256(json.dumps(data["char_lm"], sort_keys=True, separators=(",", ":")).encode())
        self.assertEqual(char_pin.hexdigest(), "bd43cb69f46d4f2e9cc2a4e5df69125574a901a3b07f77f238865206a2abac33")
        _, prior = decoder.load_priors(path, str, handwriting_lines.PRIORS_SHA256)
        self.assertEqual(prior.total, 287079)
        self.assertEqual(len(prior.counts), 2284)
        self.assertEqual(sum(prior.counts.values()), prior.total)  # this list has no cutoff: every counted word is in it
        self.assertTrue(all(prior._logprob(w) > prior.oov_logprob for w in prior.counts))
        self.assertTrue(all(not any("\u0591" <= c <= "\u05c7" for c in w) for w in prior.counts))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            decoder.load_priors(path, str, "0" * 64)

    def test_visual_lookup_prefix_and_floor(self):
        import math

        from heocr.ocr.handwriting_reader import WordPrior

        prior = WordPrior({"אבג": 10}, 1000, -14.0, -2.5, lambda s: s[::-1])
        self.assertAlmostEqual(prior.bonus("גבא"), math.log(0.01) + 14)
        self.assertAlmostEqual(prior.bonus("גבאו"), prior.bonus("גבא") - 2.5)
        self.assertEqual(prior.bonus("תתת"), 0.0)
