import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import heocr
from heocr.cli import main
from heocr.ocr.tesseract import parse_tsv
from heocr.pdf.reader import LAYER_MISSPELT_MIN
from tests.synth.pdf import PdfPage, TextLine, lines_block, make_pdf

FAKE = [sys.executable, str(Path(__file__).parent / "synth" / "fake_tesseract.py")]
FULL_PAGE = [(0, 0, 595, 842)]
# HEBREW with letters swapped, as a garbage OCR layer has them (D-bench set B pdf_t4_garbage): final
# forms inside words, plain forms at their ends, none at a word's start (that would be reversed text).
SCRAMBLED = ["המץיע יגיש אט הצעטו עד המוםדכ", "הקבוע בםסמכי המכרז ולא יאוחר", "מהשעה הנקובה בהם על פי ההוראוט", "שלהלן ובהטאם לתנאים המפורטימ", "נטונים נוםפים ניתנים לעיונ"]
HEBREW = ["המציע יגיש את הצעתו עד המועד", "הקבוע במסמכי המכרז ולא יאוחר", "מהשעה הנקובה בהם על פי ההוראות", "שלהלן ובהתאם לתנאים המפורטים", "נתונים נוספים ניתנים לעיון"]

DAMAGED = ["המציע יגיש את הצ%תו עד המועד", "הקבוע במסמכי המכ#ז ולא יאוחר", "מהשעה הנקובה בהם על פי ההוראות", "שלהלן ובהתאם לתנ$ים המפורטים", "נתונים נוספים ניתנים לעיון"]


class OcrRouteTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tessdata = Path(self.tmp.name) / "tessdata"
        self.tessdata.mkdir()
        (self.tessdata / "heb.traineddata").write_bytes(b"fake heb model")
        self.log = Path(self.tmp.name) / "calls.jsonl"
        env = {"FAKE_TESSDATA": str(self.tessdata), "FAKE_LOG": str(self.log)}
        patcher = mock.patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("TESSDATA_PREFIX", None)

    def calls(self) -> list[list[str]]:
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()] if self.log.exists() else []

    def test_gray_otsu_serializes_grayscale_and_selects_internal_threshold(self) -> None:
        from PIL import Image

        from heocr.ocr.tesseract import Tesseract

        engine = Tesseract.find(FAKE)
        raster = Image.new("RGB", (12, 12), (10, 60, 120))
        sent = []
        run = engine._recognize_call

        def inspect(source, base, dpi, psm):
            with Image.open(source) as image:
                sent.append((image.mode, image.getpixel((0, 0))))
            return run(source, base, dpi, psm)

        with mock.patch.object(engine, "_recognize_call", inspect):
            engine.recognize(raster)
            engine.photo_gray_otsu = True
            engine.recognize(raster)
        self.assertEqual(sent, [("RGB", (10, 60, 120)), ("L", raster.convert("L").getpixel((0, 0)))])
        calls = [call for call in self.calls() if not call[0].startswith("--")]
        self.assertNotIn("-c", calls[0])
        self.assertEqual(calls[1][calls[1].index("-c") + 1], "thresholding_method=0")

    def test_image_only_page_is_read_by_ocr(self) -> None:
        # A white scan: the fake engine's lines are all there is, so no ink is left unread. Stock heb, so the
        # block's ocr object holds no route.
        doc = heocr.extract(make_pdf([PdfPage(images=FULL_PAGE, image_gray=0xFF)]), tesseract=FAKE, ocr_model="heb")
        page = doc.pages[0]
        self.assertEqual((page.page_class, page.route, page.coverage["status"]), ("T5", "ocr", "ocr"))
        self.assertEqual([b.text for b in doc.blocks], ["שלום עולם\nשורה", "פסקה"])
        first = doc.blocks[0]
        self.assertEqual(first.source, "ocr")
        self.assertIn("ocr_unverified", first.flags)
        self.assertEqual(first.ocr, {"status": "unverified", "engine": "tesseract", "lang": "heb", "psm": 3, "words": 3, "mean_confidence": 91.83, "dpi": 300.0})
        # Boxes are in page points: pixels at 300 dpi times 72/300.
        self.assertEqual([round(v, 2) for v in first.lines[0].bbox], [72.0, 48.0, 504.0, 62.4])
        self.assertEqual(doc.unread, [])

    def test_rows_that_were_run_together_are_reported(self) -> None:
        from heocr.pdf.ocrmerged import Separated

        scan = make_pdf([PdfPage(images=FULL_PAGE, image_gray=0xFF)])

        done = Separated(lines=2, characters=5, unread=[[300.0, 200.0, 900.0, 290.0]])
        with mock.patch("heocr.pdf.ocrmerged.separate", return_value=done):
            doc = heocr.extract(scan, tesseract=FAKE, ocr_model="heb")
        page, (unread,) = doc.pages[0], doc.unread
        self.assertEqual((unread.scope, unread.reason, [round(v) for v in unread.bbox]), ("line", "ocr_line_unread", [72, 48, 216, 70]))
        self.assertEqual((page.coverage["ocr_merged_rows_separated"], page.coverage["ocr_line_unread"], page.coverage["status"]), (2, 1, "partial"))
        self.assertLessEqual({"ocr_merged_rows_separated", "ocr_line_unread"}, set(page.flags))
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_place_is_reported_once_when_its_rows_were_run_together(self) -> None:
        from heocr.pdf import ocrfound
        from heocr.pdf.ocrmerged import Separated

        lost, half, elsewhere = [300, 400, 900, 440], [300, 400, 1500, 440], [300, 900, 1500, 940]
        both, words = [280.0, 380.0, 920.0, 470.0], [[300.0, 398.0, 900.0, 442.0]]
        for name, found, done, left in (
                ("read apart since", [lost], Separated(lines=1, words=words), []),
                ("only half of it read apart", [half], Separated(lines=1, words=words), [half]),
                ("both rows in doubt", [lost], Separated(unread=[both]), [both]),
                ("another place", [elsewhere], Separated(unread=[both]), [elsewhere, both])):
            def recover(*args, unread=None, **kwargs):
                unread.extend([float(v) for v in box] for box in found)
                return args[3]

            with (self.subTest(name), mock.patch.object(ocrfound, "recover_found_lines", side_effect=recover),
                  mock.patch("heocr.pdf.reader.without_pale", side_effect=lambda gray, lines, boxes: boxes),
                  mock.patch("heocr.pdf.ocrmerged.separate", return_value=done)):
                doc = heocr.extract(make_pdf([PdfPage(images=FULL_PAGE, image_gray=0xFF)]), tesseract=FAKE)
                page, entries = doc.pages[0], [entry for entry in doc.unread if entry.reason == "ocr_line_unread"]
                self.assertEqual([[round(v) for v in entry.bbox] for entry in entries], [[round(v * 72 / 300) for v in box] for box in left])
                self.assertEqual(page.coverage.get("ocr_line_unread", 0), len(left))
                self.assertEqual(page.flags.count("ocr_line_unread"), min(1, len(left)))
                self.assertEqual(page.coverage["status"], "partial" if left else "ocr")

    def test_pdf_with_digital_and_image_only_pages_reads_each_in_order(self) -> None:
        body = make_pdf([
            PdfPage(lines=lines_block(["לפני הסריקה"])),
            PdfPage(images=FULL_PAGE, image_gray=0xFF),
            PdfPage(lines=lines_block(["אחרי הסריקה"])),
        ])
        doc = heocr.extract(body, tesseract=FAKE, ocr_model="heb", check_numbers=False)
        self.assertEqual([page.route for page in doc.pages], ["text_layer", "ocr", "text_layer"])
        self.assertEqual([block.page for block in doc.blocks], [0, 1, 1, 2])
        self.assertEqual(doc.blocks[0].text, "לפני הסריקה")
        self.assertEqual(doc.blocks[-1].text, "אחרי הסריקה")
        self.assertEqual(doc.unread, [])
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_hebrew_comma_spacing_after_ocr(self) -> None:
        body = make_pdf([PdfPage(images=FULL_PAGE, image_gray=0xFF)])
        with mock.patch.dict(os.environ, {"FAKE_LINE": "הזריחה החלה , ועלה האור"}):
            doc = heocr.extract(body, tesseract=FAKE, ocr_model="heb", ocr_psm=7, check_numbers=False)
        self.assertEqual(doc.pages[0].route, "ocr")
        self.assertEqual(doc.blocks[0].text, "הזריחה החלה, ועלה האור")
        self.assertEqual(doc.blocks[0].lines[0].text, doc.blocks[0].text)
        self.assertEqual(doc.blocks[0].repairs[0]["rule"], "hebrew_comma_spacing")

    def test_restore_date_parentheses_after_ocr(self) -> None:
        raw = "השעון ייחנך ביום 11) בינואר (2027."
        expected = "השעון ייחנך ביום (11 בינואר 2027)."
        body = make_pdf([PdfPage(images=FULL_PAGE, image_gray=0xFF)])
        options = dict(tesseract=FAKE, ocr_model="heb", ocr_psm=7, check_numbers=False)
        with mock.patch.dict(os.environ, {"FAKE_LINE": raw}):
            off = heocr.extract(body, repairs=False, **options)
            on = heocr.extract(body, **options)
        before, = off.blocks
        after, = on.blocks
        self.assertEqual(on.pages[0].route, "ocr")
        self.assertEqual(before.text, raw)
        self.assertEqual(after.text, expected)
        self.assertEqual(after.lines[0].text, expected)
        self.assertEqual(after.lines[0].bbox, before.lines[0].bbox)
        self.assertEqual(after.repairs, [{
            "rule": "ocr_date_bracket_order", "from": "U+0029 U+0028", "to": "U+0028 U+0029", "count": 1,
        }])
        self.assertEqual(heocr.validate(on.to_dict()), [])

    def test_restore_hebrew_ellipsis_after_ocr(self) -> None:
        raw = "השועל חיכה... והרוח התחזקה"
        body = make_pdf([PdfPage(images=FULL_PAGE, image_gray=0xFF)])
        options = dict(tesseract=FAKE, ocr_model="heb", ocr_psm=7, check_numbers=False)
        with mock.patch.dict(os.environ, {"FAKE_LINE": raw}):
            off = heocr.extract(body, repairs=False, **options)
            on = heocr.extract(body, **options)
        before, = off.blocks
        after, = on.blocks
        self.assertEqual(before.text, raw)
        self.assertEqual(after.text, "השועל חיכה… והרוח התחזקה")
        self.assertEqual(after.lines[0].text, after.text)
        self.assertEqual(after.lines[0].bbox, before.lines[0].bbox)
        self.assertEqual(after.repairs, [{"rule": "ocr_hebrew_ellipsis", "from": "...", "to": "…", "count": 1}])
        self.assertEqual(heocr.validate(on.to_dict()), [])

    def test_force_ocr_reads_a_text_layer_page_by_ocr(self) -> None:
        # A workaround for a text layer heocr reads badly: every PDF page goes to OCR, its layer ignored.
        pdf = make_pdf([PdfPage(lines=lines_block(["שורה ראשונה של מסמך", "שורה שנייה של מסמך"]))])
        self.assertEqual(heocr.extract(pdf, tesseract=FAKE).pages[0].route, "text_layer")
        doc = heocr.extract(pdf, tesseract=FAKE, force_ocr=True)
        page = doc.pages[0]
        self.assertEqual((page.page_class, page.route), ("T1", "ocr"))  # the class says what the page is; the route how it was read
        self.assertIn("ocr_forced", page.flags)
        self.assertTrue(doc.options["force_ocr"])
        self.assertTrue(doc.blocks and all(b.source == "ocr" for b in doc.blocks))
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_force_ocr_needs_ocr(self) -> None:
        pdf = make_pdf([PdfPage(lines=lines_block(["שורה אחת"]))])
        with self.assertRaises(ValueError):
            heocr.extract(pdf, ocr=False, force_ocr=True)
        path = Path(self.tmp.name) / "one.pdf"
        path.write_bytes(pdf)
        from heocr.cli import main

        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(main([str(path), "--force-ocr", "--no-ocr"]), 1)
        self.assertIn("--no-ocr", err.getvalue())

    def test_provenance_has_versions_and_hashes_and_no_paths(self) -> None:
        doc = heocr.extract(make_pdf([PdfPage(images=FULL_PAGE)]), tesseract=FAKE)
        components = doc.to_dict()["producer"]["components"]
        self.assertEqual(components["tesseract"], "tesseract 5.9.9")
        self.assertEqual(components["tesseract:psm"], "3")
        expected = hashlib.sha256(b"fake heb model").hexdigest()
        self.assertEqual(components["tesseract:heb.traineddata"], f"sha256:{expected}")
        self.assertNotIn(str(self.tessdata), doc.to_json())
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        recognition = [c for c in self.calls() if c and not c[0].startswith("--")][0]
        self.assertEqual(recognition[recognition.index("-l") + 1], "heb")
        self.assertEqual(recognition[recognition.index("--psm") + 1], "3")

    def test_language_list_is_the_users_choice(self) -> None:
        (self.tessdata / "eng.traineddata").write_bytes(b"fake eng model")
        doc = heocr.extract(make_pdf([PdfPage(images=FULL_PAGE)]), tesseract=FAKE, ocr_lang="heb+eng", ocr_psm=6)
        components = doc.components
        self.assertIn("tesseract:eng.traineddata", components)
        self.assertEqual(doc.blocks[0].ocr["lang"], "heb+eng")
        recognition = [c for c in self.calls() if c and not c[0].startswith("--")][0]
        self.assertEqual(recognition[recognition.index("-l") + 1], "heb+eng")
        self.assertEqual(recognition[recognition.index("--psm") + 1], "6")

    def test_missing_model_is_unavailable_not_raised(self) -> None:
        doc = heocr.extract(make_pdf([PdfPage(images=FULL_PAGE)]), tesseract=FAKE, ocr_lang="heb+eng")
        self.assertEqual(doc.unread[0].reason, "ocr_route_unavailable")
        self.assertIn("no eng.traineddata", doc.unread[0].detail)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_no_tesseract(self) -> None:
        doc = heocr.extract(make_pdf([PdfPage(images=FULL_PAGE)]), tesseract=str(Path(self.tmp.name) / "no-such-program"))
        self.assertEqual((doc.unread[0].reason, doc.unread[0].detail), ("ocr_route_unavailable", "class T5; tesseract not found"))
        self.assertIn("route_unavailable", doc.pages[0].flags)

    def test_failure_is_reported(self) -> None:
        with mock.patch.dict(os.environ, {"FAKE_FAIL": "1"}):
            doc = heocr.extract(make_pdf([PdfPage(images=FULL_PAGE)]), tesseract=FAKE)
        self.assertEqual(doc.unread[0].reason, "ocr_failed")

    def test_skipped_lines_are_looked_for_on_every_scan_whatever_its_layer(self) -> None:
        # A scan with a hidden text layer that is not used is read by OCR alone, as one with no layer is.
        from PIL import Image

        from heocr.ocr.regions import in_flat_tones, is_photo
        from heocr.pdf import ocrfound

        def one_unread(engine, find, image, result, dpi, stop=None, line_reader=None, unread=None):
            unread.append([300, 400, 1500, 460])
            return result

        garbage = lines_block(["Ylv xqw zzkp wvvr", "Qwx zzr kkpt vbnm", "Zxq wvb nmkl prtw"])
        yellowed = Image.linear_gradient("L").resize((595, 842)).point(lambda v: 190 + v // 5)  # by its light, a photo; one of two images, as archives store a scan
        self.assertTrue(is_photo(yellowed) and not in_flat_tones(yellowed))
        for name, page, forced, looked in (
                ("paper that yellowed unevenly", PdfPage(lines=garbage, invisible=True, rasters=[(0, 0, 595, 842, yellowed)], images=[(0, 0, 9, 9)]), False, True),
                ("no layer", PdfPage(images=FULL_PAGE), False, True),
                ("foreign layer", PdfPage(lines=garbage, invisible=True, images=FULL_PAGE), False, True),
                ("layer passed over", PdfPage(lines=lines_block(HEBREW), invisible=True, images=FULL_PAGE), True, True),
                ("no scan", PdfPage(lines=lines_block(HEBREW)), True, False)):
            with self.subTest(name), mock.patch.object(ocrfound, "recover_found_lines", side_effect=one_unread) as find:
                doc = heocr.extract(make_pdf([page, PdfPage(lines=lines_block(HEBREW))]), tesseract=FAKE, force_ocr=forced)  # a Hebrew document
                self.assertEqual(find.call_count, int(looked))
                entries = [u for u in doc.unread if u.reason == "ocr_line_unread"]
                self.assertEqual(len(entries), int(looked))
                self.assertEqual("ocr_line_unread" in doc.pages[0].flags, looked)
                if looked:
                    self.assertEqual((entries[0].scope, entries[0].page, [round(v) for v in entries[0].bbox]), ("line", 0, [72, 96, 360, 110]))
                    self.assertEqual((doc.pages[0].coverage["ocr_line_unread"], doc.pages[0].coverage["status"]), (1, "partial"))
                self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_short_text_is_looked_for_by_the_height_of_the_words_without_the_added_lines(self) -> None:
        # Short pieces of text are cut out by it: with another height, a piece reported before could be lost without a word.
        from dataclasses import replace

        from heocr.pdf import ocrfound, ocrspots

        seen = {}

        def one_more(engine, find, image, result, dpi, stop=None, line_reader=None, unread=None):
            seen["before"] = result
            first = result.lines[0]
            box = [300, 1500, 1500, 1700]
            return replace(result, lines=[*result.lines, replace(first, bbox=box, words=[replace(w, bbox=box) for w in first.words])])

        page = PdfPage(images=FULL_PAGE)
        for added in (True, False):
            with self.subTest(added=added), \
                    mock.patch.object(ocrfound, "recover_found_lines", side_effect=one_more if added else lambda engine, find, image, result, dpi, **_: result), \
                    mock.patch.object(ocrfound, "without_fragments", side_effect=lambda before, result, unread: (result, [])), \
                    mock.patch.object(ocrspots, "word_height", return_value=17.5) as measured, \
                    mock.patch.object(ocrspots, "recover", wraps=ocrspots.recover) as short:
                heocr.extract(make_pdf([page, PdfPage(lines=lines_block(HEBREW))]), tesseract=FAKE)
                self.assertEqual([call.kwargs["typical"] for call in short.call_args_list], [17.5 if added else None])
                if added:
                    self.assertIs(measured.call_args_list[0].args[1], seen["before"])

    def test_foreign_ocr_layer_is_ignored_and_reread(self) -> None:
        garbage = [TextLine(t, 50, 780 - 18 * i, rtl=False) for i, t in enumerate(["CMLL LLIL NNOI", "IJLL CMMI LLOO", "NLLI CMLL"])]
        doc = heocr.extract(make_pdf([PdfPage(lines=garbage, invisible=True, images=FULL_PAGE)]), tesseract=FAKE)
        self.assertEqual(doc.pages[0].page_class, "T4")
        self.assertIn("text_layer_ignored", doc.pages[0].flags)
        self.assertNotIn("CMLL", doc.text)
        self.assertIn("שלום עולם", doc.text)

    def sandwich(self, layer: list[str], extra_paragraph: bool = False) -> PdfPage:
        """An invisible layer over a page scan whose ink lies under the layer's lines, as a correct
        sandwich PDF has it; with ``extra_paragraph``, the scan also holds a paragraph the layer lacks."""
        from PIL import Image, ImageDraw

        probe = heocr.extract(make_pdf([PdfPage(lines=lines_block(layer))]), ocr=False)
        k = 150 / 72
        scan = Image.new("L", (round(595 * k), round(842 * k)), 255)
        draw = ImageDraw.Draw(scan)
        for line in (l for b in probe.blocks for l in b.lines):
            x0, y0, x1, y1 = line.bbox
            for x in range(int(x0 * k) + 2, int(x1 * k) - 2, 9):  # glyph-like strokes inside the line
                draw.rectangle([x, y0 * k + 2, x + 4, y1 * k - 2], fill=0)
        if extra_paragraph:
            for row in range(6):
                for x in range(120, 1100, 9):
                    draw.rectangle([x, 1400 + row * 40, x + 4, 1425 + row * 40], fill=0)
        return PdfPage(lines=lines_block(layer), invisible=True, rasters=[(0, 0, 595, 842, scan)])

    def test_a_partial_ocr_layer_is_flagged(self) -> None:
        # The OCR software skipped a paragraph: the layer is kept, and the uncovered ink is reported.
        with mock.patch.dict(os.environ, {"FAKE_LINE": HEBREW[0]}):
            doc = heocr.extract(make_pdf([self.sandwich(HEBREW * 4, extra_paragraph=True)]), tesseract=FAKE)  # 20 lines, 6 left out
        page = doc.pages[0]
        self.assertEqual(page.page_class, "T1")
        self.assertIn("ocr_short_for_ink", page.flags)
        (entry,) = doc.unread
        self.assertEqual((entry.reason, entry.page), ("ocr_short_for_ink", 0))
        self.assertGreaterEqual(page.coverage["layer_scan_ink_outside_share"], 0.10)

    def test_a_partial_ocr_layer_recovers_only_uncovered_rows(self) -> None:
        from heocr.ocr.tesseract import OcrLine, OcrResult, Tesseract

        layer = [HEBREW[0]] * 5
        original = Tesseract.recognize
        recovered = []

        def recognize(engine, image, *, dpi, psm=None, **options):
            if psm == 7 and image.width > 1800:
                box = image.convert("L").point(lambda x: 255 if x < 150 else 0).getbbox()
                recovered.append(box)
                return OcrResult([OcrLine("דוגמה של שורה נוספת", list(box), [96])])
            return original(engine, image, dpi=dpi, psm=psm, **options)

        with mock.patch.dict(os.environ, {"FAKE_LINE": HEBREW[0]}), mock.patch.object(Tesseract, "recognize", recognize):
            doc = heocr.extract(make_pdf([self.sandwich(layer, extra_paragraph=True)]), tesseract=FAKE, ocr_model="heb")
        self.assertEqual(doc.pages[0].route, "text_layer+ocr_regions")
        self.assertEqual(doc.text.count(HEBREW[0]), len(layer))
        blocks = [block for block in doc.blocks if "layer_scan_row_recovered" in block.flags]
        self.assertEqual(len(blocks), len(recovered))
        self.assertTrue(blocks)
        self.assertTrue(all(block.bbox[1] > 600 for block in blocks))
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def ocr_layer_page(self) -> bytes:
        """An invisible Hebrew layer over a full-page image: someone's OCR, plausible letters."""
        return make_pdf([PdfPage(lines=lines_block(HEBREW), invisible=True, images=FULL_PAGE)])

    def read_layer(self, layer: list[str], line: str, confidence: str = "95.0") -> heocr.Document:
        """An invisible layer over its page scan, every one-line OCR call answered with ``line``."""
        page = self.sandwich(layer)
        with mock.patch.dict(os.environ, {"FAKE_LINE": line, "FAKE_CONF": confidence}):
            return heocr.extract(make_pdf([page]), tesseract=FAKE)

    def test_an_ocr_layer_that_a_second_reading_confirms_is_kept(self) -> None:
        # The fake answers every one-line call with the same text, so every layer line is that text.
        with mock.patch.dict(os.environ, {"FAKE_LINE": HEBREW[0]}):
            doc = heocr.extract(make_pdf([PdfPage(lines=lines_block([HEBREW[0]] * 5), invisible=True, images=FULL_PAGE)]), tesseract=FAKE)
        page = doc.pages[0]
        self.assertEqual(page.page_class, "T1")
        self.assertIn("text_layer_is_ocr", page.flags)
        self.assertNotIn("ocr_layer_disagrees", page.flags)
        self.assertIn(HEBREW[0], doc.text)
        self.assertTrue(any(call[call.index("--psm") + 1] == "7" for call in self.calls() if "--psm" in call))  # one-line checks ran

    def test_a_kept_ocr_layer_is_not_read_again_from_its_own_scan(self) -> None:
        # set C pdf_t1_ocr_layer: masking the layer out of its scan left residue that region OCR read
        # as noise at low confidence, reported as unread although the layer holds the scan's text.
        with mock.patch.dict(os.environ, {"FAKE_LINE": HEBREW[0]}):
            doc = heocr.extract(make_pdf([self.sandwich([HEBREW[0]] * 5)]), tesseract=FAKE)
        page = doc.pages[0]
        self.assertEqual(page.page_class, "T1")
        self.assertEqual(doc.unread, [])
        self.assertLess(page.coverage["layer_scan_ink_outside_share"], 0.10)
        self.assertEqual((page.coverage["image_regions_layer_scan"], page.coverage["image_regions_no_ocr_needed"]), (1, 1))
        self.assertEqual(page.coverage["image_regions_unread"], 0)
        self.assertFalse([b for b in doc.blocks if b.source == "ocr"])
        recognitions = [c for c in self.calls() if c[:1] not in (["--version"], ["--list-langs"])]
        self.assertTrue(recognitions and all("--psm" in c and c[c.index("--psm") + 1] == "7" for c in recognitions))  # only the layer check

    def test_a_scrambled_layer_that_a_confident_reading_contradicts_is_read_by_ocr(self) -> None:
        # A permutation of the page's letters: final forms inside words, plain forms at their ends.
        doc = self.read_layer(SCRAMBLED, "המציע יגיש את הצעתו עד המועד")
        page = doc.pages[0]
        self.assertEqual(page.page_class, "T4")
        self.assertIn("ocr_layer_disagrees", page.flags)
        self.assertIn("foreign_ocr_layer", page.flags)
        self.assertNotIn(SCRAMBLED[1], doc.text)
        self.assertIn("שלום עולם", doc.text)  # the page OCR (fake's default page)
        self.assertGreaterEqual(page.signals["ocr_layer_misspelt_share"], LAYER_MISSPELT_MIN)
        self.assertLess(page.signals["ocr_layer_agreement"], 0.5)

    def test_a_well_spelt_layer_that_our_reading_contradicts_is_kept(self) -> None:
        # A hard scan with a good foreign layer: our OCR disagrees, but the layer gives no sign of being wrong.
        doc = self.read_layer(HEBREW, "טקסט אחר לגמרי שאינו בשכבה")
        page = doc.pages[0]
        self.assertEqual(page.page_class, "T1")
        self.assertIn("ocr_layer_disagrees_kept", page.flags)
        self.assertNotIn("ocr_layer_disagrees", page.flags)
        self.assertIn(HEBREW[1], doc.text)
        self.assertEqual(doc.unread, [])
        self.assertLess(page.signals["ocr_layer_agreement"], 0.5)
        self.assertEqual(page.signals["ocr_layer_misspelt_share"], 0.0)

    def test_a_strong_disagreement_needs_less_misspelling_to_replace_a_layer(self) -> None:
        # set E's T4 grain-and-table pages: a scrambled layer over a table is mostly short cells, numbers
        # and dates, so it is misspelt less (0.125) than one over running text. With barely a fifth of
        # the letters shared and a confident reading of ours, that is enough; the margin still holds.
        from heocr.pdf.reader import LayerCheck

        wrong = lambda agreement, confidence, layer, ours: LayerCheck(agreement, confidence, layer, ours).layer_is_wrong
        self.assertTrue(wrong(0.22, 88.0, 0.125, 0.0))
        self.assertFalse(wrong(0.45, 88.0, 0.125, 0.0))  # a moderate disagreement keeps the usual floor
        self.assertFalse(wrong(0.22, 88.0, 0.0, 0.0))  # a well-spelt layer is never replaced on disagreement alone
        self.assertFalse(wrong(0.22, 88.0, 0.125, 0.05))  # the margin over our reading still holds
        self.assertFalse(wrong(0.22, 30.0, 0.125, 0.0))  # nor when our reading is not confident
        # The lower floor needs our reading to be clearly credible: real two-column and pointed pages can
        # pair their lines badly (agreement 0.0) while the layer is no worse than ours.
        self.assertFalse(wrong(0.0, 72.0, 0.125, 0.0))  # confident enough to read, not to overrule at 12.5%
        self.assertFalse(wrong(0.0, 88.0, 0.125, None))  # our own spelling unmeasured: no evidence of our side
        self.assertTrue(wrong(0.0, 72.0, 0.30, 0.0))  # the usual floor still applies at any agreement below 0.5

    def test_a_pooled_page_without_spelling_evidence(self) -> None:
        # The open synthetic set G: a table of one-word cells has no layer line of 8 letters, so its short
        # lines are pooled, and neither side has words enough to spell-check. Only a very confident reading
        # that shares under a third of the layer's letters replaces it. Values are invented.
        from heocr.pdf.reader import LayerCheck

        wrong = lambda agreement, confidence, pooled=True: LayerCheck(agreement, confidence, None, None, pooled).layer_is_wrong
        self.assertFalse(wrong(0.12, 91.0))  # off by default: flagged, not replaced
        with mock.patch("heocr.pdf.reader.LAYER_POOLED_REPLACE", True):
            self.assertTrue(wrong(0.12, 91.0))
            self.assertFalse(wrong(0.12, 91.0, pooled=False))
            self.assertFalse(wrong(0.12, 80.0))
            self.assertFalse(wrong(0.40, 91.0))
            self.assertFalse(wrong(1.0, 91.0))

    def test_a_layer_of_numbers_is_kept_when_its_digits_agree(self) -> None:
        # A table of amounts, dates and codes: no words to spell-check, and letters a Hebrew model reads poorly.
        # Its digits, read in eng, decide whether the layer is kept; otherwise it is read as foreign.
        from heocr.pdf.reader import LayerCheck

        def kept(digit_agreement, digit_confidence=90.0, digits=60):
            return LayerCheck(0.0, 50.0, None, None, True, digit_agreement, digits, digit_confidence).digits_agree

        self.assertTrue(kept(1.0))
        self.assertTrue(kept(0.85))
        self.assertFalse(kept(0.0))
        self.assertFalse(kept(0.6))  # agreeing on barely more than half is not evidence the layer is right
        self.assertFalse(kept(1.0, digit_confidence=55.0))  # our reading is not confident
        self.assertFalse(kept(1.0, digits=20))  # too few digits to say
        self.assertFalse(kept(None))  # no line with digits
        # Digits never replace a layer: a layer that is checked otherwise keeps its own rule.
        self.assertFalse(LayerCheck(0.0, 90.0, None, None, True, 0.0, 60, 90.0).layer_is_wrong)

    def test_short_lines_are_pooled_to_eight_letters(self) -> None:
        from types import SimpleNamespace

        from heocr.pdf.reader import _pooled_lines

        letters = lambda text: sum(ch.isalpha() for ch in text)
        lines = [SimpleNamespace(text=s) for s in ["אב", "1", "גדה", "וז", "חטי", "כל"]]
        groups = _pooled_lines(lines, letters)
        self.assertEqual([[line.text for line in group] for group in groups], [["אב", "גדה", "וז", "חטי"]])  # "1" too short; "כל" left over

    def test_a_scrambled_layer_is_kept_when_our_reading_is_not_confident(self) -> None:
        doc = self.read_layer(SCRAMBLED, "המציע יגיש את הצעתו עד המועד", confidence="30.0")
        page = doc.pages[0]
        self.assertEqual(page.page_class, "T1")
        self.assertIn("ocr_layer_disagrees_kept", page.flags)
        self.assertEqual(page.signals["ocr_layer_check_confidence"], 30.0)

    def read_damaged_layer(self, page_lines: list[str], confidence: str = "95.0", number: str = "", **options) -> heocr.Document:
        """A layer with three damaged words, right in the rest; the page's own OCR reads ``page_lines``."""
        rows = ["level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"]
        for n, line in enumerate(page_lines):
            for k, word in enumerate(line.split()):
                rows.append(f"5\t1\t1\t1\t{n + 1}\t{k + 1}\t{1900 - 200 * k}\t{300 + 80 * n}\t180\t40\t{confidence}\t{word}")
        tsv = Path(self.tmp.name) / "page.tsv"
        tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
        with mock.patch.dict(os.environ, {"FAKE_TSV": str(tsv), "FAKE_LINE": HEBREW[2]}):
            return heocr.extract(make_pdf([self.sandwich([*DAMAGED[:-1], DAMAGED[-1] + number])]), tesseract=FAKE, **options)

    def test_a_layer_with_damaged_words_gives_way_to_a_reading_without_them(self) -> None:
        doc = self.read_damaged_layer(HEBREW)
        page = doc.pages[0]
        self.assertEqual((page.page_class, page.route), ("T4", "ocr"))
        self.assertIn("ocr_layer_damaged", page.flags)
        self.assertEqual(page.signals["ocr_layer_damaged_words"], 3)
        self.assertNotIn("%", doc.text)
        self.assertIn("הצעתו", doc.text)
        self.assertNotIn("ocr_layer_damaged", [item.reason for item in doc.unread])

    def test_a_layer_with_damaged_words_stays_when_the_reading_is_no_better(self) -> None:
        for lines, confidence in ((HEBREW[:1], "95.0"), (DAMAGED, "95.0"), (HEBREW, "45.0")):  # short; as damaged; unsure
            with self.subTest(lines=len(lines), confidence=confidence):
                doc = self.read_damaged_layer(lines, confidence, ocr_recover_lines=False)
                self.assertEqual([(page.page_class, page.route) for page in doc.pages], [("T1", "text_layer")])
                self.assertIn("ocr_layer_damaged_kept", doc.pages[0].flags)
                self.assertIn("נתונים נוספים", doc.text)
                self.assertEqual([item.reason for item in doc.unread], ["ocr_layer_damaged"])

    def test_a_layer_with_damaged_words_stays_when_its_reading_loses_a_number_of_the_page(self) -> None:
        for read, place, route in ((" 1,484", "1,484", "ocr"), (" 1,488", "1,484", "text_layer"), (" 1,488", "1,488", "ocr"), ("", "SESSION", "ocr")):
            with self.subTest(read=read, place=place), mock.patch(  # what stands on the page there
                    "heocr.pdf.layer_numbers.confirmed", lambda numbers, *_: [number for number in numbers if number.text == place]):
                doc = self.read_damaged_layer([*HEBREW[:-1], HEBREW[-1] + read], number=" 1,484", ocr_recover_lines=False)
                self.assertEqual([page.route for page in doc.pages], [route])
                self.assertEqual("1,484" in doc.text, "1,484" in (read.strip(), place) and (route == "text_layer" or read == " 1,484"))

    def test_a_mostly_right_layer_keeps_its_numbers_whatever_else_the_reading_has(self) -> None:
        # The stand-in OCR reads every sampled line alike, so the layer never agrees with it as a mostly right one would.
        with mock.patch("heocr.pdf.reader.DAMAGED_AGREES", 0), mock.patch("heocr.pdf.layer_numbers.confirmed", lambda numbers, *_: numbers):
            doc = self.read_damaged_layer([*HEBREW[:-1], HEBREW[-1] + " 27 1996"], number=" 1,484", ocr_recover_lines=False)
        self.assertEqual([page.route for page in doc.pages], ["text_layer"])

    def test_a_worse_layer_gives_way_when_the_reading_has_more_numbers_of_its_own(self) -> None:
        for read, route in (("", "text_layer"), (" 27", "text_layer"), (" 27 1996", "ocr")):
            with self.subTest(read=read), mock.patch("heocr.pdf.reader.DAMAGED_AGREES", 1.1), \
                    mock.patch("heocr.pdf.layer_numbers.confirmed", lambda numbers, *_: numbers):
                doc = self.read_damaged_layer([*HEBREW[:-1], HEBREW[-1] + read], number=" 1,484", ocr_recover_lines=False)
                self.assertEqual([page.route for page in doc.pages], [route])
                left = [item.detail for item in doc.unread if item.reason == "ocr_layer_number_unread"]
                self.assertEqual([detail.rsplit(" ", 1)[1] for detail in left], ["1,484"] if route == "ocr" else [])

    def test_numbers_that_could_not_be_read_again_never_count_as_printed(self) -> None:
        from PIL import Image

        from heocr.ocr import OcrUnavailable

        failed = mock.patch("heocr.ocr.tesseract.Tesseract.recognize_batch", side_effect=OcrUnavailable("tesseract timed out"))
        for what, stops in (("failed", failed), ("too many", mock.patch("heocr.pdf.layer_numbers.MOST", 0)), ("no time", mock.patch("heocr.pdf.layer_numbers.SECONDS", 0.0))):
            for agrees, route in ((1.1, "ocr"), (0, "text_layer")):  # a worse layer; a mostly right one
                with self.subTest(what=what, route=route), stops, mock.patch("heocr.pdf.reader.DAMAGED_AGREES", agrees), \
                        mock.patch("heocr.pdf.layer_numbers.cut", lambda *_: Image.new("L", (90, 60))):  # ink on the number's place
                    doc = self.read_damaged_layer(HEBREW, number=" 1,484", ocr_recover_lines=False)
                    self.assertEqual([page.route for page in doc.pages], [route])
                    self.assertNotIn("ocr_layer_number_unread", [item.reason for item in doc.unread])

    def test_without_ocr_a_layer_with_damaged_words_is_reported(self) -> None:
        doc = heocr.extract(make_pdf([self.sandwich(DAMAGED)]), ocr=False)
        self.assertIn("ocr_layer_damaged_kept", doc.pages[0].flags)
        self.assertEqual([(item.reason, item.page) for item in doc.unread], [("ocr_layer_damaged", 0)])
        self.assertIn("3", doc.unread[0].detail)

    def test_one_damaged_word_leaves_the_layer_alone(self) -> None:
        doc = heocr.extract(make_pdf([self.sandwich([DAMAGED[0], *HEBREW[1:]])]), ocr=False)
        self.assertNotIn("ocr_layer_damaged_words", doc.pages[0].signals)
        self.assertEqual(doc.unread, [])

    def test_words_that_print_writes_with_signs_are_not_damaged(self) -> None:
        from heocr.pdf.classify import damaged_words

        self.assertEqual(damaged_words("ה[ו]א ו/או ו\\או שם_פרטי 50% מ-20% הנחה# *הערה ת\"א ג'ירפה א+ב $100"), 0)
        self.assertEqual(damaged_words("של%d7מה%a9 הס%d7כמה ספ%d7ק"), 0)  # a coded web address over Hebrew
        self.assertEqual(damaged_words("עול%מות א\ufffdי בתם-%ב"), 3)

    def test_misspelt_share(self) -> None:
        from heocr.pdf.reader import misspelt_share

        self.assertEqual(misspelt_share(" ".join(HEBREW)), 0.0)
        self.assertEqual(misspelt_share('צ\'יפס ת"א מס\' אמן שלום ערך כסף חוץ סוף'), 0.0)  # quotes left out
        self.assertGreaterEqual(misspelt_share(" ".join(SCRAMBLED)), LAYER_MISSPELT_MIN)
        self.assertIsNone(misspelt_share("שתי מילים"))

    def test_without_ocr_the_layer_is_kept_and_marked_unchecked(self) -> None:
        doc = heocr.extract(self.ocr_layer_page(), ocr=False)
        page = doc.pages[0]
        self.assertEqual(page.page_class, "T1")
        self.assertIn("ocr_layer_unchecked", page.flags)
        self.assertIn(HEBREW[1], doc.text)

    def test_a_letterhead_on_every_page_is_read_once_and_kept_on_every_page(self) -> None:
        # Word PDFs on dev: a letterhead or logo drawn on every page went to region OCR on each one
        # (72% of region blocks repeated text read on another page), flagging every page. It is read
        # once; every page keeps its text, as running headers do, with no silent loss by construction.
        page = PdfPage(lines=lines_block(HEBREW), images=[(50, 100, 495, 300)])
        moved = PdfPage(lines=lines_block(HEBREW), images=[(60, 140, 495, 300)])  # drawn 40 points higher on page 3
        doc = heocr.extract(make_pdf([page, page, moved]), tesseract=FAKE)
        region_calls = [c for c in self.calls() if "--psm" in c and c[c.index("--psm") + 1] == "3"]
        self.assertEqual(len(region_calls), 1)  # OCR runs once
        by_page = {n: [b for b in doc.blocks if b.source == "ocr" and b.page == n] for n in range(3)}
        self.assertTrue(by_page[0] and all(by_page[n] for n in (1, 2)))
        for n in (1, 2):  # the same reading, kind and role, flagged and pointing to page 0
            self.assertEqual([(b.text, b.kind, b.role) for b in by_page[n]], [(b.text, b.kind, b.role) for b in by_page[0]])
            self.assertTrue(all("repeated_image_text" in b.flags and b.checks["repeated_image"]["first_page"] == 0 for b in by_page[n]))
            self.assertEqual(doc.pages[n].coverage["image_regions_repeated"], 1)
            self.assertEqual([u for u in doc.unread if u.page == n and u.reason.startswith("image_region")], [])
        self.assertFalse(any("repeated_image_text" in b.flags for b in by_page[0]))
        # each copy sits in its own occurrence's box: page 3's image is 40 points higher
        self.assertAlmostEqual(by_page[2][0].bbox[1] - by_page[0][0].bbox[1], -40.0, delta=0.5)
        for record in doc.pages:  # every region lands in exactly one count
            c = record.coverage
            self.assertEqual(c["image_regions"], c["image_regions_ocr"] + c["image_regions_small"] + c["image_regions_unread"] + c["image_regions_no_ocr_needed"])
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_repeated_image_drawn_over_is_read_on_its_own_page(self) -> None:
        # The same picture on three pages; on the third, a figure is drawn over it (a chart's bars or labels as
        # vector paths). The first reading is copied only where the page shows what the first page showed.
        from PIL import Image, ImageDraw

        picture = Image.new("L", (400, 240), 255)
        ImageDraw.Draw(picture).rectangle([20, 20, 200, 120], fill=0)
        plain = PdfPage(lines=lines_block(HEBREW), rasters=[(50, 100, 495, 300, picture)])
        drawn = PdfPage(lines=lines_block(HEBREW), rasters=[(50, 100, 495, 300, picture)],
                        vector_paths=["0 g 330 280 90 40 re f"])
        doc = heocr.extract(make_pdf([plain, plain, drawn]), tesseract=FAKE)
        region_calls = [c for c in self.calls() if "--psm" in c and c[c.index("--psm") + 1] == "3"]
        self.assertEqual(len(region_calls), 2)  # the first page, and the page drawn over
        self.assertEqual(doc.pages[1].coverage["image_regions_repeated"], 1)
        self.assertNotIn("image_regions_repeated", doc.pages[2].coverage)
        self.assertEqual(doc.pages[2].coverage["image_regions_repeat_differs"], 1)
        self.assertFalse(any("repeated_image_text" in b.flags for b in doc.blocks if b.page == 2))
        for record in doc.pages:  # every region still lands in exactly one count
            c = record.coverage
            self.assertEqual(c["image_regions"], c["image_regions_ocr"] + c["image_regions_small"] + c["image_regions_unread"] + c["image_regions_no_ocr_needed"])
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_different_images_are_each_read(self) -> None:
        from PIL import Image, ImageDraw

        pages = []
        for n in range(2):
            picture = Image.new("L", (400, 240), 255)
            ImageDraw.Draw(picture).rectangle([20 + 40 * n, 20, 200 + 40 * n, 120], fill=0)
            pages.append(PdfPage(lines=lines_block(HEBREW), rasters=[(50, 100, 495, 300, picture)]))
        doc = heocr.extract(make_pdf(pages), tesseract=FAKE)
        self.assertTrue(all("image_regions_repeated" not in p.coverage for p in doc.pages))
        self.assertEqual(sum(p.coverage["image_regions_ocr"] + p.coverage["image_regions_unread"] for p in doc.pages), 2)

    def test_a_small_image_of_text_is_read_and_a_small_logo_is_not(self) -> None:
        # set B pdf_t6_region: a table drawn as an image, 3-9% of the page, sat under the T6 image share
        # and was counted as a logo, never read and never flagged. A small region that holds lines of
        # text is read; one that is a blob is still only counted.
        from PIL import Image, ImageDraw

        table = Image.new("L", (800, 200), 255)
        draw = ImageDraw.Draw(table)
        for y in (20, 80, 140):
            draw.rectangle([20, y, 760, y + 30], fill=40)  # three lines of "text"
        logo = Image.new("L", (300, 300), 255)
        ImageDraw.Draw(logo).ellipse([20, 20, 280, 280], fill=40)  # one blob
        for picture, read in ((table, True), (logo, False)):
            with self.subTest(read=read):
                page = PdfPage(lines=lines_block(HEBREW), rasters=[(50, 400, 300, 75 if read else 100, picture)])
                doc = heocr.extract(make_pdf([page]), tesseract=FAKE)
                c = doc.pages[0].coverage
                self.assertEqual(c["image_regions_ocr"] + c["image_regions_unread"], 1 if read else 0)
                self.assertEqual(c["image_regions_small"], 0 if read else 1)
                self.assertEqual(c.get("image_regions_text_below_figure_share", 0), 1 if read else 0)

    def test_a_regions_text_is_placed_by_its_top_edge(self) -> None:
        # set B pdf_t6_region: a table drawn as an image mid-page was read, but its text followed the
        # whole page's layer text, so every such page scored twice its text in CER. It is placed among
        # the layer's blocks by its top edge, in its column, and flagged as placed.
        from PIL import Image, ImageDraw

        table = Image.new("L", (800, 200), 255)
        draw = ImageDraw.Draw(table)
        for y in (20, 80, 140):
            draw.rectangle([20, y, 760, y + 30], fill=40)
        page = PdfPage(lines=lines_block(HEBREW[:2]) + lines_block(HEBREW[3:], top=300.0), rasters=[(50, 400, 495, 75, table)])
        doc = heocr.extract(make_pdf([page]), tesseract=FAKE)
        kinds = ["region" if "from_image_region" in b.flags else "layer" for b in doc.blocks]
        self.assertEqual(kinds[0], "layer")
        self.assertEqual(kinds[-1], "layer")
        self.assertIn("region", kinds)
        regions = [b for b in doc.blocks if "from_image_region" in b.flags]
        self.assertTrue(all("reading_order_region_placed" in b.flags and "reading_order_region_appended" not in b.flags for b in regions))
        self.assertEqual(doc.pages[0].coverage["image_regions_placed"], 1)

    def test_a_region_below_all_the_text_follows_it(self) -> None:
        page = PdfPage(lines=lines_block(HEBREW), images=[(50, 100, 495, 300)])
        doc = heocr.extract(make_pdf([page]), tesseract=FAKE)
        kinds = ["region" if "from_image_region" in b.flags else "layer" for b in doc.blocks]
        self.assertEqual(kinds[0], "layer")
        self.assertEqual(kinds[-1], "region")

    def test_a_full_page_backgrounds_text_is_placed_by_where_the_text_is(self) -> None:
        # Dev slide pages: a full-slide background image holds a logo strip at its bottom. Placed by the
        # image's box, its text went before the slide's title; it is placed by the box its text covers.
        from PIL import Image, ImageDraw

        background = Image.new("L", (1240, 1754), 255)
        draw = ImageDraw.Draw(background)
        for y in (1580, 1640):
            draw.rectangle([200, y, 1040, y + 30], fill=40)  # the strip's two lines of "text"
        tsv = Path(self.tmp.name) / "strip.tsv"
        tsv.write_text("\n".join([
            "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext",
            "5\t1\t1\t1\t1\t1\t1300\t3160\t600\t60\t95.0\tשלום",
            "5\t1\t1\t1\t1\t2\t500\t3160\t700\t60\t95.0\tעולם",
            "5\t1\t1\t1\t2\t1\t500\t3280\t1400\t60\t95.0\tשורה",
        ]) + "\n", encoding="utf-8")
        page = PdfPage(lines=lines_block(HEBREW), rasters=[(0, 0, 595, 842, background)])
        with mock.patch.dict(os.environ, {"FAKE_TSV": str(tsv)}):
            doc = heocr.extract(make_pdf([page]), tesseract=FAKE)
        kinds = ["region" if "from_image_region" in b.flags else "layer" for b in doc.blocks]
        self.assertIn("region", kinds)
        self.assertEqual(kinds[0], "layer")
        self.assertEqual(kinds[-1], "region")

    def test_a_top_of_page_region_beside_a_narrower_column_comes_first(self) -> None:
        # Dev: a region at the top of the page sits over the left (later, RTL) column only. The right
        # column's first block, below the region, comes earlier in the layer order; placed just before
        # the left column, the region's text followed it. It steps back over blocks that start below it.
        from PIL import Image, ImageDraw

        picture = Image.new("L", (800, 400), 255)
        draw = ImageDraw.Draw(picture)
        for y in (60, 200):
            draw.rectangle([40, y, 760, y + 40], fill=40)
        tsv = Path(self.tmp.name) / "top.tsv"
        tsv.write_text("\n".join([
            "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext",
            "5\t1\t1\t1\t1\t1\t400\t120\t350\t80\t95.0\tשלום",
            "5\t1\t1\t1\t1\t2\t60\t120\t300\t80\t95.0\tעולם",
            "5\t1\t1\t1\t2\t1\t60\t260\t690\t80\t95.0\tשורה",
        ]) + "\n", encoding="utf-8")
        right = lines_block(["המציע יגיש את", "הצעתו עד המועד"], right=545.0, top=500.0)
        left = lines_block(["הקבוע במסמכי", "המכרז ולא יאוחר"], right=250.0, top=500.0)
        page = PdfPage(lines=right + left, rasters=[(50, 700, 200, 100, picture)])
        with mock.patch.dict(os.environ, {"FAKE_TSV": str(tsv)}):
            doc = heocr.extract(make_pdf([page]), tesseract=FAKE)
        kinds = ["region" if "from_image_region" in b.flags else "layer" for b in doc.blocks]
        self.assertGreaterEqual(kinds.count("layer"), 2)
        self.assertEqual(kinds[0], "region")
        self.assertTrue(all("reading_order_region_placed" in b.flags for b in doc.blocks if "from_image_region" in b.flags))

    def test_t6_regions_go_to_region_ocr(self) -> None:
        page = PdfPage(lines=lines_block(HEBREW), images=[(50, 100, 495, 300), (500, 20, 4, 4)])
        doc = heocr.extract(make_pdf([page]), tesseract=FAKE)
        record = doc.pages[0]
        self.assertEqual((record.page_class, record.route), ("T6", "text_layer+ocr_regions"))
        layer = [b for b in doc.blocks if b.source == "text_layer"]
        regions = [b for b in doc.blocks if b.source == "ocr"]
        self.assertEqual([l.text for b in layer for l in b.lines], HEBREW)
        self.assertTrue(regions and all("from_image_region" in b.flags for b in regions))
        top = 842 - 400  # the region's top edge, top-left origin
        self.assertAlmostEqual(regions[0].bbox[1], top + 48.0, delta=0.5)  # crop origin is pixel-aligned
        # The grey test image is ink everywhere, beyond the fake engine's lines: flagged on the block.
        self.assertEqual(doc.unread, [])
        self.assertTrue(all("ocr_short_for_ink" in b.flags for b in regions))
        self.assertGreater(regions[0].ocr["ink_outside_share"], 0.5)
        self.assertEqual(
            {k: record.coverage[k] for k in ("image_regions", "image_regions_ocr", "image_regions_small", "image_regions_unread")},
            {"image_regions": 2, "image_regions_ocr": 1, "image_regions_small": 1, "image_regions_unread": 0},
        )
        self.assertGreater(record.coverage["chars_ocr"], 0)

    def test_ocr_off(self) -> None:
        doc = heocr.extract(make_pdf([PdfPage(images=FULL_PAGE)]), ocr=False, tesseract=FAKE)
        self.assertEqual(doc.unread[0].detail, "class T5; ocr turned off")
        self.assertFalse(doc.to_dict()["options"]["ocr"])
        self.assertEqual(self.calls(), [])

    def test_invalid_settings_are_refused_early(self) -> None:
        with self.assertRaises(ValueError):
            heocr.extract(b"%PDF-1.7", ocr_psm=2)
        with self.assertRaises(ValueError):
            heocr.extract(b"%PDF-1.7", ocr_lang="heb;rm")

    def test_cli_options(self) -> None:
        path = Path(self.tmp.name) / "scan.pdf"
        path.write_bytes(make_pdf([PdfPage(images=FULL_PAGE)]))
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"HEOCR_TESSERACT": ""}), contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main([str(path), "-f", "json", "--no-ocr"]), 0)
        self.assertEqual(json.loads(out.getvalue())["unread"][0]["reason"], "ocr_route_unavailable")


    def test_low_confidence_region_is_reported_not_emitted(self) -> None:
        tsv = Path(self.tmp.name) / "low.tsv"
        tsv.write_text(
            "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
            "5\t1\t1\t1\t1\t1\t10\t10\t20\t20\t12.0\t:\n",
            encoding="utf-8",
        )
        page = PdfPage(lines=lines_block(HEBREW), images=[(50, 100, 495, 300)])
        with mock.patch.dict(os.environ, {"FAKE_TSV": str(tsv)}):
            doc = heocr.extract(make_pdf([page]), tesseract=FAKE)
        self.assertFalse([b for b in doc.blocks if b.source == "ocr"])
        self.assertEqual([u.reason for u in doc.unread], ["image_region_ocr_low_confidence"])


    def test_layer_text_over_a_blank_image_is_not_read_twice(self) -> None:
        # A label from the text layer drawn on a white background image: masked, nothing left to OCR.
        label = lines_block(["תווית בתוך התמונה"], right=500, top=300)
        page = PdfPage(lines=lines_block(HEBREW) + label, images=[(50, 240, 495, 140)], image_gray=0xFF)
        doc = heocr.extract(make_pdf([page]), tesseract=FAKE)
        self.assertEqual(doc.pages[0].page_class, "T6")
        self.assertFalse([b for b in doc.blocks if b.source == "ocr"])
        # Not a loss: counted in coverage, not reported unread.
        self.assertEqual(doc.unread, [])
        self.assertEqual((doc.pages[0].coverage["image_regions_text_in_layer"], doc.pages[0].coverage["image_regions_no_ocr_needed"]), (1, 1))
        self.assertIn("תווית בתוך התמונה", doc.text)
        self.assertFalse([c for c in self.calls() if c and not c[0].startswith("--")])

    def test_blank_image_region_is_not_sent_to_ocr(self) -> None:
        page = PdfPage(lines=lines_block(HEBREW), images=[(50, 100, 495, 300)], image_gray=0xFF)
        doc = heocr.extract(make_pdf([page]), tesseract=FAKE)
        self.assertEqual(doc.unread, [])
        self.assertEqual(doc.pages[0].coverage["image_regions_blank"], 1)
        self.assertEqual(doc.pages[0].coverage["status"], "read")

    def test_render_is_capped_and_the_dpi_recorded(self) -> None:
        with mock.patch("heocr.pdf.pagesize.MAX_RENDER_PIXELS", 2_000_000):
            doc = heocr.extract(make_pdf([PdfPage(images=FULL_PAGE)]), tesseract=FAKE)
        page = doc.pages[0]
        self.assertIn("render_dpi_reduced", page.flags)
        dpi = page.signals["render_dpi"]
        self.assertLess(dpi, 300)
        self.assertAlmostEqual(595 * 842 * (dpi / 72) ** 2, 2_000_000, delta=20_000)
        self.assertEqual(doc.blocks[0].ocr["dpi"], dpi)
        self.assertIn("render_dpi_reduced", doc.blocks[0].flags)
        recognition = [c for c in self.calls() if c and not c[0].startswith("--")][0]
        self.assertEqual(recognition[recognition.index("--dpi") + 1], str(round(dpi)))

    def test_huge_page_does_not_allocate_beyond_the_cap(self) -> None:
        from heocr.pdf.reader import MAX_RENDER_PIXELS, _render

        class Page:  # a stand-in that records the scale it is asked to render at
            def get_size(self):
                return (14400.0, 14400.0)  # 200 inches square, the PDF maximum

            def render(self, scale):
                self.scale = scale
                return self

            def to_pil(self):
                return None

        page = Page()
        _, scale = _render(page)
        self.assertLessEqual((14400 * scale) ** 2, MAX_RENDER_PIXELS * 1.0001)


    def test_small_images_on_t1_are_counted_not_recognized(self) -> None:
        page = PdfPage(lines=lines_block(HEBREW), images=[(500, 780, 40, 40)])
        doc = heocr.extract(make_pdf([page]), tesseract=FAKE)
        record = doc.pages[0]
        self.assertEqual((record.page_class, record.coverage["image_regions"], record.coverage["image_regions_small"]), ("T1", 1, 1))
        self.assertFalse([c for c in self.calls() if c and not c[0].startswith("--")])
        self.assertEqual(record.coverage["status"], "read")

    def test_t2_page_with_a_large_image_gets_region_accounting(self) -> None:
        page = PdfPage(lines=lines_block(HEBREW), stream_order="visual", images=[(50, 100, 495, 300)], image_gray=0xFF)
        doc = heocr.extract(make_pdf([page]), tesseract=FAKE)
        record = doc.pages[0]
        self.assertEqual(record.page_class, "T2")
        self.assertEqual(record.coverage["image_regions"], 1)
        self.assertEqual((record.coverage["image_regions_blank"], doc.unread), (1, []))

    def test_scan_with_ink_beyond_the_ocr_lines_is_flagged(self) -> None:
        doc = heocr.extract(make_pdf([PdfPage(images=FULL_PAGE)]), tesseract=FAKE)  # grey: ink everywhere
        self.assertIn("ocr_short_for_ink", doc.pages[0].flags)
        self.assertEqual(doc.pages[0].coverage["status"], "partial")
        self.assertGreater(doc.pages[0].coverage["ink_outside_ocr_share"], 0.5)
        self.assertIn("ocr_short_for_ink", [u.reason for u in doc.unread])


    def test_region_counts_always_add_up(self) -> None:
        cases = [
            PdfPage(lines=lines_block(HEBREW), images=[(50, 100, 495, 300)], image_gray=0xFF),  # blank
            PdfPage(lines=lines_block(HEBREW) + lines_block(["תווית"], right=500, top=300), images=[(50, 240, 495, 140)], image_gray=0xFF),
            PdfPage(lines=lines_block(HEBREW), images=[(50, 100, 495, 300), (500, 20, 4, 4)]),  # read + small
            PdfPage(lines=lines_block(HEBREW), images=[(50, 100, 495, 300)]),
        ]
        for page in cases:
            for ocr in (True, False):
                with self.subTest(ocr=ocr):
                    c = heocr.extract(make_pdf([page]), tesseract=FAKE, ocr=ocr).pages[0].coverage
                    parts = c["image_regions_ocr"] + c["image_regions_small"] + c["image_regions_unread"] + c["image_regions_no_ocr_needed"]
                    self.assertEqual(parts, c["image_regions"], c)


class InkTest(unittest.TestCase):
    def test_ink_outside_lines(self) -> None:
        from PIL import Image, ImageDraw

        from heocr.ocr.tesseract import OcrLine, OcrResult
        from heocr.pdf.reader import ink_outside, short_for_ink

        image = Image.new("L", (1000, 400), 255)
        draw = ImageDraw.Draw(image)
        draw.rectangle([100, 100, 900, 140], fill=0)  # a line of "text"
        draw.rectangle([100, 250, 900, 330], fill=0)  # ink the OCR did not read
        read = OcrResult([OcrLine("x", [100, 100, 900, 140], [90.0])])
        total, outside = ink_outside(image, [line.bbox for line in read.lines])
        self.assertEqual(total, 801 * 41 + 801 * 81)
        self.assertEqual(outside, 801 * 81)
        self.assertEqual(short_for_ink(image, read)[0], True)
        both = OcrResult([OcrLine("x", [100, 100, 900, 140], [90.0]), OcrLine("y", [100, 250, 900, 330], [90.0])])
        self.assertEqual(short_for_ink(image, both), (False, 0.0))


class MaskTest(unittest.TestCase):
    def test_mask_whitens_layer_boxes_and_ink_is_measured(self) -> None:
        from PIL import Image

        from heocr.pdf.reader import has_ink, mask_layer_text

        crop = Image.new("L", (400, 200), 40)  # dark everywhere
        masked, count = mask_layer_text(crop, (100.0, 100.0), 4.0, [(100, 100, 150, 125), (500, 500, 510, 510)])
        self.assertEqual(count, 1)  # the second box lies outside the crop
        self.assertEqual(masked.getpixel((10, 10)), 255)
        self.assertEqual(masked.getpixel((399, 199)), 40)
        self.assertTrue(has_ink(masked))
        self.assertFalse(has_ink(Image.new("L", (400, 200), 255)))


class TsvTest(unittest.TestCase):
    def test_parse(self) -> None:
        from tests.synth.fake_tesseract import DEFAULT_TSV

        result = parse_tsv(DEFAULT_TSV)
        self.assertEqual([line.text for line in result.lines], ["שלום עולם", "שורה", "פסקה"])
        self.assertEqual(result.lines[0].bbox, [300.0, 200.0, 2100.0, 260.0])
        self.assertEqual(result.words, 4)
        self.assertEqual(result.lines[2].paragraph, ("2", "1"))


class NumbersAndCodesLayerTest(unittest.TestCase):
    """A page under an OCR layer of amounts, dates and codes, decided by its digits (values invented)."""

    setUp = OcrRouteTest.setUp

    def page(self) -> bytes:
        rows = [TextLine("QX-418 62 14.03.2022", 50, 780 - 18 * i, rtl=False) for i in range(6)]
        return make_pdf([PdfPage(lines=rows, invisible=True, images=FULL_PAGE)])

    def test_a_layer_whose_digits_agree_is_kept(self) -> None:
        with mock.patch.dict(os.environ, {"FAKE_LINE": "QX-418 62 14.03.2022"}):
            doc = heocr.extract(self.page(), tesseract=FAKE, ocr_model="heb")
        page = doc.pages[0]
        self.assertEqual(page.page_class, "T1")
        self.assertIn("ocr_layer_kept_by_digits", page.flags)
        self.assertEqual(page.signals["ocr_layer_digit_agreement"], 1.0)

    def test_a_layer_of_bare_numbers_is_checked_by_its_digits_alone(self) -> None:
        # No letters at all, so the letter check has nothing to read: the digits are compared on their own.
        rows = [TextLine("418 62 14.03.2022", 50, 780 - 18 * i, rtl=False) for i in range(6)]
        pdf = make_pdf([PdfPage(lines=rows, invisible=True, images=FULL_PAGE)])
        with mock.patch.dict(os.environ, {"FAKE_LINE": "418 62 14.03.2022"}):
            doc = heocr.extract(pdf, tesseract=FAKE, ocr_model="heb")
        self.assertIn("ocr_layer_kept_by_digits", doc.pages[0].flags)

    def test_a_layer_whose_digits_disagree_is_read_as_foreign(self) -> None:
        with mock.patch.dict(os.environ, {"FAKE_LINE": "AB-905 17 02.11.2021"}):
            doc = heocr.extract(self.page(), tesseract=FAKE, ocr_model="heb")
        page = doc.pages[0]
        self.assertEqual(page.page_class, "T4")
        self.assertIn("foreign_ocr_layer", page.flags)
        self.assertNotIn("text_layer_is_ocr", page.flags)

class TesseractThreadsTest(unittest.TestCase):
    def test_every_call_runs_on_one_thread(self) -> None:
        from unittest import mock

        from heocr.ocr import tesseract

        with mock.patch.dict(os.environ, {"OMP_THREAD_LIMIT": "8", "VECLIB_MAXIMUM_THREADS": "8"}), mock.patch.object(
            tesseract.subprocess, "run"
        ) as run:
            tesseract._run(["tesseract", "--version"], 5.0)
        env = run.call_args.kwargs["env"]
        self.assertEqual((env["OMP_THREAD_LIMIT"], env["VECLIB_MAXIMUM_THREADS"], env["OPENBLAS_NUM_THREADS"]), ("1", "1", "1"))
        self.assertEqual(env.get("PATH"), os.environ.get("PATH"))


if __name__ == "__main__":
    unittest.main()
