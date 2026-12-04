"""Automatic pointed print and suggestions on invented documents."""
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from PIL import Image, ImageDraw

from heocr import extract
from heocr.contract import Page
from heocr.models import PRINT_LINE_READER, ModelError
from heocr.ocr import pointed_probe as probe
from heocr.ocr import routes

from tests.synth.pdf import PdfPage, lines_block, make_pdf


def invented_page(vocalized_lines):
    image = Image.new('L', (740, 860), 248)
    draw = ImageDraw.Draw(image)
    for line in range(17):
        y = 24 + 47 * line
        for column in range(22):
            x = 32 + 29 * column
            draw.rectangle((x, y, x + 17, y + 20), outline=20, width=3)
            if line in vocalized_lines:
                draw.rectangle((x + 6, y + 23, x + 10, y + 26), fill=20)
    return image


def raster(*images):
    out = BytesIO()
    images[0].save(out, 'TIFF', save_all=True, append_images=images[1:])
    return out.getvalue()



def witness(*, wins):
    ordinary = {"confidence": .7, "lexical": .7, "density": .1, "words": 40, "letters": 140, "lines": 8}
    specialist = ordinary | {"confidence": .85 if wins else .1, "density": .6, "lexical": .8 if wins else .1}
    return {"pair": [ordinary, specialist], "strips": [[ordinary, specialist]] * 2}


class PointedTest(TestCase):
    def test_switch_loads_the_installed_pointed_line_reader(self):
        page = invented_page(range(17))
        model = Path("invented-print-reader.onnx")

        def engine(doc):
            return SimpleNamespace(lang=doc._ocr_settings["model"], psm=3)

        def read(doc, *_args, **_kwargs):
            self.assertEqual(doc._ocr_settings["model"], "heocr_pointed")
            self.assertIs(doc._crnn, line_reader.return_value)

        with (patch("heocr.models.resolve") as resolve, patch("heocr.models.locate", return_value=model) as locate,
              patch.object(routes, "_pointed_witness", return_value=witness(wins=True)) as prose,
              patch("heocr.ocr.crnn.CrnnReader") as line_reader,
              patch("heocr.pdf.reader.engine_for", side_effect=engine),
              patch("heocr.pdf.reader._ocr_page_as_found", side_effect=read) as read_page):
            doc = extract(raster(page, page))
        resolve.assert_called_once_with("heocr_pointed")
        locate.assert_called_once_with(PRINT_LINE_READER)
        line_reader.assert_called_once_with(model, PRINT_LINE_READER.sha256)
        self.assertEqual(line_reader.return_value.min_confidence, 0.80)
        self.assertEqual(read_page.call_count, 2)
        self.assertEqual({index for index, _ in prose.call_args.args[2]}, {0, 1})
        self.assertEqual(doc.components[f"line_reader:{PRINT_LINE_READER.name}"], f"sha256:{PRINT_LINE_READER.sha256}")
        route = doc.options["ocr"]["model_route"]
        self.assertEqual(route["domain"], "pointed")
        self.assertTrue(route["automatic"])
        self.assertIn("--no-ocr-pointed", route["message"])
        self.assertIn("ocr_pointed=False", route["message"])
        self.assertNotIn("suggestion", route)
        self.assertEqual(routes.fixed_record(doc, "heocr_pointed"), route)

    def test_disabling_the_line_reader_keeps_the_hint(self):
        page = invented_page(range(17))
        with (patch("heocr.models.resolve"), patch.object(routes, "_pointed_witness", return_value=witness(wins=True)),
              patch("heocr.ocr.crnn.line_reader_for") as line_reader, patch("heocr.pdf.reader._ocr_page_as_found")):
            doc = extract(raster(page, page), ocr_line_reader=False)
        line_reader.assert_not_called()
        self.assertEqual(doc.options["ocr"]["model_route"]["suggestion"]["model"], "pointed")
        self.assertEqual(doc.options["ocr"]["model"], "heocr_modern_measured")

    def test_hint_when_witness_disagrees(self):
        page = invented_page(range(17))
        with (patch("heocr.models.resolve"), patch("heocr.pdf.reader._ocr_page"),
              patch.object(routes, "_pointed_witness", return_value=witness(wins=False)) as prose):
            doc = extract(raster(page, page))
        prose.assert_called_once()
        route = doc.options["ocr"]["model_route"]
        self.assertEqual(route["model"], "heocr_modern_measured")
        self.assertEqual(route["reason"], "pointed_probe_did_not_win")
        self.assertIn("--ocr-model pointed", route["suggestion"]["message"])

    def test_single_page_skips_the_hint_even_with_sustained_marks(self):
        page = invented_page(range(17))
        with patch("heocr.pdf.reader._ocr_page"), patch.object(probe, "sample") as sample:
            doc = extract(raster(page))
        sample.assert_not_called()
        self.assertNotIn("suggestion", doc.options["ocr"]["model_route"])

    def test_five_marked_lines_are_required_for_the_hint(self):
        page = invented_page(range(17))
        source = raster(page, page)
        strip = (.1, .2, .9, .8)
        for marked, hinted in ((4, False), (5, True)):
            with (self.subTest(marked=marked),
                  patch.object(probe, "sample", side_effect=[probe.Sample(6, 2, strip, 2),
                                                             probe.Sample(6, marked - 2, strip, marked - 2)]),
                  patch.object(routes, "_pointed_witness") as prose,
                  patch("heocr.pdf.reader._ocr_page")):
                doc = extract(source)
            prose.assert_not_called()
            self.assertEqual("suggestion" in doc.options["ocr"]["model_route"], hinted)

    def test_missing_print_line_reader_only_hints_with_the_download(self):
        page = invented_page(range(17))
        with (patch("heocr.models.resolve"), patch("heocr.pdf.reader._ocr_page"),
              patch.object(routes, "_pointed_witness", side_effect=ModelError("not installed"))):
            doc = extract(raster(page, page))
        route = doc.options["ocr"]["model_route"]
        self.assertEqual(route["model"], "heocr_modern_measured")
        self.assertEqual(route["unavailable"], PRINT_LINE_READER.name)
        self.assertIn("heocr --download-model heocr_lines_print", route["suggestion"]["message"])

    def test_unpointed_interior_outvotes_two_pointed_ends(self):
        plain, pointed = invented_page([]), invented_page(range(17))
        with patch("heocr.pdf.reader._ocr_page"), patch.object(routes, "_pointed_witness") as prose:
            doc = extract(raster(pointed, *([plain] * 6), pointed))
        prose.assert_not_called()
        route = doc.options["ocr"]["model_route"]
        self.assertEqual(route["model"], "heocr_modern_measured")

    def test_witness_reads_both_strips_with_both_line_readers(self):
        from heocr.contract import Document

        page = invented_page(range(17))
        sample = probe.Sample(9, 8, (.1, .2, .9, .8), 3)
        models = ("heocr_modern_measured", "heocr_pointed")
        doc = Document("0" * 64, 1, "tiff", "", _ocr_settings={"cmd": None, "lang": "heb"})
        default, specialist = object(), object()

        def strip(_doc, engine, reader, _image):
            self.assertIs(reader, default if engine.lang == models[0] else specialist)
            return [("שָׁלוֹם בַּיִת", [90., 92.])]

        with (patch("heocr.ocr.crnn.line_reader_for", side_effect=[specialist, default]),
              patch("heocr.ocr.Tesseract.find", side_effect=[SimpleNamespace(lang=m) for m in models]),
              patch.object(probe, "read_strip", side_effect=strip) as read):
            witness = routes._pointed_witness(doc, lambda _index, **_kw: page.copy(), [(0, sample), (1, sample)], models)
        self.assertEqual(read.call_count, 4)
        self.assertEqual(len(witness["strips"]), 2)
        self.assertEqual([r["confidence"] for r in witness["pair"]], [.91, .91])

    def test_witness_rejects_lost_lines_on_either_strip(self):
        reading = witness(wins=True)
        first, second = reading["strips"][0]
        reading["strips"][0] = [first, second | {"lines": 7}]
        evidence = {"marks": {probe.EDGE: {"checked": 18, "marked": 10}}, "witness": {probe.EDGE: reading}}
        self.assertFalse(probe.choose(evidence, probe.POLICY))

    def test_hint_when_pointed_model_is_unavailable(self):
        page = invented_page(range(17))
        with (patch("heocr.models.resolve", side_effect=ModelError("missing")),
              patch("heocr.pdf.reader._ocr_page"), patch.object(routes, "_pointed_witness") as prose):
            doc = extract(raster(page, page))
        prose.assert_not_called()
        route = doc.options["ocr"]["model_route"]
        self.assertEqual(route["model"], "heocr_modern_measured")
        self.assertEqual(route["unavailable"], "heocr_pointed")
        self.assertEqual(route["suggestion"]["model"], "pointed")

    def test_witness_waits_until_marks_pass(self):
        for marks in ([], [5]):
            page = invented_page(marks)
            with (self.subTest(marks=marks), patch("heocr.models.resolve") as resolve,
                  patch("heocr.pdf.reader._ocr_page"), patch.object(routes, "_pointed_witness") as prose):
                doc = extract(raster(page, page))
            resolve.assert_not_called()
            prose.assert_not_called()
            self.assertNotIn("suggestion", doc.options["ocr"]["model_route"])

    def test_mixed_book_stays_with_the_default(self):
        ordinary = invented_page([])
        marked = invented_page(range(17))
        comparison = witness(wins=True)
        first, second = comparison["strips"]
        comparison["strips"] = [first, [second[0], second[1] | {"density": .1}]]
        with (patch("heocr.models.resolve"), patch("heocr.pdf.reader._ocr_page"),
              patch.object(routes, "_pointed_witness", return_value=comparison)):
            doc = extract(raster(ordinary, marked, ordinary))
        self.assertEqual(doc.options["ocr"]["model"], "heocr_modern_measured")
        self.assertNotIn("automatic", doc.options["ocr"]["model_route"])

    def test_off_and_explicit_readers_skip_marks_and_witness(self):
        page = invented_page(range(17))
        source = raster(page, page)
        for options in ({"ocr_pointed": False}, {"ocr_model": "old-print"}, {"ocr_model": "modern-documents"},
                        {"ocr_model": "heocr_modern_measured"}, {"ocr_line_reader": True},
                        {"crnn_model": "invented.onnx", "crnn_sha256": "0" * 64}):
            with (self.subTest(options=options), patch("heocr.pdf.reader._ocr_page"),
                  patch("heocr.ocr.crnn.CrnnReader") as crnn, patch.object(probe, "sample") as sample,
                  patch.object(routes, "_pointed_witness") as prose):
                doc = extract(source, **options)
                if "crnn_model" in options:
                    crnn.assert_called_once()
                    self.assertIs(doc._crnn, crnn.return_value)
            sample.assert_not_called()
            prose.assert_not_called()
            self.assertNotIn("suggestion", doc.options["ocr"]["model_route"])
            self.assertNotIn("automatic", doc.options["ocr"]["model_route"])

    def test_pdf_with_text_layer_skips_both_checks(self):
        pdf = make_pdf([PdfPage(lines=lines_block(["בגינה צומחים פרחים", "החלון פונה מערבה"]))])
        with patch.object(probe, "sample") as sample, patch.object(routes, "_pointed_witness") as prose:
            doc = extract(pdf)
        sample.assert_not_called()
        prose.assert_not_called()
        self.assertEqual(doc.text, extract(pdf, ocr_pointed=False).text)
        self.assertIn("בגינה צומחים פרחים", doc.text)

    def test_image_only_pdf_uses_same_rule(self):
        source = BytesIO()
        page = invented_page(range(17))
        page.save(source, "PDF", save_all=True, append_images=[page], resolution=300)

        def read_page(doc, index, *_):
            self.assertEqual(doc._ocr_settings["model"], "heocr_pointed")
            doc.pages.append(Page(index, 175, 205, "T5", "ocr", {}, {}, []))

        def compare(_doc, render, windows, _models):
            for index, _ in windows:
                with render(index, detail=True) as image:
                    self.assertLessEqual(max(abs(a - b) for a, b in zip(image.size, page.size)), 1)
            return witness(wins=True)

        with (patch("heocr.models.resolve"), patch.object(routes, "_pointed_witness", side_effect=compare),
              patch("heocr.pdf.reader._read_page", side_effect=read_page)):
            doc = extract(source.getvalue(), repairs=False, check_numbers=False)
        self.assertTrue(doc.options["ocr"]["model_route"]["automatic"])

    def test_many_pages_sample_the_beginning_middle_and_end(self):
        self.assertEqual(probe.page_indexes(10), (0, 5, 9))
