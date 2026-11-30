import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import heocr
from heocr.cli import main
from tests.synth.pdf import PdfPage, TextLine, make_pdf


class PdfTextLossTest(unittest.TestCase):
    def test_latin_presentation_ligatures_expand_in_text_layer(self) -> None:
        page = PdfPage(
            lines=[TextLine("oﬀ ﬁle ﬂow aﬀair aﬄict ﬅart ﬆart", 50, 700, rtl=False),
                   TextLine("aﬃnity o§ce", 50, 680, rtl=False)],
            remap={"§": "ffi"},
        )
        doc = heocr.extract(make_pdf([page]), ocr=False)
        self.assertEqual(doc.text.splitlines(), ["off file flow affair afflict ſtart start", "affinity office"])
        self.assertEqual(doc.pages[0].coverage["chars_total"], doc.pages[0].coverage["chars_read"])
        self.assertEqual(doc.unread, [])

    def test_glyph_with_no_unicode_reports_loss_to_cli_and_record(self) -> None:
        page = PdfPage(lines=[TextLine("A§B blank", 50, 700, rtl=False)], unmapped={"§"})
        record, stderr = self._run_cli([page])
        self.assertEqual(record["blocks"][0]["text"], "A\ufffdB blank")
        self.assertEqual(record["pages"][0]["signals"]["text_layer_unmapped_glyphs"], 1)
        self.assertEqual(record["pages"][0]["coverage"]["status"], "partial")
        self.assertFalse(record["pages"][0]["coverage"]["selection_safe"])
        self.assertEqual(record["unread"][0]["reason"], "text_layer_unmapped_glyphs")
        self.assertIn("page 1: text_layer_unmapped_glyphs", stderr)

    def test_position_only_gaps_use_the_same_geometry_in_both_directions(self) -> None:
        glyphs = []
        for words, y in [(("quiet", "lake", "walk"), 700), (("רפס", "חותפ", "ןאכ"), 680)]:
            x = 50
            for word in words:
                for ch in word:
                    glyphs.append((ch, x, y))
                    x += 6
                x += 1.4  # narrower than the fixed word threshold at this glyph height
        page = PdfPage(glyphs=glyphs, lines=[TextLine("first second", 50, 660, rtl=False)])
        doc = heocr.extract(make_pdf([page]), ocr=False)
        lines = [line.text for block in doc.blocks for line in block.lines]
        self.assertEqual(lines, ["quiet lake walk", "כאן פתוח ספר", "first second"])

    def test_blank_pdf_pages_warn_and_are_listed_even_after_a_text_page(self) -> None:
        good = PdfPage(lines=[TextLine("A made up sentence.", 50, 700, rtl=False)])
        image_only = PdfPage(images=[(0, 0, 595, 842)])
        record, stderr = self._run_cli([good, PdfPage(), PdfPage(), image_only])
        self.assertEqual(record["blocks"][0]["text"], "A made up sentence.")
        self.assertNotIn("pdf_page_no_text", record["pages"][0]["flags"])
        self.assertIn("pdf_pages_without_text", record["flags"])
        for index in (1, 2):
            self.assertIn("pdf_page_no_text", record["pages"][index]["flags"])
            self.assertIn(f"page {index + 1}: pdf_page_no_text", stderr)
        self.assertIn("pdf_page_no_text", record["pages"][3]["flags"])
        self.assertIn("page 4: ocr_route_unavailable", stderr)
        self.assertEqual(
            [(item["page"], item["reason"]) for item in record["unread"]],
            [(1, "pdf_page_no_text"), (2, "pdf_page_no_text"), (3, "ocr_route_unavailable")],
        )

    def _run_cli(self, pages: list[PdfPage]) -> tuple[dict, str]:
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stderr(io.StringIO()) as err:
            source, output = Path(root) / "fixture.pdf", Path(root) / "record.json"
            source.write_bytes(make_pdf(pages))
            self.assertEqual(main([str(source), "--no-ocr", "-o", str(output)]), 0)
            return json.loads(output.read_text(encoding="utf-8")), err.getvalue()
