"""Exercise the structure through PDFium's reader, independently of the writer."""

import ctypes
from contextlib import closing, redirect_stderr
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pypdfium2 as pdfium
import pypdfium2.raw as raw

import heocr
from heocr.cli import main
from heocr.contract import Block, Cell, Page
from heocr.pdf.search_tags import check_picture
from heocr.pdf.searchable import searchable_pdf
from tests.synth.layout_export import raster
from tests.synth.pdf import PdfPage, make_pdf
from tests.test_searchable_pdf import record


def read(fn, element):
    size = fn(element, None, 0)
    if not size:
        return ""
    text = ctypes.create_string_buffer(size)
    fn(element, text, size)
    return text.raw.decode("utf-16-le").rstrip("\0")


def structure(page):
    def descend(element):
        role = read(raw.FPDF_StructElement_GetType, element)
        yield role, raw.FPDF_StructElement_GetMarkedContentID(element), read(raw.FPDF_StructElement_GetActualText, element)
        for index in range(raw.FPDF_StructElement_CountChildren(element)):
            child = raw.FPDF_StructElement_GetChildAtIndex(element, index)
            if child:
                yield from descend(child)

    root = raw.FPDF_StructTree_GetForPage(page)
    if not root:
        return []
    try:
        return list(descend(raw.FPDF_StructTree_GetChildAtIndex(root, 0)))
    finally:
        raw.FPDF_StructTree_Close(root)


def scan(**kwargs):
    return PdfPage(images=[(0, 0, 595, 842)], **kwargs)


class TaggedSearchTest(unittest.TestCase):
    def test_rotation_pixels_default_and_search(self):
        for angle in (0, 90, 180, 270):
            with self.subTest(angle=angle):
                data = make_pdf([scan(rotate=angle)])
                doc = record(data, "שָׁלוֹם A-12 עכשיו", angle)
                tagged = searchable_pdf(doc, data, tagged=True)
                with closing(pdfium.PdfDocument(tagged)) as pdf, closing(pdfium.PdfDocument(data)) as old:
                    page = pdf[0]
                    self.assertEqual(page.render().to_pil().tobytes(), old[0].render().to_pil().tobytes())
                    self.assertEqual(structure(page)[-1], ("Span", 0, doc.blocks[0].text))
                    for opts in ({}, {"tagged": False}):
                        with closing(pdfium.PdfDocument(searchable_pdf(doc, data, **opts))) as ordinary:
                            self.assertEqual(structure(ordinary[0]), [])
                            self.assertEqual(ordinary[0].get_textpage().get_text_range(), page.get_textpage().get_text_range())
                self.assertEqual(heocr.extract(tagged, ocr=False).text, doc.text)

    def test_order_languages_title_and_page_local_ids(self):
        data = make_pdf([scan(), scan()])
        doc = record(data, "הדרך לגן")
        doc.pages.append(Page(1, 595, 842, "T4", "ocr"))
        doc.page_count = 2
        doc.blocks[0].kind, doc.blocks[0].level = "heading", 1
        doc.blocks.extend([
            Block("text", "ימין", page=0, bbox=[310, 90, 500, 120]),
            Block("text", "Left", page=0, bbox=[10, 90, 160, 120]),
            Block("list_item", "א. ראשית", page=1, bbox=[30, 20, 160, 40]),
            Block("list_item", "ב. שנית", page=1, bbox=[30, 60, 160, 80]),
            Block("text", "הערה", role="footnote", page=1, bbox=[30, 650, 160, 680]),
        ])
        doc._ocr_settings = {"lang": "heb+eng"}
        title = "בית & גן <אביב>"
        with patch.object(pdfium.PdfDocument, "get_metadata_value", return_value=title):
            out = searchable_pdf(doc, data, tagged=True)
        with closing(pdfium.PdfDocument(out)) as pdf:
            self.assertEqual(pdf.get_metadata_value("Title"), title)
            self.assertIn(b"&amp;", out)
            self.assertIn(b"/Lang(he)", out)
            self.assertIn(b"/Lang(en)", out)
            self.assertIn(b"/WritingMode/RlTb", out)
            self.assertIn(b"/WritingMode/LrTb", out)
            first, second = structure(pdf[0]), structure(pdf[1])
            self.assertEqual([r for r, _, _ in first], ["Document", "H1", "Span", "P", "Span", "P", "Span"])
            self.assertEqual([t for r, _, t in first if r == "Span"], ["הדרך לגן", "ימין", "Left"])
            self.assertEqual([r for r, _, _ in second],
                             ["Document", "L", "LI", "LBody", "Span", "LI", "LBody", "Span", "Note", "Span"])
            self.assertEqual([i for r, i, _ in second if r == "Span"], [0, 1, 2])

    def test_table_headers_only_when_known_and_no_invented_description(self):
        data = make_pdf([scan()])
        doc = record(data, "דוגמה")
        table = Block("table", page=0, bbox=[35, 150, 550, 350], direction="rtl",
                      cells=[[Cell("מלאי", colspan=2)], [Cell("עפרון"), Cell("17")]])
        doc.blocks = [table, Block("figure", page=0, bbox=[35, 400, 120, 450])]
        for known in (None, 1):
            table.header_rows = known
            out = searchable_pdf(doc, data, tagged=True)
            with closing(pdfium.PdfDocument(out)) as pdf:
                nodes = structure(pdf[0])
                self.assertEqual([r for r, _, _ in nodes],
                                 ["Document", "Table", "TR", "TH" if known else "TD", "Span", "TR",
                                  "TD", "Span", "TD", "Span", "Figure"])
                self.assertEqual([t for r, _, t in nodes if r == "Span"], ["מלאי", "עפרון", "17"])
                self.assertEqual(b"/Scope/Column" in out, bool(known))
                self.assertIn(b"/ColSpan 2", out)
                self.assertNotIn(b"/Alt", out)

    def test_positioned_words_do_not_run_together_in_a_paragraph(self):
        data = make_pdf([scan()])
        doc = record(data, "מסלול קצר")
        doc.blocks[0].lines[0]._form_grid_words = [("מסלול", [60, 0, 120, 30]), ("קצר", [0, 0, 45, 30])]
        with closing(pdfium.PdfDocument(searchable_pdf(doc, data, tagged=True))) as pdf:
            runs = [text for role, _, text in structure(pdf[0]) if role == "Span"]
            self.assertEqual(runs, ["מסלול ", "קצר"])

    def test_image_and_command_line(self):
        doc, data = raster()
        with tempfile.TemporaryDirectory() as tmp:
            source, out = Path(tmp, "scan.png"), Path(tmp, "copy.pdf")
            source.write_bytes(data)
            with patch("heocr.cli.extract", return_value=doc), redirect_stderr(StringIO()):
                self.assertEqual(main([str(source), "--tagged-pdf", "-o", str(out)]), 0)
                with self.assertRaises(SystemExit):
                    main([str(source), "--tagged-pdf"])
            with closing(pdfium.PdfDocument(out)) as pdf:
                self.assertEqual(structure(pdf[0])[-1], ("Span", 0, "ראשון שני"))
            self.assertEqual(source.read_bytes(), data)

    def test_refuse_unsupported_inputs_before_overwrite(self):
        data = make_pdf([scan()])
        doc = record(data, "מכתב")
        copy = searchable_pdf(doc, data, tagged=True)
        with self.assertRaisesRegex(ValueError, "existing tags"):
            searchable_pdf(record(copy, "מכתב"), copy, tagged=True)
        doc.pages[0].route = "native"
        with self.assertRaisesRegex(ValueError, "every page"):
            searchable_pdf(doc, data, tagged=True)
        with self.assertRaisesRegex(ValueError, "frame"):
            check_picture(data, make_pdf([scan(rotate=90)]))
        annotated = make_pdf([scan(links=[((10, 10, 30, 30), (40, 50))])])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp, "out.pdf")
            out.write_bytes(b"existing")
            with self.assertRaisesRegex(ValueError, "annotations"):
                heocr.write_searchable_pdf(record(annotated, "שלום"), annotated, out, tagged=True)
            self.assertEqual(out.read_bytes(), b"existing")
