"""Local synthetic pictures and PDFs. No recognition engine or system fonts."""

import hashlib
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pypdfium2 as pdfium

import heocr
from heocr.cli import main
from heocr.contract import Block, Cell, Document, Line, Page
from heocr.pdf.frame import frame_of
from heocr.pdf.searchable import searchable_pdf
from tests.synth.layout_export import raster
from tests.synth.pdf import PdfPage, lines_block, make_pdf


def record(data, text, rotation=0):
    width, height = (842, 595) if rotation in (90, 270) else (595, 842)
    line = Line(text, [30, 40, 320, 60])
    block = Block("text", text, page=0, bbox=line.bbox, lines=[line], source="ocr")
    return Document(hashlib.sha256(data).hexdigest(), len(data), "pdf", "synthetic", 1,
                    [Page(0, width, height, "T4", "ocr")], [block])


class SearchablePdfTest(unittest.TestCase):
    def test_invisible_logical_text_and_search_position(self):
        for rotation in (0, 90, 180, 270):
            with self.subTest(rotation=rotation):
                data = make_pdf([PdfPage(lines=lines_block(["ישן"]), invisible=True, rotate=rotation,
                                         images=[(0, 0, 595, 842)], links=[((10, 10, 30, 30), (40, 50))])],
                                producer="Local example")
                doc = record(data, "שלום 123 ABC סוף", rotation)
                out = searchable_pdf(doc, data)
                self.assertTrue(out.startswith(data))
                with closing(pdfium.PdfDocument(data)) as old, closing(pdfium.PdfDocument(out)) as pdf:
                    self.assertEqual(old.get_metadata_dict(), pdf.get_metadata_dict())
                    before, page = old[0], pdf[0]
                    self.assertEqual(page.get_rotation(), rotation)
                    self.assertEqual(page.get_bbox(), before.get_bbox())
                    self.assertEqual(pdfium.raw.FPDFPage_GetAnnotCount(page), 1)
                    self.assertEqual(page.render().to_pil().tobytes(), before.render().to_pil().tobytes())
                    text = page.get_textpage()
                    self.assertEqual(text.get_text_range(), doc.blocks[0].text)
                    with closing(text.search("שלום")) as search:
                        index, count = search.get_next()
                        self.assertEqual(count, 4)
                        x, y, r, b = frame_of(page).box(*text.get_charbox(index, loose=True))
                        self.assertTrue(30 <= (x + r) / 2 <= 320)
                        self.assertAlmostEqual((y + b) / 2, 50, delta=1)
                        self.assertLess(b - y, 16)  # adjacent lines must leave a selection gap
                self.assertEqual(heocr.extract(out, ocr=False).text, doc.text)

    def test_select_pointed_lines_dates_and_brackets(self):
        data = make_pdf([PdfPage(images=[(0, 0, 595, 842)])])
        for line, query in [
            ("ישיבה (יום שני) בשעה 12:45.", "12:45"),
            ("נפגשים ב־12.5.2026.", "12.5.2026"),
            ("מֶלֶךְ, שִׁיר וְשָׁלוֹם.", "מֶלֶךְ"),
            ("הוּא נָסַע לַמֶּלֶךְ הַגָּדוֹל", "לַמֶּלֶךְ"),
        ]:
            with self.subTest(line=line):
                doc = record(data, line)
                out = searchable_pdf(doc, data)
                with closing(pdfium.PdfDocument(out)) as pdf:
                    page = pdf[0]
                    text = page.get_textpage()
                    selected = text.get_text_bounded(30, 782, 320, 802)
                    self.assertEqual("".join(selected.split()), "".join(line.split()))
                    with closing(text.search(query)) as search:
                        self.assertIsNotNone(search.get_next())
                self.assertEqual(heocr.extract(out, ocr=False).text, doc.text)

    def test_table_with_full_width_title_and_multiline_cells(self):
        data = make_pdf([PdfPage(images=[(0, 0, 595, 842)])])
        doc = record(data, "טבלה")
        doc.blocks = [Block("table", page=0, bbox=[50, 50, 450, 200], source="ocr",
                            cells=[[Cell("תחזית")], [Cell("יום"), Cell("טמפרטורה\nממוצעת")],
                                   [Cell("שני"), Cell("21")]])]
        out = searchable_pdf(doc, data)
        back = heocr.extract(out, ocr=False)
        self.assertEqual(back.text, doc.text)
        self.assertEqual([len(row) for row in back.blocks[0].cells], [1, 2, 2])

    def test_reject_inconsistent_or_oversize_cell_grid(self):
        from heocr.pdf.search_read import _blocks

        line = Line("ערך", [1, 2, 3, 4])
        for location in ("0,0,2,3", "1,0,3,2", "1,0,2,1000000", "1,2,2,2"):
            with self.subTest(location=location), self.assertRaises(ValueError):
                list(_blocks([(("0", "body", "0"), cell, line)
                              for cell in ("0,0,2,2", location)], 0))

    def test_picture_and_cli(self):
        doc, data = raster()
        doc.blocks[0].text = doc.blocks[0].lines[0].text = "שָׁלוֹם עולם"
        doc.blocks[0].source = "ocr"
        doc.blocks[0].ocr = {"status": "unverified"}
        original = doc.to_json(), doc.text, doc.markdown, doc.to_docx()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "copy.pdf"
            source = Path(directory) / "page.png"
            source.write_bytes(data)
            with patch("heocr.cli.extract", return_value=doc):
                self.assertEqual(main([str(source), "-o", str(path)]), 0)
            self.assertEqual(heocr.extract(path, ocr=False).text, doc.text)
            self.assertEqual(source.read_bytes(), data)
        self.assertEqual(original, (doc.to_json(), doc.text, doc.markdown, doc.to_docx()))

    def test_keep_usable_pdf_and_protect_input(self):
        data = make_pdf([PdfPage(lines=lines_block(["זהו משפט מקורי שחייב להישאר כפי שהוא נכתב"]))])
        doc = heocr.extract(data, ocr=False)
        self.assertEqual(searchable_pdf(doc, data), data)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.pdf"
            source.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "overwrite"):
                heocr.write_searchable_pdf(doc, source, source)
            with self.assertRaisesRegex(ValueError, "match"):
                heocr.write_searchable_pdf(doc, data + b" ", source.with_name("other.pdf"))
            self.assertEqual(source.read_bytes(), data)

    def test_refuse_security_restrictions_before_saving(self):
        data = make_pdf([PdfPage()])
        doc = record(data, "עמוד")
        for api, value, message in (("FPDF_GetSignatureCount", 1, "signed"),
                                    ("FPDF_GetSecurityHandlerRevision", 2, "encrypted"),
                                    ("FPDF_GetDocPermissions", 0, "restricted")):
            with self.subTest(api=api), patch.object(pdfium.raw, api, return_value=value):
                with self.assertRaisesRegex(ValueError, message):
                    searchable_pdf(doc, data)

    def test_exact_pointed_search_and_line_order(self):
        data = make_pdf([PdfPage(images=[(0, 0, 595, 842)])])
        doc = record(data, "שִׁיר בְּנֵי הָעִיר")
        block = doc.blocks[0]
        block.lines.append(Line("כיתה 23", [30, 80, 320, 100]))
        block.text += "\nכיתה 23"
        block.bbox = [30, 40, 320, 100]
        out = searchable_pdf(doc, data)
        with closing(pdfium.PdfDocument(out)) as pdf:
            page = pdf[0]
            text = page.get_textpage()
            for word in ("שִׁיר", "בְּנֵי", "23"):
                with closing(text.search(word)) as search:
                    self.assertIsNotNone(search.get_next())
        back = heocr.extract(out, ocr=False)
        self.assertEqual(back.text, doc.text)
        self.assertEqual(heocr.validate(back.to_dict()), [])
        self.assertEqual(searchable_pdf(back, out), out)

    def test_known_word_position_and_kept_native_page(self):
        data = make_pdf([PdfPage(lines=lines_block(["מקור"])), PdfPage(images=[(0, 0, 595, 842)])])
        doc = record(data, "סעיף 123")
        doc.pages[0].index = doc.blocks[0].page = 1
        doc.pages.insert(0, Page(0, 595, 842, "T1", "text_layer"))
        doc.blocks[0].lines[0].number_boxes = [
            {"text": "123", "start": 5, "end": 8, "bbox": [31, 42, 68, 59]}
        ]
        out = searchable_pdf(doc, data)
        with closing(pdfium.PdfDocument(out)) as pdf, closing(pdfium.PdfDocument(data)) as original:
            old, kept, page = original[0], pdf[0], pdf[1]
            self.assertEqual(old.get_textpage().get_text_range(), kept.get_textpage().get_text_range())
            text = page.get_textpage()
            with closing(text.search("123")) as search:
                i, n = search.get_next()
                for j in range(i, i + n):
                    x, _, r, _ = text.get_charbox(j, loose=True)
                    self.assertTrue(31 <= (x + r) / 2 <= 68)
        self.assertIn("סעיף 123", heocr.extract(out, ocr=False).text)

    def test_partial_record_is_refused(self):
        data = make_pdf([PdfPage(), PdfPage()])
        with self.assertRaisesRegex(ValueError, "complete record"):
            searchable_pdf(record(data, "חלקי"), data)

    def test_page_size_correction_scales_the_selection_height_too(self):
        from tests.test_page_sizes import SHEET, page_at

        data = make_pdf([page_at(10)])
        doc = record(data, "גובה השורה")
        doc.pages[0].width, doc.pages[0].height = (pixels * 72 / 200 for pixels in SHEET)
        out = searchable_pdf(doc, data)
        back = heocr.extract(out, ocr=False)
        self.assertIn("page_size_corrected", back.pages[0].flags)
        self.assertEqual(back.text, doc.text)
        for actual, expected in zip(back.blocks[0].lines[0].bbox, doc.blocks[0].lines[0].bbox):
            self.assertAlmostEqual(actual, expected, delta=.2)
