"""Opt-in checks against real external programs: LibreOffice and Tesseract.

LibreOffice renders a synthetic DOCX with real fonts. Its PDF must read back exactly, and so must a
scan of that PDF through Tesseract. CI does not run these (no external programs in CI). Run them
locally with ``HEOCR_TEST_SOFFICE=1 HEOCR_TEST_TESSERACT=1 python -m unittest tests.test_external_producer``.
The tests that read scanned tables expect tessdata_best's ``heb`` (docs/guide.md) and skip with another one.
"""

import functools
import hashlib
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import heocr
from heocr import models
from heocr.ocr import ordernet
from tests import ORDER_MODEL, PACKAGED_DIR
from tests.synth.docx import Docx, para, table

LINES = [
    "המציע יגיש את הצעתו עד המועד הקבוע",
    'סעיף 3.1 לחוק המכרזים, התשנ"ב-1992',
    'סכום ההצעה 8,500,000 ₪ כולל מע"מ',
    "מיום 15.7.2020 ועד ליום 31.12.2025",
    "נתונים נוספים ניתנים לעיון",
]

# heb.traineddata of github.com/tesseract-ocr/tessdata_best
TESSDATA_BEST_HEB = "dbaa827aea6bc21215638447f17783a1004987c2d0bf5573d111fee397abdae5"


def needs_tessdata_best_heb(test):
    """Skip when Tesseract's ``heb`` is another model: tessdata_fast's reads ראשון as ראשוו and turns the grey page on its side."""
    @functools.wraps(test)
    def checked(self):
        from heocr.ocr.tesseract import Tesseract

        model = Path(Tesseract.find(lang="heb").tessdata) / "heb.traineddata"
        found = hashlib.sha256(model.read_bytes()).hexdigest()
        if found != TESSDATA_BEST_HEB:
            self.skipTest(f"needs tessdata_best's heb (docs/guide.md); this one is sha256 {found[:12]}, {model.stat().st_size} bytes")
        test(self)
    return checked


@unittest.skipUnless(os.environ.get("HEOCR_TEST_SOFFICE") and shutil.which("soffice"), "opt-in; needs LibreOffice")
class LibreOfficePdfTest(unittest.TestCase):
    def test_libreoffice_brackets_are_restored(self) -> None:
        bracketed = ["סעיף (א) קובע את התנאים", "המציע (להלן: הספק) יגיש", "על פי ההוראות (ראו נספח ב)"]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "brackets.docx"
            source.write_bytes(Docx(body=[para(t) for t in bracketed]).build())
            subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", tmp, str(source)], check=True, capture_output=True, timeout=180)
            doc = heocr.extract(Path(tmp) / "brackets.pdf", ocr=False)
        self.assertEqual([line.text for b in doc.blocks for line in b.lines], bracketed)

    def test_libreoffice_pdf_is_t1_and_exact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "synth.docx"
            source.write_bytes(Docx(body=[para(t) for t in LINES]).build())
            subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", tmp, str(source)], check=True, capture_output=True, timeout=180)
            doc = heocr.extract(Path(tmp) / "synth.pdf")
        self.assertEqual(doc.pages[0].page_class, "T1", doc.pages[0].signals)
        self.assertEqual([line.text for b in doc.blocks for line in b.lines], LINES)


@unittest.skipUnless(os.environ.get("HEOCR_TEST_SOFFICE") and shutil.which("soffice"), "opt-in; needs LibreOffice")
class ConverterTest(unittest.TestCase):
    """D4a against the real LibreOffice: DOC, RTF and ODT made from a synthetic DOCX, read back."""

    FOOT = '<w:r><w:rPr><w:rStyle w:val="FootnoteReference"/></w:rPr><w:footnoteReference w:id="1"/></w:r>'

    def made_as(self, docx: bytes, fmt: str, tmp: str) -> bytes:
        source = Path(tmp) / "source.docx"
        source.write_bytes(docx)
        subprocess.run(["soffice", "--headless", "--convert-to", fmt, "--outdir", tmp, str(source)], check=True, capture_output=True, timeout=180)
        return (Path(tmp) / f"source.{fmt}").read_bytes()

    def test_doc_keeps_its_footnotes(self) -> None:
        # Eval: LibreOffice's text export drops footnotes. Through DOCX they survive.
        docx = Docx(body=[para("ראו את ההערה", self.FOOT, " בסוף")], footnotes={1: "הערת שוליים"}).build()
        with tempfile.TemporaryDirectory() as tmp:
            doc = heocr.extract(self.made_as(docx, "doc", tmp))
        self.assertEqual(doc.format, "doc")
        body = [b for b in doc.blocks if b.role == "body"]
        self.assertEqual(body[0].text, "ראו את ההערה בסוף")
        self.assertEqual(body[0].note_refs[0]["kind"], "footnote")
        self.assertIn("הערת שוליים", [b.text.strip() for b in doc.blocks if b.role == "footnote"])
        self.assertTrue(doc.components["libreoffice"].startswith("LibreOffice"))

    def test_a_body_ending_with_a_table_does_not_hang(self) -> None:
        # Eval: the text export hangs on this. The DOCX conversion must finish.
        docx = Docx(body=[para("לפני הטבלה"), table([["שם", "סכום"], ["ספק א", "100"]], borders=True)]).build()
        with tempfile.TemporaryDirectory() as tmp:
            body = self.made_as(docx, "doc", tmp)
        doc = heocr.extract(body, convert_timeout=120)
        self.assertEqual(doc.unread, [])
        (found,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual([[c.text for c in row] for row in found.cells], [["שם", "סכום"], ["ספק א", "100"]])

    def test_rtf_and_odt(self) -> None:
        docx = Docx(body=[para(t) for t in LINES]).build()
        for fmt in ("rtf", "odt"):
            with self.subTest(fmt), tempfile.TemporaryDirectory() as tmp:
                doc = heocr.extract(self.made_as(docx, fmt, tmp))
                self.assertEqual(doc.format, fmt)
                self.assertEqual([b.text for b in doc.blocks if b.role == "body"], LINES)

    def made_from(self, body: bytes, source_ext: str, fmt: str, tmp: str) -> bytes:
        source = Path(tmp) / f"source.{source_ext}"
        source.write_bytes(body)
        subprocess.run(["soffice", f"-env:UserInstallation=file://{tmp}/profile", "--headless", "--convert-to", fmt, "--outdir", tmp, str(source)], check=True, capture_output=True, timeout=180)
        return (Path(tmp) / f"source.{fmt}").read_bytes()

    def test_ods_xls_odp_and_ppt(self) -> None:
        # D4h: made by LibreOffice from synthetic XLSX and PPTX, converted back, and read by our readers.
        from tests.synth.pptx import Deck, Slide, shape
        from tests.synth.pptx import para as slide_para
        from tests.synth.xlsx import Sheet, Workbook, c, row

        book = Workbook(sheets=[Sheet("נתונים", rows=[row(1, [c("A1", inline="שם"), c("B1", inline="כמות")]), row(2, [c("A2", inline="עט"), c("B2", 5)])])]).build()
        deck = Deck(rtl=True, slides=[Slide([shape([slide_para("כותרת המצגת")], (50, 30, 600, 50), ph="title"), shape([slide_para("נקודה ראשונה")], (50, 120, 600, 60))], notes=[slide_para("הערת דובר")])]).build()
        for fmt, body, source_ext in (("ods", book, "xlsx"), ("xls", book, "xlsx"), ("odp", deck, "pptx"), ("ppt", deck, "pptx")):
            with self.subTest(fmt), tempfile.TemporaryDirectory() as tmp:
                doc = heocr.extract(self.made_from(body, source_ext, fmt, tmp))
                self.assertEqual(doc.format, fmt)
                self.assertEqual(doc.unread, [])
                if source_ext == "xlsx":
                    (table,) = [b for b in doc.blocks if b.kind == "table"]
                    self.assertEqual([[x.text for x in r] for r in table.cells], [["שם", "כמות"], ["עט", "5"]])
                    self.assertEqual(table.source, "converted_xlsx")
                else:
                    self.assertEqual([b.text for b in doc.blocks if b.role == "body"], ["כותרת המצגת", "נקודה ראשונה"])
                    self.assertEqual([b.text for b in doc.blocks if b.role == "notes"], ["הערת דובר"])


@unittest.skipUnless(
    os.environ.get("HEOCR_TEST_TESSERACT") and shutil.which("tesseract") and shutil.which("soffice"),
    "opt-in; needs Tesseract with heb, and LibreOffice",
)
class TesseractScanTest(unittest.TestCase):
    def test_scan_of_a_libreoffice_pdf_is_t5_and_read_by_ocr(self) -> None:
        import pypdfium2 as pdfium

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "synth.docx"
            source.write_bytes(Docx(body=[para(t) for t in LINES]).build())
            subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", tmp, str(source)], check=True, capture_output=True, timeout=180)
            pdf = pdfium.PdfDocument(str(Path(tmp) / "synth.pdf"))
            scan = Path(tmp) / "scan.pdf"
            pdf[0].render(scale=300 / 72).to_pil().convert("L").save(scan, resolution=300)
            pdf.close()
            doc = heocr.extract(scan)
        self.assertEqual(doc.pages[0].page_class, "T5")
        self.assertEqual(doc.pages[0].route, "ocr")
        self.assertEqual([line.text for b in doc.blocks for line in b.lines], LINES)
        self.assertTrue(doc.components["tesseract:heb.traineddata"].startswith("sha256:"))

    def test_image_files_png_and_multipage_tiff(self) -> None:
        import io

        import pypdfium2 as pdfium

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "synth.docx"
            source.write_bytes(Docx(body=[para(t) for t in LINES]).build())
            subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", tmp, str(source)], check=True, capture_output=True, timeout=180)
            pdf = pdfium.PdfDocument(str(Path(tmp) / "synth.pdf"))
            picture = pdf[0].render(scale=300 / 72).to_pil().convert("L")
            pdf.close()
        png, tiff = io.BytesIO(), io.BytesIO()
        picture.save(png, format="PNG", dpi=(300, 300))
        picture.save(tiff, format="TIFF", save_all=True, append_images=[picture], dpi=(300, 300))
        doc = heocr.extract(png.getvalue())
        self.assertEqual((doc.format, doc.pages[0].page_class), ("png", "T5"))
        self.assertEqual([line.text for b in doc.blocks for line in b.lines], LINES)
        doc = heocr.extract(tiff.getvalue())
        self.assertEqual(len(doc.pages), 2)
        self.assertEqual([line.text for b in doc.blocks if b.page == 1 for line in b.lines], LINES)

    @needs_tessdata_best_heb
    def test_scan_of_a_ruled_table_is_read_cell_by_cell(self) -> None:
        import pypdfium2 as pdfium

        rows = [["שם", "תפקיד", "סכום"], ["ספק ראשון", "מנהל", "100"], ["ספק שני", "עובד", "200"], ["ספק שלישי\n\nירושלים", "יועץ", "חיפה"]]  # words only: stock heb misread an isolated "300" as "100"
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "table.docx"
            source.write_bytes(Docx(body=[para("טבלת הספקים"), table(rows, borders=True)]).build())
            subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", tmp, str(source)], check=True, capture_output=True, timeout=180)
            pdf = pdfium.PdfDocument(str(Path(tmp) / "table.pdf"))
            scan = Path(tmp) / "scan.pdf"
            pdf[0].render(scale=300 / 72).to_pil().convert("L").save(scan, resolution=300)
            pdf.close()
            doc = heocr.extract(scan)
        self.assertEqual(doc.pages[0].page_class, "T5")
        (found,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual(found.source, "ocr")
        self.assertEqual([[c.text for c in row] for row in found.cells], [[t.replace("\n\n", "\n") for t in row] for row in rows])
        self.assertEqual((found.ocr["cells_psm7"], found.ocr["cells_psm6"]), (11, 1))  # the two-line cell is a block
        self.assertIn("טבלת הספקים", doc.text)

    @needs_tessdata_best_heb
    def test_grey_paper_keeps_the_text_around_a_table(self) -> None:
        # eval's finding: the table was masked in white before page OCR; on grey paper (238) the
        # whole paper fell on the ink side of Tesseract's threshold, and the text around it was lost.
        import pypdfium2 as pdfium

        # The mask must cover about a third of the page, as in eval's set C: a quarter of it did not break Tesseract.
        rows = [["שם", "תפקיד", "סכום"]] + [[f"ספק מספר {n}", "מנהל", "הערה"] for n in range(1, 25)]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "grey.docx"
            source.write_bytes(Docx(body=[para("טבלת הספקים במכרז"), table(rows, borders=True), para("נתונים נוספים ניתנים לעיון")]).build())
            subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", tmp, str(source)], check=True, capture_output=True, timeout=180)
            pdf = pdfium.PdfDocument(str(Path(tmp) / "grey.pdf"))
            scan = Path(tmp) / "scan.pdf"
            pdf[0].render(scale=300 / 72).to_pil().convert("L").point(lambda v: min(v, 238)).save(scan, resolution=300)
            pdf.close()
            doc = heocr.extract(scan)
        self.assertEqual([b.kind for b in doc.blocks].count("table"), 1)
        self.assertIn("טבלת הספקים במכרז", doc.text)
        self.assertIn("נתונים נוספים ניתנים לעיון", doc.text)
        self.assertEqual(doc.pages[0].coverage["status"], "ocr")
        self.assertEqual(doc.unread, [])

    def test_an_upright_ruled_table_is_read_with_the_bundled_models(self) -> None:
        # The lines of the table hid its words from the check of the page's way up, so the page was read on its side and the table
        # came out as 3 rows of 25 cells. The rest of the suite hides the fetched models; people read with them.
        import pypdfium2 as pdfium

        if not all((PACKAGED_DIR / name).exists() for name in ("heocr_lines_modern.onnx", "heocr_modern_measured.traineddata")):
            self.skipTest("needs the fetched models (scripts/fetch_models.py)")
        rows = [["שם", "תפקיד", "סכום"]] + [[f"ספק מספר {n}", "מנהל", "הערה"] for n in range(1, 25)]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "table.docx"
            source.write_bytes(Docx(body=[para("טבלת הספקים במכרז"), table(rows, borders=True), para("נתונים נוספים ניתנים לעיון")]).build())
            subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", tmp, str(source)], check=True, capture_output=True, timeout=180)
            pdf = pdfium.PdfDocument(str(Path(tmp) / "table.pdf"))
            picture = pdf[0].render(scale=300 / 72).to_pil().convert("L")
            pdf.close()
            for paper in (255, 238):
                with self.subTest(paper=paper):
                    scan = Path(tmp) / f"scan-{paper}.pdf"
                    picture.point(lambda v: min(v, paper)).save(scan, resolution=300)
                    with mock.patch.object(models, "bundled_dir", lambda: PACKAGED_DIR), mock.patch.object(ordernet, "PATH", ORDER_MODEL):
                        doc = heocr.extract(scan)
                    self.assertNotIn("ocr_page_turned", doc.pages[0].flags)
                    self.assertEqual([b.kind for b in doc.blocks], ["text", "table", "text"])
                    self.assertEqual([[cell.text for cell in row] for row in doc.blocks[1].cells], rows)

    @needs_tessdata_best_heb
    def test_region_text_and_table_read_the_same_on_turned_pages(self) -> None:
        # A rotated page upright on screen (content turned in user space, /Rotate set) is read as
        # displayed: region OCR and the region's table see upright text, as on an unrotated page.
        import pypdfium2 as pdfium

        from tests.synth.pdf import PdfPage, TextLine, lines_block, make_pdf

        rows = [["שם", "תפקיד"], ["ספק ראשון", "מנהל"], ["ספק שני", "עובד"]]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "region.docx"
            source.write_bytes(Docx(body=[para("טבלת הספקים במכרז"), table(rows, borders=True)]).build())
            subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", tmp, str(source)], check=True, capture_output=True, timeout=180)
            pdf = pdfium.PdfDocument(str(Path(tmp) / "region.pdf"))
            picture = pdf[0].render(scale=300 / 72).to_pil().convert("L").crop((0, 0, 2480, 1100))
            pdf.close()
        layer = lines_block(["המציע יגיש את הצעתו עד המועד הקבוע", "במסמכי המכרז ולא יאוחר מן המועד", "ובצירוף כל המסמכים הנדרשים"], top=800)

        def read(turn):
            doc = heocr.extract(make_pdf([PdfPage(lines=layer + [TextLine("סוף העמוד", 545, 60)], rasters=[(0, 350, 595, 264, picture)], turn=turn)]))
            tables = [[[c.text for c in row] for row in b.cells] for b in doc.blocks if b.kind == "table"]
            region = [b.text for b in doc.blocks if b.kind != "table" and "from_image_region" in b.flags]
            return tables, region

        upright = read(0)
        self.assertEqual(upright[0], [rows])
        self.assertTrue(any("טבלת הספקים" in text for text in upright[1]))
        for turn in (90, 270):
            with self.subTest(turn=turn):
                self.assertEqual(read(turn), upright)

    @needs_tessdata_best_heb
    def test_amounts_in_a_scanned_table_are_read_by_the_number_model(self) -> None:
        # Stock heb read these cells as "12000", "00" and "1700"; eng reads them.
        import pypdfium2 as pdfium

        rows = [["שם", "סכום"], ["ספק ראשון", "300"], ["ספק שני", "8,500,000"], ["ספק שלישי", "15.7.2020"]]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "amounts.docx"
            source.write_bytes(Docx(body=[table(rows, borders=True)]).build())
            subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", tmp, str(source)], check=True, capture_output=True, timeout=180)
            pdf = pdfium.PdfDocument(str(Path(tmp) / "amounts.pdf"))
            scan = Path(tmp) / "scan.pdf"
            pdf[0].render(scale=300 / 72).to_pil().convert("L").save(scan, resolution=300)
            pdf.close()
            doc = heocr.extract(scan)
        (found,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual([[c.text for c in row] for row in found.cells], rows)


if __name__ == "__main__":
    unittest.main()
