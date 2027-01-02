"""The line a Word file carries for each page that was not read, and what reading it back makes of it."""

import io
import re
import unittest
import zipfile
from xml.etree import ElementTree

import heocr
from heocr import unread_pages
from tests.synth.pdf import PdfPage, TextLine, lines_block, make_pdf
from tests.synth.pptx import Deck, Slide, para, shape

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_ALTO = "{http://www.loc.gov/standards/alto/ns-v4#}"
SCAN = PdfPage(images=[(0, 0, 595, 842)])


def _text(line: str) -> PdfPage:
    return PdfPage(lines=lines_block([line]))


def _paragraphs(docx: bytes) -> list[tuple[str, str | None, bool]]:
    """Text, style and whether it starts a page, of each paragraph of the body that has text."""
    root = ElementTree.fromstring(zipfile.ZipFile(io.BytesIO(docx)).read("word/document.xml"))
    out = []
    for p in root.iter(_W + "p"):
        style = p.find(f"{_W}pPr/{_W}pStyle")
        if text := "".join(t.text or "" for t in p.iter(_W + "t")):
            out.append((text, None if style is None else style.get(_W + "val"), p.find(f"{_W}pPr/{_W}pageBreakBefore") is not None))
    return out


def _replace(docx: bytes, old: str, new: str) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(docx)) as source, zipfile.ZipFile(out, "w") as target:
        for name in source.namelist():
            data = source.read(name)
            if name == "word/document.xml":
                assert old.encode() in data
                data = data.replace(old.encode(), new.encode())
            target.writestr(name, data)
    return out.getvalue()


class WordUnreadPagesTest(unittest.TestCase):
    def test_a_scan_between_two_pages_is_named_at_its_place(self) -> None:
        doc = heocr.extract(make_pdf([_text("עמוד ראשון"), SCAN, _text("עמוד שלישי")]), ocr=False)
        self.assertEqual(_paragraphs(doc.to_docx()), [
            ("עמוד ראשון", None, False),
            ("[עמוד 2 לא נקרא: זו סריקה, והקריאה נעשתה בלי OCR]", "heocrUnread", True),
            ("עמוד שלישי", None, True),
        ])
        self.assertNotIn("לא נקרא", doc.text)

    def test_pages_in_a_row_get_one_line_and_an_english_document_an_english_one(self) -> None:
        english = PdfPage(lines=[TextLine("An English page", 400, 700, rtl=False)])
        doc = heocr.extract(make_pdf([SCAN, SCAN, english, SCAN]), ocr=False)
        self.assertEqual([t for t, style, _ in _paragraphs(doc.to_docx()) if style], [
            "[Pages 1 to 2 were not read: they are scans, and OCR was turned off]",
            "[Page 4 was not read: it is a scan, and OCR was turned off]",
        ])

    def test_pages_after_the_limit_are_named_at_the_end(self) -> None:
        doc = heocr.extract(make_pdf([_text(f"טקסט של עמוד {i}") for i in range(1, 5)]), ocr=False, max_pages=1)
        self.assertEqual(_paragraphs(doc.to_docx())[1:], [("[עמודים 2 עד 4 לא נקראו: הקריאה הוגבלה במספר העמודים]", "heocrUnread", True)])

    def test_a_document_read_not_at_all_is_not_an_empty_file(self) -> None:
        doc = heocr.extract(make_pdf([SCAN]), ocr=False)
        self.assertEqual(_paragraphs(doc.to_docx()), [("[עמוד 1 לא נקרא: זו סריקה, והקריאה נעשתה בלי OCR]", "heocrUnread", False)])

    def test_a_blank_page_gets_no_line(self) -> None:
        doc = heocr.extract(make_pdf([_text("עמוד ראשון"), PdfPage(), _text("עמוד שלישי")]), ocr=False)
        self.assertEqual([t for t, _, _ in _paragraphs(doc.to_docx())], ["עמוד ראשון", "עמוד שלישי"])

    def test_a_hidden_slide_is_named_as_a_slide(self) -> None:
        slides = [Slide([shape([para(text)], (50, 50, 300, 40))], hidden=hidden) for text, hidden in (("ראשון", False), ("סוד", True), ("שלישי", False))]
        doc = heocr.extract(Deck(slides=slides).build())
        self.assertEqual([t for t, _, _ in _paragraphs(doc.to_docx())], ["ראשון", "[שקופית 2 לא נקראה: מוסתרת במצגת]", "שלישי"])

    def test_read_back_the_line_is_an_unread_page_and_not_text(self) -> None:
        doc = heocr.extract(make_pdf([_text("עמוד ראשון"), SCAN, _text("עמוד שלישי")]), ocr=False)
        back = heocr.extract(doc.to_docx())
        self.assertEqual([b.text for b in back.blocks], ["עמוד ראשון", "עמוד שלישי"])
        self.assertEqual([(u.scope, u.reason, u.page, u.detail) for u in back.unread],
                         [("page", "unread_page_note", 1, "[עמוד 2 לא נקרא: זו סריקה, והקריאה נעשתה בלי OCR]")])
        self.assertEqual(back.to_dict()["document"]["page_count"], 3)
        self.assertEqual(_paragraphs(back.to_docx()), _paragraphs(doc.to_docx()))  # a second export still says so

    def test_read_back_when_nothing_was_read(self) -> None:
        doc = heocr.extract(make_pdf([SCAN]), ocr=False)
        back = heocr.extract(doc.to_docx())
        self.assertEqual((back.text.strip(), [u.reason for u in back.unread]), ("", ["unread_page_note"]))
        back.to_dict()
        self.assertEqual(_paragraphs(back.to_docx()), _paragraphs(doc.to_docx()))

    def test_a_file_saved_by_libreoffice_is_recognised(self) -> None:
        # LibreOffice makes its own style ids from the names.
        docx = heocr.extract(make_pdf([_text("עמוד ראשון"), SCAN, SCAN]), ocr=False).to_docx()
        out = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(docx)) as source, zipfile.ZipFile(out, "w") as target:
            for name in source.namelist():
                target.writestr(name, source.read(name).replace(b'"heocrUnread"', b'"heocrunreadpage"'))
        back = heocr.extract(out.getvalue())
        self.assertEqual([b.text for b in back.blocks], ["עמוד ראשון"])
        self.assertEqual([u.detail for u in back.unread], ["[עמודים 2 עד 3 לא נקראו: אלה סריקות, והקריאה נעשתה בלי OCR]"])

    def test_text_typed_over_the_line_is_kept(self) -> None:
        docx = heocr.extract(make_pdf([_text("עמוד ראשון"), SCAN]), ocr=False).to_docx()
        words = re.search(r"<w:t[^>]*>\[עמוד ?</w:t>|<w:t[^>]*>\[עמוד[^<]*</w:t>", zipfile.ZipFile(io.BytesIO(docx)).read("word/document.xml").decode())
        typed = _replace(docx, words.group(), "<w:t>מה שכתוב בעמוד הזה</w:t>")
        back = heocr.extract(typed)
        self.assertIn("מה שכתוב בעמוד הזה", back.text)
        self.assertEqual(back.unread, [])

    def test_the_same_words_in_an_ordinary_paragraph_are_text(self) -> None:
        line = "[עמוד 2 לא נקרא: זו סריקה, והקריאה נעשתה בלי OCR]"
        docx = heocr.extract(make_pdf([_text("עמוד ראשון"), SCAN]), ocr=False).to_docx()
        back = heocr.extract(_replace(docx, '<w:pStyle w:val="heocrUnread"/>', ""))
        self.assertEqual([b.text for b in back.blocks][-1], line)

    def test_every_line_is_recognised(self) -> None:
        for why in unread_pages._WHY:
            for deck in (False, True):
                for last in (3, 120):
                    for hebrew in (True, False):
                        line = unread_pages.Run(3, last, why, deck).line(hebrew)
                        self.assertTrue(unread_pages.is_line(line), line)
                        self.assertFalse(unread_pages.is_line(line + " ועוד"), line)
                        self.assertNotIn("{", line)

    def test_alto_notes_the_page_in_its_processing_step(self) -> None:
        source = make_pdf([_text("עמוד ראשון"), SCAN])
        root = ElementTree.fromstring(heocr.extract(source, ocr=False).to_alto(source))
        steps = {s.get("ID"): s.findtext(_ALTO + "processingStepDescription") for s in root.iter(_ALTO + "Processing")}
        pages = [steps.get(page.get("PROCESSINGREFS")) for page in root.iter(_ALTO + "Page")]
        self.assertEqual(pages, [None, "Page 2 was not read: it is a scan, and OCR was turned off"])


if __name__ == "__main__":
    unittest.main()
