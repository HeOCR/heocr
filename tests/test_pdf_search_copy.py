"""Invented text with a visible and an invisible pass."""
import unittest

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf
from tests.test_pdf_tables import table_page, tables_of, YS


def line(s, x=110, y=720, size=12):
    return TextLine(s, x, y, size=size, rtl=False, single_object=True)


def overlay(page, search):
    page.lines.extend(search)
    data = make_pdf([page])
    parts = data.rsplit(b"BT 0 Tr ", len(search))
    assert len(parts) == len(search) + 1
    return b"BT 3 Tr ".join(parts)


def read(data, **options):
    return heocr.extract(data, ocr=False, **options)


class SearchCopyTest(unittest.TestCase):
    def test_same_printed_line_once(self):
        phrase = "North garden"
        data = overlay(PdfPage(lines=[line(phrase)]), [line(phrase, 110.5)])
        doc = read(data)
        self.assertEqual(doc.text.strip(), phrase)
        self.assertNotIn("pdf_search_copy_disagrees", doc.pages[0].flags)
        self.assertNotIn("pdf_search_copy_chars", read(data, repairs=False).pages[0].signals)

    def test_disagreement_keeps_print_and_reports_it(self):
        data = overlay(PdfPage(lines=[line("April 456")]), [line("April 465", 110.5)])
        doc = read(data)
        self.assertEqual(doc.text.strip(), "April 456")
        self.assertIn("pdf_search_copy_disagrees", doc.pages[0].flags)
        self.assertEqual(doc.pages[0].signals["pdf_search_copy_conflicts"], 1)

    def test_edges_and_plain_numbers(self):
        page = table_page([["", "דלת", "סוג"], ["", "חלון", "חומר"], ["", "קיר", "צבע"]])
        values = ["Garden", "543", "North"]
        page.lines += [line(word, 130, y - 20) for word, y in zip(values, YS)]
        data = overlay(page, [line(word, 130.5, y - 20) for word, y in zip(values, YS)])
        table, = tables_of(read(data))
        self.assertEqual([row[-1].text for row in table.cells], values)

    def test_other_text_alone_or_beside_native_text(self):
        for native in ([], [line("Banana", 300)], [line("Label", y=650)]):
            doc = read(overlay(PdfPage(lines=native), [line("Orange")]))
            self.assertIn("Orange", doc.text)
            self.assertNotIn("pdf_search_copy_chars", doc.pages[0].signals)

    def test_compressed_copy_needs_repeated_rows(self):
        printed, search = [], []
        for i in range(5):
            for j in range(2):
                label = f"Plant{i}{j}"
                x, y = 100 + 150 * j, 700 - 25 * i
                printed.append(line(label, x, y))
                search.append(line(label, x + 9, y + 3, 2))
        data = overlay(PdfPage(lines=list(printed)), search).replace(b"3 Tr /F1 2 Tf 1 ", b"3 Tr /F1 2 Tf 3 ")
        doc = read(data)
        self.assertEqual(doc.text, read(make_pdf([PdfPage(lines=printed)])).text)
        self.assertIn("pdf_search_copy_chars", doc.pages[0].signals)
        short = read(overlay(PdfPage(lines=printed[:2]), search[:2]))
        self.assertNotIn("pdf_search_copy_chars", short.pages[0].signals)

    def test_scan_and_two_painted_passes_are_untouched(self):
        a, b = line("Garden"), line("Garden", 110.5)
        for data in (make_pdf([PdfPage(lines=[a, b])]),
                     overlay(PdfPage(lines=[a], images=[(0, 0, 550, 800)]), [b])):
            self.assertNotIn("pdf_search_copy_chars", read(data).pages[0].signals)

    def test_transparent_object_next_to_print(self):
        def transparent(objects, ids, new):
            objects[ids[0]] = objects[ids[0]].replace(
                b"/Resources <<", b"/Resources << /ExtGState << /Z << /ca 0 >> >>"
            )

        page = PdfPage(lines=[line("April 456"), line("April 465", 110.5)])
        head, op, tail = make_pdf([page], add_form=transparent).rpartition(b"BT 0 Tr ")
        self.assertTrue(op)
        doc = read(head + b"/Z gs BT" + tail)
        self.assertEqual(doc.text.strip(), "April 456")
        self.assertIn("pdf_search_copy_disagrees", doc.pages[0].flags)

    def test_fill_and_stroke_alpha(self):
        from heocr.pdf.search_copy import ink

        class Colors:
            @staticmethod
            def FPDFPageObj_GetFillColor(obj, r, g, b, alpha):
                alpha.value = 0
                return True

            @staticmethod
            def FPDFPageObj_GetStrokeColor(obj, r, g, b, alpha):
                alpha.value = 255
                return True

        self.assertIs(ink(Colors, None, 0), False)
        self.assertIs(ink(Colors, None, 1), True)
        self.assertIs(ink(Colors, None, 2), True)
        self.assertIsNone(ink(Colors, None, 7))
