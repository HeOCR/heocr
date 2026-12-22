import unittest

import heocr
from heocr.contract import Block, Document, Line, Page
from heocr.pdf.slide_shapes import mark
from tests.synth.pdf import PdfPage, TextLine, make_pdf


def _slide(*, producer, extra=()):
    lines = [TextLine("כותרת השקף", 600, 500, size=24),
             TextLine("תיבה ימנית", 560, 300), TextLine("תיבה שמאלית", 200, 300), *extra]
    return make_pdf([PdfPage(lines=lines, width=720, height=540)], producer=producer)


class PdfSlideShapesTest(unittest.TestCase):
    def roles(self, data):
        doc = heocr.extract(data, ocr=False, document_roles=True)
        return doc, {b.text: b.role for b in doc.blocks}

    def test_slide_pdf_marks_the_side_by_side_boxes_not_the_title(self):
        doc, roles = self.roles(_slide(producer="LibreOffice 26.2 Impress"))
        self.assertEqual(roles, {"כותרת השקף": "body", "תיבה ימנית": "textbox", "תיבה שמאלית": "textbox"})
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        plain = heocr.extract(_slide(producer="LibreOffice 26.2 Impress"), ocr=False, document_roles=False)
        self.assertEqual(doc.text, plain.text)

    def test_powerpoint_producer_counts_too(self):
        _, roles = self.roles(_slide(producer="Microsoft PowerPoint"))
        self.assertEqual(roles["תיבה ימנית"], "textbox")

    def test_ordinary_two_column_page_is_not_boxes(self):
        for producer in (None, "Microsoft Word"):
            with self.subTest(producer=producer):
                _, roles = self.roles(_slide(producer=producer))
                self.assertEqual(set(roles.values()), {"body"})

    def test_lines_of_one_shape_are_tagged_together(self):
        # A producer that writes one block per line must not split a shape: the right shape's three lines
        # share a row with the left shape's one line, but all three get the role, not just that one.
        right = [TextLine("שורה ראשונה", 560, 300), TextLine("שורה שנייה", 560, 280), TextLine("שורה שלישית", 560, 260)]
        data = make_pdf([PdfPage(lines=[TextLine("כותרת השקף", 600, 500, size=24), *right,
                                        TextLine("תיבה שמאלית", 200, 300)], width=720, height=540)],
                        producer="Microsoft PowerPoint")
        _, roles = self.roles(data)
        self.assertEqual({roles[t.text] for t in right}, {"textbox"})
        self.assertEqual(roles["תיבה שמאלית"], "textbox")
        self.assertEqual(roles["כותרת השקף"], "body")

    def test_the_title_stays_body_even_when_a_label_shares_its_row(self):
        data = make_pdf([PdfPage(lines=[TextLine("כותרת השקף", 400, 500, size=24), TextLine("תווית", 650, 500, size=10),
                                        TextLine("תיבה ימנית", 560, 300), TextLine("תיבה שמאלית", 200, 300)],
                                 width=720, height=540)], producer="Microsoft PowerPoint")
        _, roles = self.roles(data)
        self.assertEqual(roles["כותרת השקף"], "body")
        self.assertEqual(roles["תיבה ימנית"], "textbox")

    def test_the_title_stays_body_beside_a_label_when_a_shape_is_one_taller_block(self):
        # Impress writes each shape as one block: a three-line body shape is a taller block than the one-line
        # title, but its lines are not taller. Blocks as the reader makes them, called directly.
        def block(text, box):
            lines = [Line(t, [box[0], box[1] + 14 * k, box[2], box[1] + 14 * k + 12], "rtl")
                     for k, t in enumerate(text.split("\n"))]
            if len(lines) == 1:
                lines[0].bbox = list(box)
            return Block(kind="text", text=text, page=0, source="text_layer", bbox=list(box), lines=lines)

        doc = Document("a" * 64, 0, "pdf", "pdf", pages=[Page(0, 720, 540, "T0", "text_layer")], blocks=[
            block("כותרת השקף", (300, 16, 400, 40)), block("תווית", (600, 20, 650, 32)),
            block("שורה ראשונה\nשורה שנייה\nשורה שלישית", (450, 228, 560, 268)),
            block("תיבה שמאלית", (137, 228, 200, 240))])
        mark(doc, _slide(producer="LibreOffice 26.2 Impress"))
        self.assertEqual([b.role for b in doc.blocks], ["body", "textbox", "textbox", "textbox"])

    def test_option_off_leaves_roles_alone(self):
        doc = heocr.extract(_slide(producer="Impress"), ocr=False, document_roles=False)
        self.assertEqual({b.role for b in doc.blocks}, {"body"})
