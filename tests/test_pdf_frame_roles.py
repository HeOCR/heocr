import unittest
from unittest.mock import patch

from pypdfium2 import raw

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf


class PdfFrameRolesTest(unittest.TestCase):
    @unittest.skipUnless(hasattr(raw, "FPDF_StructElement_GetRawType"), "PDFium raw role API unavailable")
    def test_tagged_frame_preserves_text_and_role(self):
        page = PdfPage(lines=[TextLine("גוף המסמך", 530, 750), TextLine("תוכן התיבה", 480, 700),
                              TextLine("סיום המסמך", 530, 650)],
                       tagged_frames=[(370, 690, 500, 720)])
        data = make_pdf([page])
        before = heocr.extract(data, ocr=False, document_roles=False)
        after = heocr.extract(data, ocr=False, document_roles=True)
        self.assertEqual([b.role for b in before.blocks], ["body", "body", "body"])
        self.assertEqual([b.role for b in after.blocks], ["body", "textbox", "body"])
        self.assertIn("tagged_text_frame", after.blocks[1].flags)
        self.assertEqual([b.bbox for b in before.blocks], [b.bbox for b in after.blocks])
        self.assertEqual(after.text, before.text)
        self.assertEqual(heocr.validate(after.to_dict()), [])

    @unittest.skipUnless(hasattr(raw, "FPDF_StructElement_GetRawType"), "PDFium raw role API unavailable")
    def test_two_intersecting_frames_or_partial_text_do_not_change_roles(self):
        lines = [TextLine("תוכן התיבה", 480, 700)]
        for boxes in ([(370, 690, 500, 720), (365, 691, 505, 721)], [(460, 690, 500, 720)]):
            with self.subTest(boxes=boxes):
                doc = heocr.extract(make_pdf([PdfPage(lines=lines, tagged_frames=boxes)]),
                                    ocr=False, document_roles=True)
                self.assertEqual([b.role for b in doc.blocks], ["body"])

    def test_older_pdfium_retains_body_fallback(self):
        data = make_pdf([PdfPage(lines=[TextLine("תוכן התיבה", 480, 700)],
                                tagged_frames=[(370, 690, 500, 720)])])
        with patch.object(raw, "FPDF_StructElement_GetRawType", None, create=True):
            doc = heocr.extract(data, ocr=False, document_roles=True)
        self.assertEqual([b.role for b in doc.blocks], ["body"])
