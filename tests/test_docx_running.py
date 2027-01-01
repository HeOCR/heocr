import unittest

import heocr
from tests.synth.docx import Docx, para


def ref(kind, variant, number):
    return f'<w:{kind}Reference w:type="{variant}" r:id="rId{number}"/>'


def section(*refs):
    return f'<w:p><w:pPr><w:sectPr>{"".join(refs)}</w:sectPr></w:pPr></w:p>'


class RunningPartsTest(unittest.TestCase):
    def test_disabled_first_and_even_parts(self):
        for value in ("", '<w:evenAndOddHeaders w:val="off"/>'):
            source = Docx(body=[para("עמוד")], headers=["רגילה", "ראשונה"], footers=["זוגית"],
                          final_section=ref("header", "default", 1) + ref("header", "first", 2)
                          + ref("footer", "even", 3) + '<w:titlePg w:val="0"/>', settings=value)
            doc = heocr.extract(source.build())
            self.assertEqual([b.text for b in doc.blocks], ["עמוד", "רגילה"])
            for output in (doc.text, doc.markdown, doc.to_json(), heocr.extract(doc.to_docx()).text):
                self.assertNotIn("ראשונה", output)
                self.assertNotIn("זוגית", output)

    def test_later_section_uses_inherited_first_and_even_parts(self):
        source = Docx(headers=["first", "even", "normal"], footers=["old", "new"],
                      settings="<w:evenAndOddHeaders/>",
                      body=[para("א"), section(ref("header", "first", 1), ref("header", "even", 2),
                                              ref("header", "default", 3), ref("footer", "default", 4)),
                            para("ב")],
                      final_section='<w:titlePg/>' + ref("footer", "default", 5))
        doc = heocr.extract(source.build())
        self.assertEqual([b.text for b in doc.blocks if b.role == "header"], ["first", "even", "normal"])
        self.assertEqual([b.text for b in doc.blocks if b.role == "footer"], ["old", "new"])

    def test_overridden_first_and_copied_default(self):
        source = Docx(headers=["old", "new"], footers=["same", "same"],
                      body=[section(ref("header", "first", 1), ref("footer", "default", 3)), para("א")],
                      final_section='<w:titlePg/>' + ref("header", "first", 2) + ref("footer", "default", 4))
        doc = heocr.extract(source.build())
        self.assertEqual([b.text for b in doc.blocks], ["א", "new", "same"])
