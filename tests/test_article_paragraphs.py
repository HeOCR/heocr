"""View boundaries in paired columns of invented Hebrew print."""

import unittest

import heocr
from heocr.docx.writer import parts
from tests.synth.pdf import PdfPage, TextLine, make_pdf
from tests import test_paragraphs
from tests.test_paragraphs import block, make


RIGHT = test_paragraphs.IndentedColumnTest.TEXTS
LEFT = (("ביום ראשון נפתחה הספרייה", "ברחוב הראשי ליד כיכר העיר.", "כל התושבים הוזמנו לביקור."),
        ("ביום שני נערך מפגש מיוחד", "ובו סיפרו הסופרים על עבודתם.", "הקהל הקשיב בשקט."),
        ("ביום שלישי בחרנו ספר חדש", "על מסע ארוך בין הרים ויערות.", "קראנו אותו יחד."))


def article(columns, gap=0, source="ocr", join=True):
    blocks = []
    for right, column in zip((550, 255), columns):
        top = 40
        for para in column:
            lines = []
            for i, text in enumerate(para):
                x = right - (12 if i == 0 else 0)
                lines.append((text, [x - 4.5 * len(text), top, x, top + 10]))
                top += 16
            top += gap
            blocks.extend([block(lines[:1], source=source), block(lines[1:], source=source)])
    return make(blocks, join=join)


class ArticleParagraphs(unittest.TestCase):
    def test_copy_wrapped_prose_in_reading_order(self):
        for gap in (0, 11):
            for source in ("ocr", "text_layer"):
                with self.subTest(gap=gap, source=source):
                    doc = article((RIGHT, LEFT), gap, source)
                    record = doc.to_dict()
                    expected = [" ".join(para) for para in (*RIGHT, *LEFT)]
                    self.assertEqual(doc.text, "\n\n".join(expected) + "\n")
                    self.assertEqual(doc.markdown.strip(), "<!-- page 1 -->\n\n" + "\n\n".join(expected))
                    self.assertNotIn("<w:br", parts(doc)["word/document.xml"])
                    self.assertEqual(doc.to_dict(), record)
                    plain = article((RIGHT, LEFT), gap, source, join=False)
                    self.assertEqual(plain.text.splitlines(), [t for para in (*RIGHT, *LEFT) for t in para])
                    self.assertIn("<w:br", parts(plain)["word/document.xml"])

    def test_stanzas_with_short_interior_lines_keep_their_breaks(self):
        columns = [[(a, "על ענף שקט", c) for a, _, c in col] for col in (RIGHT, LEFT)]
        doc = article(columns)
        for col in columns:
            for para in col:
                self.assertIn("\n".join(para), doc.text)

    def test_refrains_stay_on_their_own_lines_even_in_full_columns(self):
        refrain = "ושוב חזרנו."
        columns = [[(a, b, refrain) for a, b, _ in col] for col in (RIGHT, LEFT)]
        doc = article(columns)
        self.assertEqual(doc.text.count("\n" + refrain), 6)

    def test_numbered_headings_above_body_type_and_wrapped_items(self):
        for size in (11, 10):
            lines = []
            for i, x in enumerate((550, 265), 1):
                lines.append(TextLine(f"{i}. הנחיות לשמירה על הציוד בחדרי הלימוד והספרייה", x, 755, size=size))
                for k, t in enumerate(("כדי שהציוד יישאר שלם יש להחזיר כל פריט בתום היום",
                                       "למקום שהוכן עבורו. יש לסמן ברשימה את כל הפריטים", "שזקוקים לתיקון.")):
                    lines.append(TextLine(t, x, 739 - k * 16, size=10))
            doc = heocr.extract(make_pdf([PdfPage(lines=lines)]))
            for view in (doc.text, doc.markdown):
                self.assertEqual(view.count("והספרייה כדי"), 0 if size == 11 else 2)
                self.assertEqual(view.count("בתום היום למקום"), 2)
