"""A running footer whose page number is decorated or counted ("- 3 -", "עמוד 3 מתוך 8") repeats from page to page.

Scanned pages get their header and footer roles from heocr.pdf.document_roles alone, which needs a margin line to
repeat. Every line here is invented."""

import unittest

from heocr.contract import Block, Document, Line, Page
from heocr.pdf.document_roles import _key, apply


def scanned(footers: list[str]) -> Document:
    blocks = []
    for i, footer in enumerate(footers):
        lines = [Line("שורת תוכן ראשונה", [20, 80, 280, 91], "rtl"), Line("שורת תוכן נוספת", [20, 120, 280, 131], "rtl"),
                 Line(footer, [120, 480, 180, 489], "rtl")]
        blocks.append(Block(kind="text", text="\n".join(line.text for line in lines), page=i, source="ocr",
                            ocr={"status": "unverified"}, bbox=[20, 80, 280, 489], lines=lines))
    return Document("a" * 64, 0, "png", "image", pages=[Page(i, 300, 500, "T5", "ocr") for i in range(len(footers))],
                    blocks=blocks)


class PageNumberFooterTest(unittest.TestCase):
    def test_decorated_and_counted_page_numbers_are_footers_on_every_page(self) -> None:
        for form in ("- {} -", "-{}-", "—{}—", "עמוד {} מתוך 4", "Page {} of 4", "{}/4", "({})"):
            with self.subTest(form):
                doc = scanned([form.format(n) for n in range(1, 5)])
                apply(doc)
                self.assertEqual([b.text for b in doc.blocks if b.role == "footer"], [form.format(n) for n in range(1, 5)])

    def test_a_number_inside_the_text_still_tells_lines_apart(self) -> None:
        self.assertNotEqual(_key("סכום 120 שקלים"), _key("סכום 340 שקלים"))
        self.assertEqual(_key("- 3 -"), _key("- 12 -"))
        self.assertEqual(_key("עמוד 3 מתוך 8"), _key("עמוד 7 מתוך 8"))


if __name__ == "__main__":
    unittest.main()
