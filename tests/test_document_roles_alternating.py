"""Running heads that alternate between facing pages are headers on both sides.

Scanned pages get their header and footer roles from heocr.pdf.document_roles alone, which needs a margin line to
repeat on half the pages of a long document. Every line here is invented."""

import unittest

from heocr.contract import Block, Document, Line, Page
from heocr.pdf.document_roles import apply


def scanned(heads: list[str | None]) -> Document:
    blocks = []
    for i, head in enumerate(heads):
        lines = ([Line(head, [100, 18, 200, 27], "rtl")] if head else []) + [
            Line("שורת תוכן ראשונה", [20, 80, 280, 91], "rtl"), Line("שורת תוכן נוספת", [20, 120, 280, 131], "rtl")]
        blocks.append(Block(kind="text", text="\n".join(line.text for line in lines), page=i, source="ocr",
                            ocr={"status": "unverified"}, bbox=[20, 18, 280, 131], lines=lines))
    return Document("a" * 64, 0, "png", "image", pages=[Page(i, 300, 500, "T5", "ocr") for i in range(len(heads))],
                    blocks=blocks)


class AlternatingHeadsTest(unittest.TestCase):
    def test_the_book_and_chapter_heads_of_facing_pages_are_both_headers(self) -> None:
        for count in (9, 10):
            with self.subTest(pages=count):
                heads = [None] + ["שם הספר" if i % 2 else "שם הפרק" for i in range(1, count)]  # a title page first
                doc = scanned(heads)
                apply(doc)
                self.assertEqual([b.text for b in doc.blocks if b.role == "header"], heads[1:])

    def test_a_title_on_two_pages_of_one_side_of_a_long_document_stays_body(self) -> None:
        heads = [None] * 20
        heads[2] = heads[6] = "כותרת חד פעמית"
        doc = scanned(heads)
        apply(doc)
        self.assertEqual({b.role for b in doc.blocks}, {"body"})


if __name__ == "__main__":
    unittest.main()
