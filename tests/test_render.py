import unittest

from heocr.contract import Block, Cell, Document, Unread


def _doc() -> Document:
    doc = Document(sha256="0" * 64, size=1, format="docx", format_evidence="test")
    doc.blocks = [
        Block(kind="heading", text="מבוא", level=1, label="1.", source="office_xml"),
        Block(kind="list_item", text="סעיף ראשון", label="1.1.", source="office_xml"),
        Block(kind="list_item", text="בלי רווח", label="(א)", source="office_xml", flags=["label_suffix_nothing"]),
        Block(kind="table", cells=[[Cell("שם"), Cell("סכום")], [Cell("א|ב"), Cell("שורה\nשנייה")]], source="office_xml"),
        Block(kind="text", text="הערה", role="footnote", note_id="1", source="office_xml"),
        Block(kind="text", text="כותרת עליונה", role="header", source="office_xml"),
    ]
    return doc


class RenderTest(unittest.TestCase):
    def test_text_keeps_body_first_and_sections_apart(self) -> None:
        text = _doc().text
        self.assertEqual(
            text,
            "1. מבוא\n1.1. סעיף ראשון\n(א)בלי רווח\nשם | סכום\nא|ב | שורה שנייה\n\n"
            "--- Footnotes ---\n[1] הערה\n\n--- Headers ---\nכותרת עליונה\n",
        )

    def test_markdown(self) -> None:
        md = _doc().markdown
        self.assertIn("# 1\\. מבוא", md)
        self.assertIn("1.1. סעיף ראשון", md)
        self.assertIn("| שם | סכום |\n|---|---|\n| א\\|ב | שורה<br>שנייה |", md)
        self.assertIn("[^1]: הערה", md)
        self.assertLess(md.index("סכום"), md.index("הערה"))

    def test_a_note_called_from_a_table_cell_is_tied_to_it(self) -> None:
        # A footnote that nothing calls is not shown by Markdown viewers.
        doc = Document(sha256="0" * 64, size=1, format="docx", format_evidence="test")
        doc.blocks = [
            Block(kind="table", source="office_xml", cells=[
                [Cell("שם", rowspan=2), Cell("סכום|נטו", note_refs=[{"kind": "footnote", "id": "4", "offset": 4}])],
                [Cell("17\nבערך", note_refs=[{"kind": "footnote", "id": "5", "offset": 2}, {"kind": "endnote", "id": "1", "offset": 7}])],
            ]),
            Block(kind="text", text="לפני מס", role="footnote", note_id="4"),
        ]
        self.assertIn("| שם | סכום[^4]\\|נטו |\n|---|---|\n|  | 17[^5]<br>בערך[^e1] |", doc.markdown)
        self.assertEqual(doc.blocks[0].cells[0][1].text, "סכום|נטו")  # the record is not changed

    def test_a_note_of_several_blocks_is_one_markdown_footnote(self) -> None:
        doc = Document(sha256="0" * 64, size=1, format="docx", format_evidence="test")
        doc.blocks = [
            Block(kind="text", text="גוף הטקסט", note_refs=[{"kind": "footnote", "id": "2", "offset": 9}]),
            Block(kind="text", text="פסקה ראשונה", role="footnote", note_id="2"),
            Block(kind="text", text="פסקה שנייה\nשורה בה", role="footnote", note_id="2"),
            Block(kind="table", cells=[[Cell("א"), Cell("ב")]], role="footnote", note_id="2"),
            Block(kind="text", text="הערה אחרת", role="footnote", note_id="3"),
            Block(kind="text", text="סוף", role="endnote", note_id="2"),
        ]
        self.assertIn("גוף הטקסט[2]\n", doc.text)
        self.assertIn("[2] פסקה ראשונה\nפסקה שנייה\nשורה בה\nא | ב", doc.text)
        md = doc.markdown
        # A second definition of the same key is dropped when the Markdown is shown.
        self.assertEqual(md.count("[^2]:"), 1)
        self.assertIn("[^2]: פסקה ראשונה\n\n    פסקה שנייה  \n    שורה בה\n\n    | א | ב |\n    |---|---|\n\n[^3]: הערה אחרת", md)
        self.assertIn("[^e2]: סוף", md)

    def test_pages_and_unread_in_markdown(self) -> None:
        doc = Document(sha256="0" * 64, size=1, format="pdf", format_evidence="test", page_count=2)
        doc.blocks = [Block(kind="text", text="א", page=0), Block(kind="text", text="ב", page=1)]
        doc.unread = [Unread(scope="page", reason="class_T5_no_route", page=1)]
        self.assertEqual(doc.text, "א\fב\n")
        md = doc.markdown
        self.assertIn("<!-- page 2 -->", md)
        self.assertIn("<!-- heocr: unread page 2 (class_T5_no_route) -->", md)


class SpanClampTest(unittest.TestCase):
    def test_markdown_clamps_a_huge_colspan(self) -> None:
        from heocr.contract import MAX_SPAN, Block, Cell, Document

        doc = Document(sha256="0" * 64, size=1, format="docx", format_evidence="test")
        doc.blocks.append(Block(kind="table", cells=[[Cell("א", colspan=2_000_000_000)]], source="office_xml"))
        self.assertLess(len(doc.markdown), 10 * MAX_SPAN)

    def test_a_cell_under_a_row_span_keeps_its_column(self) -> None:
        doc = Document(sha256="0" * 64, size=1, format="docx", format_evidence="test")
        doc.blocks.append(Block(kind="table", source="office_xml", cells=[
            [Cell("שם", rowspan=2), Cell("סכום"), Cell("שנה")],
            [Cell("17"), Cell("2026")],
            [Cell("סך הכול", colspan=2), Cell("3")]]))
        self.assertEqual(doc.markdown.strip().splitlines(), [
            "| שם | סכום | שנה |", "|---|---|---|", "|  | 17 | 2026 |", "| סך הכול |  | 3 |"])


if __name__ == "__main__":
    unittest.main()
