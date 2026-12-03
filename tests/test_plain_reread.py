"""A page that comes out mostly unread is read once more, plainly, and the better reading is kept (heocr.pdf.reader).

The page readings are made up; only the choice between them, and what the record then says, is tested here."""

import unittest
from unittest import mock

from PIL import Image, ImageDraw

from heocr.contract import Block, Document, Line, Page, Unread
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrUnavailable, OcrWord
from heocr.pdf import reader

# For tests elsewhere that count the readings of a made-up page with nothing on it to read: such a page is mostly unread, and
# would be read once more. What they count is the page's own reading.
without_plain_reread = mock.patch.object(reader, "_mostly_unread", lambda record, unread: False)

INK = {"chars_total": 0, "chars_read": 0, "ink_outside_ocr_share": 0.9, "status": "partial"}


def page_image(lines: int = 12) -> Image.Image:
    image = Image.new("L", (1200, 1600), 255)
    draw = ImageDraw.Draw(image)
    for row in range(lines):
        draw.rectangle((150, 120 + 60 * row, 1050, 150 + 60 * row), fill=0)
    return image


def reading(words: int, confidence: float = 95.0, lines: int = 12) -> OcrResult:
    """``words`` words of five letters on each of ``lines`` lines, over the bars of ``page_image``."""
    out = []
    for row in range(lines):
        y, width = 120 + 60 * row, 900 / words
        boxes = [[150 + width * k, y, 150 + width * (k + 1), y + 30] for k in range(words)][::-1]
        out.append(OcrLine(" ".join(["שלושה"[:5]] * words), [150, y, 1050, y + 30], [confidence] * words, ("1", "1"),
                           [OcrWord("שלושה"[:5], box, confidence) for box in boxes]))
    return OcrResult(out)


class PlainRereadTest(unittest.TestCase):
    def read(self, first_text: str, plain, *, reason: str = "ocr_short_for_ink", share: float = 0.9, flags=("dpi_assumed",),
             settings=None, member: str | None = None, added: int = 0):
        doc = Document(sha256="0" * 64, size=0, format="image", format_evidence="made up")
        doc._ocr_settings = {"cmd": None, "lang": "heb", "psm": 3, "model": None, **(settings or {})}
        if member:
            setattr(doc, member, object())
        engine = mock.Mock(psm=3, lang="heb", version="tesseract 5", models={"heb": "0"})
        engine.recognize.side_effect = [plain] if isinstance(plain, OcrResult) else plain

        def once(doc, index, page, width, height, page_class, signals, text, flags, rendered=None, **options):
            if first_text:
                doc.blocks.append(Block("text", first_text, page=index, source="ocr", lines=[Line(first_text, [0, 0, 9, 9])]))
            if reason:
                doc.unread.append(Unread(scope="page", reason=reason, page=index))
            doc.pages.append(Page(index, width, height, page_class, "ocr", {"deskew_degrees": 1.0, "dpi": 72},
                                  dict(INK, ink_outside_ocr_share=share), [*flags, "ocr_tables", "ocr_short_for_ink"], letters_added=added))

        self.doc, self.engine = doc, engine
        with mock.patch.object(reader, "_ocr_page_once", once), mock.patch.object(reader, "engine_for", return_value=engine), \
                mock.patch.object(reader, "_ocr_block", side_effect=lambda index, engine, lines, *a: Block(
                    "text", "\n".join(line.text for line in lines), page=index, source="ocr", lines=lines, flags=["ocr_plain_reread"])):
            reader._ocr_page(doc, 0, None, 1200, 1600, "T5", {}, reader.PageText(), list(flags), (page_image(), 1.0))
        return doc.pages[-1]

    def test_a_clearly_better_plain_reading_replaces_the_page(self) -> None:
        record = self.read("מעט", reading(6))
        self.engine.recognize.assert_called_once()
        self.assertEqual(self.engine.recognize.call_args.kwargs, {"dpi": reader.PLAIN_REREAD_DPI})
        self.assertEqual(sum(len(block.lines) for block in self.doc.blocks), 12)
        self.assertTrue(all(block.flags == ["ocr_plain_reread"] for block in self.doc.blocks))
        self.assertEqual(self.doc.unread, [])  # the plain reading covers the ink
        self.assertEqual(record.flags, ["dpi_assumed", "ocr_plain_reread"])
        self.assertEqual(record.signals, {"dpi": 72, "ocr_plain_reread": "kept"})
        self.assertEqual(record.coverage["status"], "ocr")

    def test_a_reading_that_is_not_clearly_better_changes_nothing(self) -> None:
        had = "שלושה " * 70  # 350 letters; the plain reading has 360 confident ones, under 1.1 times that
        record = self.read(had, reading(6))
        self.assertEqual([line.text for block in self.doc.blocks for line in block.lines], [had])
        self.assertEqual([entry.reason for entry in self.doc.unread], ["ocr_short_for_ink"])
        self.assertIn("ocr_tables", record.flags)
        self.assertEqual(record.signals["ocr_plain_reread"], "rejected")

    def test_short_text_found_beside_the_reading_does_not_count_for_it(self) -> None:
        had = "שלושה " * 70  # too much for the plain reading, but for the 100 letters that were found beside the page's reading
        self.assertEqual(self.read(had, reading(6), added=100).signals["ocr_plain_reread"], "kept")

    def test_unsure_words_do_not_count(self) -> None:
        self.assertEqual(self.read("מעט", reading(6, confidence=69.0)).signals["ocr_plain_reread"], "rejected")

    def test_a_few_words_are_not_enough(self) -> None:
        self.assertEqual(self.read("", reading(1, lines=7), reason="ocr_found_no_text").signals["ocr_plain_reread"], "rejected")

    def test_a_page_that_stays_mostly_unread_says_so(self) -> None:
        record = self.read("", reading(6, lines=3), reason="table_row_ink_unread")
        self.assertEqual(record.signals["ocr_plain_reread"], "kept")
        self.assertIn("ocr_short_for_ink", record.flags)
        self.assertEqual([entry.reason for entry in self.doc.unread], ["ocr_short_for_ink"])
        self.assertEqual(record.coverage["status"], "partial")

    def test_only_a_mostly_unread_page_is_read_again(self) -> None:
        for reason, share in (("ocr_short_for_ink", 0.79), ("table_cell_garbled", 0.95), (None, 0.95)):
            with self.subTest(reason=reason, share=share):
                record = self.read("מעט", reading(6), reason=reason, share=share)
                self.engine.recognize.assert_not_called()
                self.assertNotIn("ocr_plain_reread", record.signals)

    def test_a_reader_the_caller_chose_is_not_replaced(self) -> None:
        for settings, member in (({"phone_geometry": True}, None), ({"specialist": object()}, None), ({"layout": "v1"}, None),
                                 ({"line_v6": object()}, None), ({}, "_hybrid"), ({}, "_table_proposer")):
            with self.subTest(settings=list(settings), member=member):
                record = self.read("מעט", reading(6), settings=settings, member=member)
                self.engine.recognize.assert_not_called()
                self.assertNotIn("ocr_plain_reread", record.signals)

    def test_a_line_model_reads_the_lines_of_the_plain_reading(self) -> None:
        with mock.patch("heocr.ocr.crnn.read_page_lines", return_value=0) as lines:
            record = self.read("מעט", reading(6), member="_crnn")
        self.assertEqual(record.signals["ocr_plain_reread"], "kept")
        lines.assert_called_once()
        self.assertEqual(lines.call_args.args[1], self.doc.blocks)

    def test_the_clock_is_read_only_for_a_page_it_would_read_again(self) -> None:
        with mock.patch.object(reader, "time_up", return_value=False) as clock:
            self.read("מעט", reading(6), reason=None)
            clock.assert_not_called()
        with mock.patch.object(reader, "time_up", return_value=True):
            self.read("מעט", reading(6))
            self.engine.recognize.assert_not_called()

    def test_a_failed_reading_leaves_the_page_as_it_was(self) -> None:
        record = self.read("מעט", OcrUnavailable("no"))
        self.assertEqual(record.signals["ocr_plain_reread"], "rejected")
        self.assertEqual(len(self.doc.blocks), 1)

    def table(self, shift: int) -> OcrResult:
        """Four columns of twelve cells, read column by column. ``shift``: each column stands this much lower than the last."""
        lines = []
        for column, x in enumerate((1000, 700, 400, 150)):  # right to left
            for row in range(12):
                text, box = f"טור{'אבגד'[column]}{row}", [x, 200 + 60 * row + shift * column, x + 110, 230 + 60 * row + shift * column]
                lines.append(OcrLine(text, box, [95.0], (str(column), "1"), [OcrWord(text, box, 95.0)]))
        return OcrResult(lines)

    def test_cells_read_column_by_column_are_put_in_rows(self) -> None:
        with mock.patch.object(reader, "_ocr_row_tables", return_value=([Block("table", page=0, bbox=[150, 200, 1110, 890], cells=[[]])], 144)) as rows:
            record = self.read("", self.table(0), reason="table_row_ink_unread")
        (found,) = rows.call_args.args[3]
        self.assertEqual((len(found.rows), len(found.rows[0])), (12, 4))
        self.assertIn("unruled_tables", record.flags)
        self.assertEqual([block.flags for block in self.doc.blocks], [["ocr_plain_reread"]])

    def test_a_table_left_in_columns_is_not_taken(self) -> None:
        with mock.patch.object(reader, "table_rows", return_value=[]):  # on a photo its rows may not line up
            record = self.read("מעט", self.table(5), reason="table_row_ink_unread")
        self.assertEqual(record.signals["ocr_plain_reread"], "rejected")
        self.assertEqual([block.text for block in self.doc.blocks], ["מעט"])


if __name__ == "__main__":
    unittest.main()
