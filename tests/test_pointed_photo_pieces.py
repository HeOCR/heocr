"""A blurred photo of pointed print keeps its reading by pieces though Tesseract is unsure of every word in it."""
import unittest
from copy import deepcopy
from unittest.mock import patch

from heocr.contract import Document
from heocr.pdf import reader
from tests.synth.inset_verse import VERSE, page


class PointedPhotoPiecesTest(unittest.TestCase):
    def kept(self, *, marks=True, confidence=42, rows=((0, 1, 2, 3, 4),), extra="", whole=None, table=False, model=None, pointed_text=True):
        """The text kept of a photo read by pieces (all five rows, unsure) and the ordinary way (``rows``, plus ``extra``)."""
        pieces, _, record = page(((0, 1, 2, 3, 4),))
        ordinary, _, _ = page(rows)
        for block in pieces:
            block.ocr["mean_confidence"] = confidence
        for block in ordinary:
            block.text += extra
            if whole is not None:
                block.ocr["mean_confidence"] = whole
        if not pointed_text:  # the invented verse is pointed
            for block in pieces:
                block.text = "".join(c for c in block.text if not "\u05b0" <= c <= "\u05c7")
        if table:
            ordinary[-1].kind, ordinary[-1].cells = "table", [[]]
        doc = Document("0" * 64, 1, "png", "synthetic", _photo=True, _ocr_settings={"photo_pieces": True, **({"model": model} if model else {})})

        def alternate(*args, **kwargs):
            doc.blocks.extend(pieces)
            doc.pages.append(deepcopy(record))
            if marks:
                doc.pages[-1].signals["ocr_pointed_lines"] = {"lines": 5}
            return confidence, None

        def whole_page(*args, **kwargs):
            doc.blocks.extend(ordinary)
            doc.pages.append(record)

        with patch.object(reader, "_ocr_photo_pieces", alternate), patch.object(reader, "_ocr_page_ordinary", whole_page):
            reader._ocr_page_as_found(doc, 0, None, 280, 455, "scan", {}, None, [], None, turn=None)
        return "pieces" if doc.blocks[0] is pieces[0] else "ordinary"

    def test_pointed_page_keeps_the_fuller_reading_by_pieces(self):
        self.assertEqual(self.kept(rows=((0, 2, 4),)), "pieces")

    def test_unpointed_page_keeps_the_shipped_rule(self):
        self.assertEqual(self.kept(rows=((0, 2, 4),), marks=False), "ordinary")

    def test_a_document_the_pointed_model_reads(self):
        for confidence in (42, 20):
            self.assertEqual(self.kept(rows=((0, 2, 4),), marks=False, model="heocr_pointed", confidence=confidence), "pieces")
        self.assertEqual(self.kept(rows=((0, 2, 4),), marks=False, model="heocr_pointed", confidence=20, pointed_text=False), "ordinary")

    def test_a_clearly_fuller_ordinary_reading_stays(self):
        self.assertEqual(self.kept(extra=" " + "\n".join(VERSE)), "ordinary")

    def test_a_sure_ordinary_reading_with_a_line_more_stays(self):
        # The pieces lack a short line of the page, less than a twentieth of its letters.
        for model, confidence in ((None, 42), ("heocr_pointed", 20)):
            self.assertEqual(self.kept(extra="\nסוף", whole=95, model=model, confidence=confidence), "ordinary")
            self.assertEqual(self.kept(extra="\nסוף", whole=42, model=model, confidence=confidence), "pieces")  # as unsure as the pieces
            self.assertEqual(self.kept(rows=((0, 2, 4),), whole=95, model=model, confidence=confidence), "pieces")  # sure of half the page

    def test_a_table_only_the_ordinary_reading_has_stays(self):
        self.assertEqual(self.kept(rows=((0, 2, 4),), table=True), "ordinary")


if __name__ == "__main__":
    unittest.main()
