"""Review marks belong to the Word view. All readings here are invented."""

import unittest

from heocr.contract import Block, Cell
from heocr.docx.review import disputed
from tests.test_docx_writer import W, _body_xml, _doc, _read_back


def _scan(text, first="321", second="328", used=True):
    return Block(kind="text", source="ocr", text=text, ocr={"status": "unverified"}, flags=["number_readers_differ"],
                 checks={"number_readings": [{"first": first, "second": second, "second_model": "crnn", "used": used}]})


def _marks(doc):
    return [run.findtext(W + "t") for run in _body_xml(doc).iter(W + "r")
            if run.find(W + "rPr/" + W + "highlight") is not None]


class ScanReviewTest(unittest.TestCase):
    def test_only_the_retained_number_and_no_new_text(self):
        doc = _doc(blocks=[_scan("סך הכול 328 ש״ח, לפי סעיף 321.\nקוד A19")])
        before = doc.text, doc.markdown, doc.to_json()
        self.assertEqual(_marks(doc), ["328"])
        self.assertEqual(_read_back(doc.to_docx()).blocks[0].text, doc.blocks[0].text)
        self.assertEqual((doc.text, doc.markdown, doc.to_json()), before)
        self.assertEqual(doc.to_docx(), doc.to_docx())

    def test_original_number_when_the_second_reading_was_rejected(self):
        doc = _doc(blocks=[_scan("Balance 1,290.50 USD", "1,290.50", "1,299.50", False)])
        self.assertEqual(_marks(doc), ["1,290.50"])

    def test_do_not_guess_an_occurrence_or_mark_a_fragment(self):
        for text in ("328, 328", "ביום 328/4", "מספר 1328", "סכום 328.40", "321", "A328", "https://328", "328-44"):
            with self.subTest(text=text):
                self.assertFalse(_marks(_doc(blocks=[_scan(text)])))
        duplicate = Block(kind="text", source="ocr", page=1, text="עוד 328")
        self.assertFalse(_marks(_doc(blocks=[_scan("סכום 328"), duplicate])))

    def test_only_an_explicit_scan_warning(self):
        b = _scan("מספר 328")
        b.source = "office_xml"
        self.assertFalse(_marks(_doc(blocks=[b])))
        b.source = "ocr"
        b.flags = ["ocr_unverified"]
        self.assertFalse(_marks(_doc(blocks=[b])))

    def test_joined_paragraph_can_have_evidence_in_a_later_block(self):
        blocks = [Block(kind="text", text="מחיר המוצר", source="ocr"), _scan("328 שקלים")]
        merged = Block(kind="text", text="מחיר המוצר 328 שקלים", source="ocr")
        self.assertEqual(disputed(blocks, [merged]), {"328"})
        self.assertFalse(disputed(blocks, [merged, merged]))

    def test_only_owners_of_doubtful_cells_including_a_blank(self):
        table = Block(kind="table", source="ocr", cells=[
            [Cell("מלאי", rowspan=2, flags=["table_cell_unconfirmed"]), Cell("95", flags=["crnn_cell_read"])],
            [Cell("", flags=["ocr_empty_with_ink"])],
        ])
        cells = list(_body_xml(_doc(blocks=[table])).iter(W + "tc"))
        self.assertEqual([i for i, c in enumerate(cells) if c.find(W + "tcPr/" + W + "shd") is not None], [0, 3])
        table.source = "office_xml"
        self.assertFalse(list(_body_xml(_doc(blocks=[table])).iter(W + "shd")))
