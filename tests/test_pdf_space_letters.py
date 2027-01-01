"""The font draws distinct letters, but a PDF maps some of those letters to spaces."""

import unittest
from unittest.mock import patch

import heocr
from heocr.contract import Block, Page
from heocr.pdf import reader
from tests.synth.truetype_digits import digit_pdf


def sample(*, broken="אבג", same=False, invisible=False, extra=()):
    # Interleave good and bad letters. PDFium coalesces adjacent spaces.
    letters = {ch: i for i, ch in enumerate("אבגד", 1)}
    mapping = {gid: " " if ch in broken else ch for ch, gid in letters.items()}
    return digit_pdf(["דאדבדגד דאדבדגד", "789", *extra], glyphs=letters, tounicode=mapping,
                     same_size={"2": "1"} if same else None, hebrew=True, invisible=invisible)


class SpaceLettersTest(unittest.TestCase):
    def read_picture(self, reading):
        def read(doc, index, page, width, height, kind, signals, text, flags):
            doc.blocks.append(Block("text", reading, page=index, source="ocr"))
            doc.pages.append(Page(index, width, height, kind, "ocr", signals, {"chars_ocr": len(reading)}, flags))

        with patch.object(reader, "engine_for", return_value=object()), patch.object(reader, "_ocr_over_layer", read):
            return heocr.extract(sample())

    def test_damaged_words_send_the_page_to_the_broken_mapping_route(self):
        doc = self.read_picture("דאדבדגד דאדבדגד 789")
        self.assertEqual(doc.pages[0].page_class, "T3")
        self.assertEqual(doc.pages[0].signals["letters_mapped_to_spaces"], 6)
        self.assertIn("text_layer_whitespace_draws_ink", doc.pages[0].flags)
        self.assertIn("דאדבדגד דאדבדגד", doc.text)
        self.assertFalse(doc.unread)

    def test_number_disagreement_is_reported_without_quoting_either_number(self):
        doc = self.read_picture("דאדבדגד דאדבדגד 780")
        notice, = doc.unread
        self.assertEqual(notice.reason, "ocr_number_disagreement")
        self.assertNotIn("789", notice.detail)
        self.assertNotIn("780", notice.detail)

    def test_a_poor_reread_leaves_the_readable_part_and_one_warning(self):
        doc = self.read_picture("דאדבדגד דא")
        self.assertEqual(len(doc.pages), 1)
        self.assertEqual(doc.pages[0].route, "text_layer")
        self.assertIn("789", doc.text)
        self.assertFalse(any(b.source == "ocr" for b in doc.blocks))
        self.assertEqual([u.reason for u in doc.unread], ["text_layer_whitespace_draws_ink"])

    def test_disabled_ocr_keeps_the_readable_layer_and_warns(self):
        doc = heocr.extract(sample(), ocr=False)
        self.assertIn("789", doc.text)
        self.assertEqual(doc.pages[0].route, "text_layer")
        self.assertEqual([u.reason for u in doc.unread], ["text_layer_whitespace_draws_ink"])
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_sparse_loss_warns_without_replacing_the_page(self):
        with patch.object(reader, "engine_for", return_value=object()), patch.object(reader, "_ocr_over_layer") as route:
            doc = heocr.extract(sample(extra=["דדדד דדדד דדדד"] * 6))
        route.assert_not_called()
        self.assertIn("789", doc.text)
        self.assertIn("text_layer_whitespace_draws_ink", doc.pages[0].flags)

    def test_no_alarm_for_hidden_ambiguous_or_ordinary_spaces(self):
        for body in (sample(invisible=True), sample(same=True), sample(broken="א"), sample(broken="")):
            doc = heocr.extract(body, ocr=False)
            self.assertNotIn("letters_mapped_to_spaces", doc.pages[0].signals)
            self.assertNotIn("text_layer_whitespace_draws_ink", doc.pages[0].flags)
