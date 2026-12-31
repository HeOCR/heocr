"""Invented, already completed readings. The advisory has no reader or image."""
import copy
import unittest

from heocr.contract import Block, Document, Page, Unread
from heocr.handwriting_page import note_uncertain_handwriting


class HandwritingNotice(unittest.TestCase):
    def setUp(self):
        self.auto = {"routed": False}
        self.page = Page(1, 300, 500, "T5", "ocr", {"hw_page_auto": self.auto},
                         {"status": "partial"}, ["ocr_short_for_ink"])
        self.weak = Block("text", text="מילים לא בטוחות", page=1, ocr={"words": 3, "mean_confidence": 35})
        self.doc = Document("0" * 64, 2, "pdf", "pdf",
                            pages=[Page(0, 300, 500, "T1", "native"), self.page],
                            blocks=[Block("table", page=0), self.weak],
                            unread=[Unread("page", "other", page=0), Unread("page", "ocr_short_for_ink", page=1)])

    def check(self, expected, gate=1.5, turned=None):
        for block in self.doc.blocks:
            if block.ocr is not None:
                block.ocr.update(status="unverified", engine="tesseract")
        before = copy.deepcopy(self.doc.to_dict())
        text = self.doc.text
        note_uncertain_handwriting(self.doc, (1, 1, 1), {"gate": gate}, {"gate": turned})
        after = self.doc.to_dict()
        self.assertEqual(self.doc.text, text)
        if expected:
            notice = after["unread"].pop()
            self.assertEqual((notice["reason"], notice["page"], notice["scope"]),
                             ("handwriting_page_uncertain", 1, "page"))
            self.assertTrue(notice["detail"].startswith("This page may be handwritten. Its text may be wrong."))
            self.assertIn("try --hw-page-mode force", notice["detail"])
            self.doc.unread.pop()
        self.assertEqual(after, before)

    def test_only_the_advisory_is_new(self):
        self.check(True)
        self.check(True, None, 1.5)
        self.check(False, None)
        self.check(False, .99)
        self.page.flags.clear()
        self.check(False, 3)

    def test_weak_word_share_and_mean(self):
        strong = Block("text", text="כן", page=1, ocr={"words": 1, "mean_confidence": 85})
        self.doc.blocks.append(strong)
        self.check(True, 1)
        strong.ocr["words"] = 2
        self.check(False)
        self.doc.blocks.pop()
        self.weak.ocr = {"layout_confidence": 50}
        self.check(False)
        self.check(True, 2)
        self.weak.ocr = {"mean_confidence": 60}
        self.check(False, 2)
        self.weak.ocr = {}
        self.check(False, 3)

    def test_pointed_print_needs_line_evidence(self):
        self.page.signals["ocr_pointed_lines"] = {}
        self.check(False, 3)
        self.page.signals["hw_page_manuscript"] = {"confident_lines": 3}
        self.check(True, 3)

    def test_worksheet_uses_existing_score(self):
        self.page.flags.clear()
        self.auto["scores"] = {"rectified": .7}
        self.check(True, None)
        self.auto["scores"] = {"forced": .69}
        self.check(False, None)

    def test_protected_pages_and_earlier_blocks(self):
        self.doc.blocks.append(Block("table", page=1))
        self.check(False)
        self.doc.blocks.pop()
        self.page.page_class = "T4"
        self.check(False)
        self.page.page_class = "T5"
        self.page.signals["form_registration"] = {}
        self.check(False)
        del self.page.signals["form_registration"]
        self.auto["routed"] = True
        self.check(False)
