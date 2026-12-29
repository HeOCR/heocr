"""Recover printed links only in an occupied gap between corroborating contacts."""

import io
import unittest
from unittest.mock import Mock, patch

import heocr
from heocr.ocr.tesseract import OcrResult
from tests.synth.contact_links import ADDRESS, MAIL, PHONE, TEL, strip, vote


class ContactLinksTest(unittest.TestCase):
    def test_default_reader_restores_the_gap_once(self):
        self.extract_strip(False)

    def test_image_only_pdf_with_a_photographic_background(self):
        self.extract_strip(True)

    def extract_strip(self, pdf):
        image, row = strip()
        data = io.BytesIO()
        image.save(data, "PDF" if pdf else "PNG", dpi=(300, 300))
        engine = Mock(lang="heocr_modern_measured", route=None, version="fixture", psm=3)
        engine.recognize.return_value = OcrResult([row])
        engine.recognize_batch.return_value = [vote(), vote(split=True)]
        with (patch("heocr.pdf.reader.engine_for", return_value=engine),
              patch("heocr.ocr.crnn.line_reader_for", return_value=None),
              patch("heocr.pdf.reader._taken_by_camera", return_value=pdf),
              patch("heocr.pdf.reader._reads_photos", return_value=pdf),
              patch("heocr.pdf.reader._photo_in_pdf", return_value=(image, 300 / 72)),
              patch("heocr.pdf.reader._ruled_straight", return_value=False),
              patch("heocr.pdf.reader.short_for_ink", return_value=(False, 0))):
            result = heocr.extract(data.getvalue(), check_numbers=False, ocr_try_turns=False,
                                   ocr_recover_lines=False, ocr_scan_tables=False)
        self.assertEqual(result.text.strip(), f"{ADDRESS} {MAIL} {TEL} {PHONE}")
        self.assertEqual(len(result.blocks[0].lines), 1)
        self.assertIn("ocr_contact_links_recovered", result.pages[0].flags)
        self.assertEqual(result.pages[0].signals["ocr_contact_links_recovered"], 1)
        self.assertEqual(heocr.validate(result.to_dict()), [])

    def review(self, votes, *, strip_options=None, covered=False, numbered=False, inserted=False):
        from heocr.contract import Block, Document, Line
        from heocr.ocr.contact_links import review

        image, row = strip(**(strip_options or {}))
        doc = Document("0" * 64, 0, "pdf", "")
        line = Line(row.text, row.bbox, _inserted=inserted)
        if numbered:
            line.number_boxes = [dict(start=17, end=28, bbox=row.words[-1].bbox)]
        block = Block("text", row.text, lines=[line], ocr={"engine": "tesseract"})
        doc.blocks.append(block)
        if covered:
            doc.blocks.append(Block("text", "Other text", bbox=[230, 60, 550, 80]))
        engine = Mock()
        engine.recognize_batch.return_value = votes
        count, unread = review(doc, engine, image, doc.blocks, [row], 1, 0)
        self.assertEqual(block.text, line.text)
        self.assertEqual(count, sum(not c.isspace() for c in block.text) - sum(not c.isspace() for c in row.text))
        self.assertEqual(unread, len(doc.unread))
        return engine, doc

    def test_do_not_supply_digits_from_the_visible_phone(self):
        other = vote(tel="(TEL:2025550142)")
        for pair in ([vote(), other], [other, other], [vote(), vote(mail="(mailto:news@example.org)")],
                     [vote(split=True), vote(split=True)]):
            with self.subTest():
                engine, doc = self.review(pair)
                engine.recognize_batch.assert_called_once()
                self.assertEqual(doc.blocks[0].text, f"{ADDRESS} {PHONE}")
                self.assertEqual(len(doc.unread), 1)
                self.assertEqual(doc.unread[0].reason, "ocr_contact_link_unread")
                self.assertEqual(doc.unread[0].bbox, [200, 58, 680, 82])

    def test_skip_plain_paper_blank_gaps_and_other_occupants(self):
        for opts in (dict(strip_options={"background": 255}), dict(strip_options={"targets": False}),
                     dict(covered=True), dict(numbered=True), dict(inserted=True)):
            with self.subTest(opts=opts):
                engine, doc = self.review([vote(), vote()], **opts)
                engine.recognize_batch.assert_not_called()
                self.assertEqual(doc.blocks[0].text, f"{ADDRESS} {PHONE}")
                self.assertFalse(doc.unread)

    def test_unconfirmed_web_address_is_located_but_never_written(self):
        from heocr.ocr.tesseract import OcrLine

        upper = [OcrResult([OcrLine(f"https://{word}.example.org", [0, 0, 100, 12])])
                 for word in ("read", "reed")]
        _, doc = self.review([vote(), vote(), *upper], strip_options={"url": True})
        self.assertEqual(doc.blocks[0].text, f"{ADDRESS} {MAIL} {TEL} {PHONE}")
        self.assertEqual(doc.blocks[0].ocr["words"], 4)
        self.assertEqual(len(doc.unread), 1)
        self.assertLessEqual(doc.unread[0].bbox[3], 60)
