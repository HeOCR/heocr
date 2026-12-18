"""The ordinary read wins, but can miss an entire indented row."""
import unittest
from copy import deepcopy
from unittest.mock import patch

from heocr.contract import Document
from heocr.ocr.verse import recover
from heocr.pdf import reader
from tests.synth.inset_verse import VERSE, page


class InsetVerseTest(unittest.TestCase):
    def read_page(self, confidence=79, turn=None):
        ordinary, pieces, record = page()
        doc = Document("0" * 64, 1, "png", "synthetic", _photo=True, _ocr_settings={"photo_pieces": True})

        def alternate(*args, **kwargs):
            doc.blocks.extend(pieces)
            doc.pages.append(deepcopy(record))
            return confidence, turn

        def whole(*args, **kwargs):
            doc.blocks.extend(ordinary)
            doc.pages.append(record)

        with (patch.object(reader, "_ocr_photo_pieces", alternate),
              patch.object(reader, "_ocr_page_ordinary", whole)):
            reader._ocr_page_as_found(doc, 0, None, 280, 455, "scan", {}, None, [], None, turn=None)
        return doc, pieces, record

    def test_weak_or_rotated_alternates_do_not_fill_gaps(self):
        for confidence, turn in ((40, None), (79, (90, None, None))):
            with self.subTest(confidence=confidence, turn=turn):
                doc, _, record = self.read_page(confidence, turn)
                self.assertEqual([line.text for b in doc.blocks for line in b.lines], [VERSE[0], VERSE[2], VERSE[4]])
                self.assertNotIn("ocr_verse_recovered", record.flags)

    def test_recover_between_and_within_blocks_at_page_selection(self):
        doc, pieces, record = self.read_page()
        self.assertEqual([b.text for b in doc.blocks], ["\n".join(VERSE[:2]), "\n".join(VERSE[2:])])
        self.assertEqual(doc.blocks[0].bbox, [40, 145, 205, 176])
        self.assertEqual(doc.blocks[0].lines[1].bbox, pieces[0].lines[1].bbox)
        self.assertEqual([line.text for b in doc.blocks for line in b.lines if "ocr_verse_recovered" in line.flags],
                         [VERSE[1], VERSE[3]])
        self.assertFalse(pieces[0].lines[1].flags)
        self.assertEqual(record.signals["ocr_verse_recovered"], 2)
        self.assertIn("ocr_short_for_ink", record.flags)
        self.assertEqual(record.coverage["chars_ocr"], sum(not c.isspace() for text in VERSE for c in text))
        for b in doc.blocks:
            self.assertIn("ocr_verse_recovered", b.flags)
            self.assertIsNone(b.ocr["mean_confidence"])
            self.assertEqual(b.ocr["words"], len(b.text.split()))

    def test_centred_lines_keep_the_winners_spelling_and_recovery_is_idempotent(self):
        blocks, pieces, record = page(((0, 1, 3, 4),), scale=2, centred=True)
        pieces[0].lines[1].text += "!"
        recover(blocks, pieces, record)
        self.assertEqual(blocks[0].text, "\n".join(VERSE))
        again = deepcopy((blocks, record))
        recover(blocks, pieces, record)
        self.assertEqual((blocks, record), again)

    def test_separate_gaps_are_checked_independently(self):
        blocks, pieces, record = page()
        # The second proposal belongs to a different column.
        pieces[0].lines[3].bbox[0:3:2] = [190, 275]
        recover(blocks, pieces, record)
        self.assertEqual([row.text for b in blocks for row in b.lines], [VERSE[i] for i in (0, 1, 2, 4)])
        self.assertEqual(record.signals["ocr_verse_recovered"], 1)
        self.assertEqual(blocks[1].ocr["mean_confidence"], 95)

    def test_do_not_guess_in_ambiguous_layouts(self):
        for case in ("complete", "no warning", "table", "other column", "wrong words", "overlap", "two candidates",
                     "repeated anchor", "unpointed", "number", "moved block", "line order", "irregular step",
                     "two missing", "no top", "no bottom"):
            with self.subTest(case=case):
                groups = {"complete": (0, 1, 2, 3, 4), "two missing": (0, 1, 4),
                          "no top": (1, 2, 3, 4), "no bottom": (0, 1, 2, 3)}
                blocks, pieces, record = page((groups.get(case, (0, 1, 3, 4)),))
                lines = pieces[0].lines
                if case == "no warning":
                    record.flags.clear()
                if case == "table":
                    blocks[0].kind = "table"
                if case == "other column":
                    lines[2].bbox[0:3:2] = [190, 275]
                if case == "wrong words":
                    lines[3].text = VERSE[0]
                if case == "overlap":
                    blocks[0].lines[1].bbox[3] += 14
                if case == "two candidates":
                    pieces.append(deepcopy(pieces[0]))
                if case == "repeated anchor":
                    lines[2].text = VERSE[1]
                if case == "unpointed":
                    lines[2].text = "פסקה אחרת לגמרי"
                if case == "number":
                    lines[2].text += " 42"
                if case == "moved block":
                    blocks[0].text += "!"
                if case == "irregular step":
                    lines[2].bbox[1::2] = [183, 197]
                if case == "line order":
                    blocks[0].lines.reverse()
                original = deepcopy((blocks, record))
                recover(blocks, pieces, record)
                self.assertEqual((blocks, record), original)
