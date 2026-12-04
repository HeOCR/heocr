"""Eligibility for the official-layout reference scores."""

from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch


class OfficialLayoutStudyTest(unittest.TestCase):
    def test_bad_note_order_is_excluded_and_archival_ocr_still_scores_order(self):
        scripts = Path(__file__).resolve().parents[1] / "scripts"
        with patch.object(sys, "path", [str(scripts), *sys.path]):
            score_reference = runpy.run_path(str(scripts / "official_layout_study.py"))["score_reference"]
        blocks = [
            {"id": "body", "bbox": [60, 20, 150, 30], "text": "גוף הפסקה"},
            {"id": "note", "bbox": [20, 20, 50, 30], "text": "הערה"},
        ]
        reference = {"blocks": blocks, "reading_order": ["body", "note"]}
        records = [(block["bbox"], block["text"]) for block in blocks]
        unusable = score_reference({**reference, "text_quality": ["unreliable_left_note_order"]}, "", records)
        self.assertFalse(unusable["order_scored"])
        self.assertFalse(unusable["character_scored"])
        self.assertEqual((unusable["adjacent_total"], unusable["characters"]), (0, 0))

        archival = score_reference({**reference, "text_quality": ["ocr_text_layer"]}, "", records)
        self.assertTrue(archival["order_scored"])
        self.assertFalse(archival["character_scored"])
        self.assertEqual((archival["adjacent_correct"], archival["adjacent_total"]), (1, 1))
