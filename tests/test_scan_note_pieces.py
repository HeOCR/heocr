"""The scan note route must abstain on ordinary and two-column pages."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from heocr.ocr import pieces, scan_note_order
from heocr.ocr.scan_note_pieces import _possible_margin
from tests.test_ocr_prose_order import row


class ScanNotePiecesTests(unittest.TestCase):
    def test_probe_needs_a_right_margin_beside_sustained_prose(self):
        body = [row("פסקה", 680, y, 16) for y in range(80, 570, 26)]
        notes = [row("הגדרות", 790, y, 1) for y in (110, 265, 425)]
        self.assertTrue(_possible_margin(body + notes, 900, 660))
        self.assertFalse(_possible_margin(body, 900, 660))
        self.assertFalse(_possible_margin(body + notes[:1], 900, 660))
        left = [row("שמאל", 390, y, 15) for y in range(80, 570, 26)]
        right = [row("ימין", 865, y, 15) for y in range(80, 570, 26)]
        self.assertFalse(_possible_margin(left + right, 900, 660))

    def test_gate_needs_agreement_and_preserves_body_sequence(self):
        first = scan_note_order.item([100, 100, 700, 110], "טקסט ראשון", 900, 660, 10)
        second = scan_note_order.item([100, 130, 700, 140], "טקסט שני", 900, 660, 10)
        note = scan_note_order.item([790, 103, 840, 113], "הגדרות", 900, 660, 9)
        units = [first, note, second]
        movable = [False, True, False]

        def logits(features, _):
            note_first = features[:, 0] > .86
            note_second = features[:, len(note)] > .86
            return np.where(note_first, 8, np.where(note_second, -8, 0))

        with patch.object(scan_note_order, "tree_logits", side_effect=logits):
            self.assertEqual(scan_note_order.gated_order(units, {}, movable), [1, 0, 2])
        with patch.object(scan_note_order, "tree_logits", return_value=np.ones(3)):
            self.assertEqual(scan_note_order.gated_order(units, {}, movable), [0, 1, 2])

    def test_a_detector_probe_does_not_change_document_provenance(self):
        doc = SimpleNamespace(_ocr_engines={}, components={}, flags=[])
        with patch("heocr.models.locate"), patch.object(pieces, "Detector") as detector:
            self.assertIs(pieces.detector_for(doc, report=False), detector.return_value)
            self.assertEqual(doc.components, {})
            self.assertEqual(doc.flags, [])
            self.assertIs(pieces.detector_for(doc), detector.return_value)
            self.assertIn("photo_detector:ppocrv5_mobile_det", doc.components)
            detector.assert_called_once()
