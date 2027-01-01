"""A notebook and a response sheet can find the same writing. Invented bands and scores only."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from heocr import handwriting_page as page
from heocr.handwriting_compete import Evidence, notebook_rows
from heocr.handwriting_ruled import RuledSegmenter
from heocr.ocr import writing_ink
from heocr.ocr.handwriting_reader import HandwritingLineReader


def band(y, left=0, right=199, rise=0):
    top = ((left, y), (right, y + rise))
    bottom = tuple((x, t + 20) for x, t in top)
    return page.TextLine(bottom, top + bottom[::-1])


class FakeReader(HandwritingLineReader):
    lines_at_once = 1

    def __init__(self):
        self.calls = []

    def read(self, image, *, observe_ctc=None):
        self.calls.append(image.width)
        if observe_ctc:
            observe_ctc(np.log([[.8, .2]]))
        return ("שורת מחברת" if image.width < 200 else "שורת טופס"), .6


class NotebookReuse(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("L", (200, 240), 255)
        self.lines = [band(y) for y in range(10, 220, 35)]
        self.model = FakeReader()
        self.seg = RuledSegmenter()
        self.seg.segment = lambda image: self.lines
        cfg = page.HandwritingPageConfig("ruled", mode="competing", rectify=True)
        self.reader = page.HandwritingPageReader(cfg, self.seg, self.model)
        self.doc = SimpleNamespace(_hw_diagnostics={0: {"projection": 0}}, _hw_page_auto=self.reader, _hw_kept=None, _deadline=None)

    def refuse(self, phone=True):
        # A missing row in the middle must not shift later readings up by one.
        notes = [band(y + 2, 25, 175) for y in range(10, 220, 35) if y != 80]
        with (patch.object(page, "_phone", object() if phone else None),
              patch("heocr.handwriting_notebook.notebook_lines", return_value=notes)):
            self.assertFalse(page.read_notebook(self.doc, self.image, SimpleNamespace(index=0, page_class="T5"), 1, self.reader))
        self.assertEqual(self.model.calls, [151] * 5)

    def compete(self, image, model=None):
        evidence = Evidence(model or self.model)
        trial = replace(self.reader, config=replace(self.reader.config, rectify=False), reader=evidence)
        status, lines = trial.read(self.doc, image)
        self.assertEqual(status, "hw_page_lines")
        self.assertEqual(len(evidence.entropy), len(self.lines))
        self.assertEqual([line.bbox for line in lines], [page._bbox(line, self.image.size) for line in self.lines])
        return [line.text for line in lines]

    def test_partial_match_retains_entropy_order_and_new_boxes(self):
        self.refuse()
        texts = ["שורת מחברת"] * 6
        texts[2] = "שורת טופס"
        self.assertEqual(self.compete(self.image), texts)
        self.assertEqual(self.model.calls, [151] * 5 + [200])
        self.assertEqual(self.compete(self.image), texts)
        self.assertEqual(len(self.model.calls), 6)

    def test_changed_image_reads_independently(self):
        self.refuse()
        image = self.image.copy()
        image.putpixel((0, 0), 0)
        self.assertEqual(self.compete(image), ["שורת טופס"] * 6)

    def test_changed_model_reads_independently(self):
        self.refuse()
        self.assertEqual(self.compete(self.image, FakeReader()), ["שורת טופס"] * 6)

    def test_desktop_reads_independently(self):
        self.refuse(phone=False)
        self.assertIsNone(self.doc._hw_kept)
        self.assertEqual(self.compete(self.image), ["שורת טופס"] * 6)

    def test_no_reuse_without_complete_evidence(self):
        normal = self.model.read
        self.model.read = lambda crop, **kw: normal(crop)
        self.refuse()
        self.assertIsNone(self.doc._hw_kept)

    def test_vote_bound_includes_promotions(self):
        # Even if the reader is confident on precisely the rows needed for a majority.
        for yes in (0, 1, 2, 3):
            for room in range(yes, 7):
                votes = [writing_ink.YES] * yes + [writing_ink.MAYBE] * (room - yes)
                with (patch.object(writing_ink, "judge", side_effect=votes),
                      patch.object(writing_ink, "letter_places", return_value=writing_ink.MIN_LETTERS)):
                    found = sum(writing_ink.rows_can_be_handwriting(self.lines[:room]))
                if yes <= 2:
                    self.assertLess(found, 5)
                elif room == 5:
                    self.assertEqual(found, 5)

    def test_possible_majority_requires_the_original_readings(self):
        self.refuse()
        with (patch("heocr.ocr.writing_ink.can_be_handwriting", side_effect=[True, False, True, False, True]),
              patch.object(self.model, "read", return_value=("שורת טופס", .95)) as read):
            trial = replace(self.reader, config=replace(self.reader.config, rectify=False), reader=Evidence(self.model))
            _, found = trial.read(self.doc, self.image)
            self.assertEqual(len(found), 6)
            self.assertEqual(read.call_count, 6)

    def test_only_reuse_after_a_win_becomes_impossible(self):
        self.refuse()
        with patch("heocr.ocr.writing_ink.can_be_handwriting", return_value=True):
            # Two weak readings leave only four possible votes. The third row has no match.
            self.assertEqual(self.compete(self.image), ["שורת טופס"] * 3 + ["שורת מחברת"] * 3)

    def test_split_merged_blank_and_different_slope(self):
        def matches(notes, targets):
            readings = [(page.LineReading(line, text, .6), .2) for line, text in notes]
            return notebook_rows(self.image, self.seg, targets, readings, lambda: False)[0]

        row = band(10, 25, 175)
        self.assertFalse(matches([(row, "א")], [band(10), band(12)]))
        self.assertFalse(matches([(band(10, 10, 80), "א"), (band(10, 90, 160), "ב")], [band(10)]))
        self.assertFalse(matches([(row, "")], [band(10)]))
        self.assertFalse(matches([(row, "א")], [band(10, rise=20)]))
        self.assertFalse(matches([(row, "א")], [band(10, right=150)]))

    def test_no_reuse_on_rectification(self):
        self.refuse()
        trial = replace(self.reader, reader=Evidence(self.model))
        with patch.object(trial, "_flat_read", return_value=None):
            _, lines = trial.read(self.doc, self.image)
        self.assertEqual([line.text for line in lines], ["שורת טופס"] * 6)

    def test_progress_and_limit_still_apply_to_reused_rows(self):
        self.refuse()
        evidence = Evidence(self.model)
        evidence.notebook = next(iter(self.doc._hw_kept.values()))
        progress = []
        found = page.read_lines(self.image, self.seg, evidence,
                                count=lambda total: progress.append, stop=lambda: len(progress) > 2)
        self.assertEqual(progress, [0, 1, 2])
        self.assertEqual(len(found.lines), 2)
        self.assertEqual(found.lines_unread_time, self.lines[2:])
        self.assertEqual(len(self.model.calls), 5)
