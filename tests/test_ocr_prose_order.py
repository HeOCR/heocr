import unittest
from unittest.mock import Mock

from PIL import Image, ImageDraw

from heocr.ocr.prose import column_order, margin_headings, reread_split_columns
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord


def row(label, x, y, count=6):
    words = [OcrWord(text, [x - i * 27, y, x + 24 - i * 27, y + 10], 94)
             for i, text in enumerate([label] + ["מילים"] * (count - 1))]
    return join(words)


def join(words):
    return OcrLine(" ".join(w.text for w in words),
                   [min(w.bbox[0] for w in words), min(w.bbox[1] for w in words),
                    max(w.bbox[2] for w in words), max(w.bbox[3] for w in words)],
                   [w.confidence for w in words], words=words)


class ProseOrderTests(unittest.TestCase):
    def test_reads_plain_columns_below_shared_heading(self):
        image = Image.new("L", (700, 640), 255)
        right = [row("ימין", 600, y) for y in range(70, 400, 23)]
        left = [row("שמאל", 275, y) for y in range(78, 408, 23)]
        heading = row("כותרת", 550, 40, 15)
        lines = [heading, *(l for pair in zip(left, right) for l in pair)]
        ordered = column_order(image, lines)
        self.assertIsNotNone(ordered)
        self.assertEqual([l.text for l in ordered], [l.text for l in [heading, *right, *left]])
        self.assertIsNone(column_order(image, [heading, *right, *left]))
        self.assertIsNone(column_order(image, right))
        compact = [heading, *(l for pair in zip(left[:9], right[:9]) for l in pair)]
        self.assertIsNone(column_order(image, compact))
        ImageDraw.Draw(image).line((300, 82, 435, 82), width=10, fill=0)
        self.assertIsNone(column_order(image, lines))

    def test_splits_word_groups_only_at_two_continuous_gutters(self):
        image = Image.new("L", (720, 640), 255)
        rows = [[row(label, x, y) for label, x in (("ימין", 650), ("אמצע", 410), ("שמאל", 170))]
                for y in range(80, 530, 23)]
        fused = [join([w for cell in band for w in cell.words]) for band in rows]
        indexed = [l.text for lane in zip(*rows) for l in lane]
        ordered = column_order(image, fused)
        self.assertIsNotNone(ordered)
        self.assertEqual([l.text for l in ordered], indexed)
        self.assertCountEqual([id(w) for l in fused for w in l.words], [id(w) for l in ordered for w in l.words])

    def test_three_confirmed_crops_can_recover_an_edge_word(self):
        image = Image.new("L", (720, 640), 255)
        rows = [[row(label, x, y) for label, x in (("ימין", 650), ("אמצע", 410), ("שמאל", 170))]
                for y in range(80, 530, 23)]
        columns = [list(col) for col in zip(*rows)]
        fused = [join([w for cell in band for w in cell.words]) for band in rows]
        first = columns[0][0]
        origin = (505, 75)
        words = [OcrWord(w.text, [v - origin[j % 2] for j, v in enumerate(w.bbox)], 96)
                 for w in first.words]
        added = OcrWord("וכן", [170, 5, 177, 15], 96)
        engine = Mock()
        engine.recognize.side_effect = [OcrResult([join([added, *words])]), OcrResult([]), OcrResult([])]
        self.assertEqual(reread_split_columns(image, fused, columns, engine, 150, lambda: False), 1)
        self.assertEqual(engine.recognize.call_count, 3)
        self.assertEqual(columns[0][0].text, "וכן " + first.text)
        self.assertEqual(reread_split_columns(image, fused, columns, engine, 150, lambda: False,
                                               exclude=[(500, 90, 700, 200)]), 0)

    def test_preserves_short_tabular_rows(self):
        image = Image.new("L", (700, 640), 255)
        lines = [row("1250" if x == 550 else "סכום", x, y, 3)
                 for y in range(60, 390, 22) for x in (550, 285)]
        self.assertIsNone(column_order(image, lines))

    def test_attaches_recurring_margin_headings_above_their_body(self):
        body = [row("פסקה", 590, y, 18) for y in range(40, 500, 25)]
        notes = [row("הגדרות", 83, y + 2, 1) for y in (115, 215, 315)]
        ordered = margin_headings([*body, *notes], 680, 700)
        self.assertIsNotNone(ordered)
        for note in notes:
            i = next(i for i, l in enumerate(ordered) if note.bbox == l.bbox)
            self.assertEqual(ordered[i + 1].bbox[1], note.bbox[1] - 2)
        self.assertIsNone(margin_headings(body + notes[:1], 680, 700))
        for line in body[:2]:
            line.text += " 2,000 3,500"
        self.assertIsNone(margin_headings(body + notes, 680, 700))
