import unittest

from PIL import Image, ImageDraw

from heocr.ocr.tesseract import OcrLine, OcrResult, OcrUnavailable, OcrWord
from heocr.pdf.ocrmerged import separate

HEIGHT = 30
LEAN = .012  # the page leans so much, down to the right
PITCH = 46


def word(text, box, confidence=90.0):
    return OcrWord(text, [float(v) for v in box], confidence)


def line(*words):
    boxes = [w.bbox for w in words]
    return OcrLine(" ".join(w.text for w in words), [f(b[k] for b in boxes) for f, k in ((min, 0), (min, 1), (max, 2), (max, 3))],
                   [w.confidence for w in words], words=list(words))


class Engine:
    """Reads the crops it is given, in turn, as the words of ``rows``; each word's place is where the crop's ink is."""

    psm = 3

    def __init__(self, *rows, confidence=88.0):
        self.rows, self.confidence, self.crops = list(rows), confidence, []

    def recognize(self, image, dpi=300, psm=None, thresholding=None):
        self.crops.append(image)
        if not self.rows:
            raise OcrUnavailable("no more")
        box = image.point(lambda v: 255 if v < 150 else 0).getbbox()
        texts = self.rows.pop(0).split()
        step = (box[2] - box[0]) / len(texts)
        return OcrResult([line(*(word(t, (box[2] - (i + 1) * step + 3, box[1], box[2] - i * step - 3, box[3]), self.confidence)
                                 for i, t in enumerate(texts)))])


class MergedRowsTest(unittest.TestCase):
    """A page of leaning rows. The third is short, at the right, and Tesseract took it and the fourth for one line."""

    def setUp(self):
        self.page = Image.new("L", (1300, 620), 250)
        self.draw = ImageDraw.Draw(self.page)
        self.lines = [line(*self.row(k)) for k in range(8) if k not in (2, 3)]
        self.row(2, last=3)
        full = self.row(3)
        # In the page's reading the words where the two rows lie over each other are twice as high, and nonsense.
        self.nonsense = [word(t, (w.bbox[0], w.bbox[1] - PITCH, w.bbox[2], w.bbox[3]), 9.0) for t, w in zip(("ד", "יד", "7"), full)]
        self.kept = full[3:]
        self.lines.insert(2, line(*self.nonsense, *self.kept))

    def row(self, k, last=9):
        words = []
        for i in range(last):
            x1 = 1240 - 130 * i
            y = 60 + PITCH * k + LEAN * (x1 - 650)
            for j in range(4):
                x = x1 - 26 * j
                self.draw.line([(x - 18, y), (x, y), (x, y + HEIGHT)], fill=30, width=6)
            words.append(word("מילה", (x1 - 98, y - 2, x1 + 3, y + HEIGHT)))
        return words

    def separate(self, engine, **options):
        return separate(engine, self.page, OcrResult(self.lines), 300, **options)

    def test_each_row_is_read_by_itself(self):
        engine = Engine("ותשב התער נדנה", "ויהי השלום לא")
        done = self.separate(engine)
        self.assertEqual((done.lines, done.unread, len(engine.crops)), (1, [], 2))
        self.assertEqual(len(done.result.lines), len(self.lines) + 1)
        self.assertEqual([l.text for l in done.result.lines[2:4]],
                         ["ותשב התער נדנה", "ויהי השלום לא " + " ".join(["מילה"] * 6)])
        upper, lower = done.result.lines[2:4]
        self.assertLess(upper.bbox[3] - upper.bbox[1], 1.3 * PITCH)  # the merged words were two rows high
        self.assertEqual(lower.words[3:], self.kept)  # what was read well is not read again
        self.assertLess(upper.words[0].bbox[1], lower.words[0].bbox[1])
        for i in (0, 1, 4, 5):
            self.assertIn(self.lines[i], done.result.lines)

    def test_rows_not_read_surely_are_reported(self):
        rows = "ותשב התער נדנה", "ויהי השלום לא"
        for engine in (Engine(*rows, confidence=30.0), Engine(rows[0]), Engine("7 .", rows[1])):
            done = self.separate(engine)
            self.assertEqual((done.result.lines, done.lines, len(done.unread)), (self.lines, 0, 1))
            x0, y0, x1, y1 = done.unread[0]
            self.assertEqual((x0, x1), (self.nonsense[-1].bbox[0], self.nonsense[0].bbox[2]))
            self.assertLessEqual(y1 - y0, 2.6 * PITCH)

    def test_a_row_that_another_line_holds_is_not_lost(self):
        self.lines.insert(2, line(*self.row(2, last=3)))
        done = self.separate(Engine())
        self.assertEqual((done.result.lines, done.unread), (self.lines, []))

    def test_a_run_does_not_reach_over_a_wide_gap(self):
        far = word("ם", (20, self.nonsense[0].bbox[1], 60, self.nonsense[0].bbox[3]), 9.0)
        self.lines[2] = line(*self.nonsense, far)
        (box,) = self.separate(Engine()).unread
        self.assertEqual(box[0], self.nonsense[-1].bbox[0])

    def test_no_time_left(self):
        engine = Engine()
        self.assertEqual(len(self.separate(engine, stop=lambda: True).unread), 1)
        self.assertEqual(engine.crops, [])

    def untouched(self):
        engine = Engine()
        done = self.separate(engine)
        self.assertEqual((done.result.lines, done.unread, engine.crops), (self.lines, [], []))

    def test_high_words_that_were_read_are_left(self):
        for w in self.nonsense:
            w.confidence = 92.0
        self.untouched()

    def test_large_letters_are_one_row(self):
        """A title's words are high too, and often read badly."""
        left, right = self.nonsense[-1].bbox[0], self.nonsense[0].bbox[2]
        top, bottom = min(w.bbox[1] for w in self.nonsense), max(w.bbox[3] for w in self.nonsense)
        self.draw.rectangle((left - 40, top - 12, 1299, bottom + 10), fill=250)
        for x in range(int(left), int(right) - 50, 70):
            self.draw.line([(x, top + 4), (x + 50, top + 4), (x + 50, bottom - 4)], fill=30, width=12)
        self.untouched()

    def test_points_under_letters_are_no_row(self):
        left, right = int(self.nonsense[-1].bbox[0]), int(self.nonsense[0].bbox[2])
        top = min(w.bbox[1] for w in self.nonsense)
        self.draw.rectangle((left - 40, top - 12, 1299, top + 2 * PITCH + 10), fill=250)
        for x in range(left, right - 30, 40):
            self.draw.line([(x, top + 6), (x + 26, top + 6), (x + 26, top + 6 + HEIGHT)], fill=30, width=7)
            self.draw.ellipse((x + 10, top + HEIGHT + 18, x + 15, top + HEIGHT + 23), fill=30)
        self.untouched()


if __name__ == "__main__":
    unittest.main()
