import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from heocr.contract import Block, Line
from heocr.ocr.crnn import LineReading
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrUnavailable, OcrWord
from heocr.pdf.ocrmerged import _report, find, separate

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

    def separate(self, engine, tail=None, **options):
        """The page's finished lines, with ``tail`` for the merged line's text beside the run, and what the step did to them."""
        result = OcrResult(self.lines)
        self.finished = [Line(l.text, [v * 72 / 300 for v in l.bbox]) for l in self.lines]
        self.finished[2].text = "גדנרא נדנה " + (tail or " ".join(w.text for w in self.kept))
        self.block = Block("text", "\n".join(l.text for l in self.finished), source="ocr", lines=list(self.finished))
        self.before = [l.text for l in self.finished]
        records = {id(l): reading for l, reading in zip(self.finished, self.lines)}
        return separate(engine, self.page, find(self.page, result), [self.block], records, 300, **options)

    def texts(self):
        self.assertEqual(self.block.text, "\n".join(l.text for l in self.block.lines))
        return [l.text for l in self.block.lines]

    def test_each_row_is_read_by_itself(self):
        engine = Engine("ותשב התער נדנה", "ויהי השלום לא")
        done = self.separate(engine)
        self.assertEqual((done.lines, done.unread, len(engine.crops), len(done.words)), (1, [], 2, 6))
        self.assertEqual(self.texts(), [*self.before[:2], "ותשב התער נדנה", "ויהי השלום לא " + " ".join(["מילה"] * 6),
                                        *self.before[3:]])
        upper, lower = self.block.lines[2:4]
        self.assertLess(upper.bbox[3] - upper.bbox[1], 1.3 * PITCH * 72 / 300)  # the merged words were two rows high
        self.assertLess(upper.bbox[1], lower.bbox[1])
        self.assertIs(lower, self.finished[2])  # the row with the words beside the run keeps what is noted on the line
        count = [sum(len(w) for text in texts for w in text.split()) for texts in (self.before, self.texts())]
        self.assertEqual(done.characters, count[1] - count[0])

    def test_words_beside_the_run_keep_their_finished_text(self):
        """Later steps correct a line's words. What they made of the words outside the overlap stays, letter for letter."""
        done = self.separate(Engine("ותשב התער נדנה", "ויהי השלום לא"), tail="מילת מילה, מולה מילה 1828 מילה")
        self.assertEqual(done.lines, 1)
        self.assertEqual(self.texts()[3], "ויהי השלום לא מילת מילה, מולה מילה 1828 מילה")

    def test_a_finished_line_that_does_not_match_is_left(self):
        for tail in ("שונה לגמרי כאן", "ארבע אחרות שם פה כן לא"):
            done = self.separate(Engine("ותשב התער נדנה", "ויהי השלום לא"), tail=tail)
            self.assertEqual((self.texts(), done.lines, len(done.unread)), (self.before, 0, 1))

    def test_the_line_model_gives_the_letters(self):
        class Reader:
            texts = ["ותשב התער נדנה.", "ויהי השלום"]

            def read_many(self, crops):
                return [LineReading(self.texts.pop(0)) for _ in crops]

        self.separate(Engine("ותשב התער גדנה", "ויטי השלום לא"), reader=Reader())
        self.assertEqual(self.texts()[2:4], ["ותשב התער נדנה.", "ויהי השלום לא " + " ".join(["מילה"] * 6)])

    def test_rows_not_read_surely_are_reported(self):
        rows = "ותשב התער נדנה", "ויהי השלום לא"
        for engine in (Engine(*rows, confidence=30.0), Engine(rows[0]), Engine("7 .", rows[1])):
            done = self.separate(engine)
            self.assertEqual((self.texts(), done.lines, len(done.unread)), (self.before, 0, 1))
            x0, y0, x1, y1 = done.unread[0]
            self.assertAlmostEqual(x0, self.nonsense[-1].bbox[0], delta=3)
            self.assertAlmostEqual(x1, self.nonsense[0].bbox[2], delta=3)
            self.assertTrue(1.5 * PITCH < y1 - y0 <= 2.6 * PITCH, (y0, y1))

    def only_the_lower_row(self, done):
        self.assertEqual((self.texts(), len(done.unread)), (self.before, 1))
        _, y0, _, y1 = done.unread[0]
        rows = [60 + PITCH * k + LEAN * 410 for k in (2, 3)]  # the tops of the two rows at the right, where they lie over each other
        self.assertTrue(rows[0] + HEIGHT < y0 < rows[1] and rows[1] + HEIGHT < y1 < rows[1] + PITCH + HEIGHT, (rows, y0, y1))

    def test_a_row_that_another_line_holds_is_not_lost(self):
        """The other row still is: its place alone is reported."""
        self.lines.append(line(*self.row(2, last=3)))
        self.only_the_lower_row(self.separate(Engine()))

    def test_nothing_is_reported_when_other_lines_hold_both_rows(self):
        self.lines += [line(*self.row(2, last=3)), line(*self.row(3, last=3))]
        done = self.separate(Engine())
        self.assertEqual((self.texts(), done.unread), (self.before, []))

    def test_a_row_that_the_run_holds_is_not_lost(self):
        """The words of the run are as high as two rows, but they are the reading of the upper one."""
        for w, text in zip(self.nonsense, ("ותשב", "התער", "גדנה")):
            w.text = text
        self.only_the_lower_row(self.separate(Engine("ותשב התער נדנה", "ויהי השלום לא", confidence=50.0)))

    def rule_for_a_row(self, k):
        """Where the rows lie over each other, a leaning rule stands in place of row ``k``."""
        left, right = self.nonsense[-1].bbox[0] - 4, self.nonsense[0].bbox[2] + 4
        top, middle = 60 + PITCH * k, HEIGHT / 2
        lean = [LEAN * (x - 650) for x in (left, right)]
        self.draw.polygon([(left, top + lean[0] - 6), (right, top + lean[1] - 6), (right, top + lean[1] + HEIGHT + 4),
                           (left, top + lean[0] + HEIGHT + 4)], fill=250)
        self.draw.line([(left + 4, top + lean[0] + middle), (right - 4, top + lean[1] + middle)], fill=30, width=round(.7 * HEIGHT))
        for w in self.nonsense:  # the other row is in heavy print, as dense as a rule almost
            for j in range(4):
                x, y = w.bbox[2] - 3 - 26 * j, w.bbox[3] - HEIGHT
                self.draw.rectangle((x - 18, y, x, y + HEIGHT), fill=30)

    def test_a_rule_is_no_row(self):
        self.rule_for_a_row(2)
        self.only_the_lower_row(self.separate(Engine("—", "ויהי השלום לא", confidence=50.0)))

    def test_a_row_beside_a_rule_is_reported_if_nothing_is_read_in_it(self):
        self.rule_for_a_row(2)
        self.only_the_lower_row(self.separate(Engine("—", ". ,", confidence=50.0)))

    def test_a_row_that_the_finished_line_says_is_not_lost(self):
        """A later step read the line again and got the lower row; the words of the first reading are still nonsense."""
        done = self.separate(Engine("ותשב התער גדנה", "ויהי השלום לא", confidence=50.0), tail="ויהי השלוס לא מילה מילה")
        (box,) = done.unread
        self.assertLess(box[3] - box[1], 1.5 * PITCH)
        self.assertLess(box[1], 60 + 2 * PITCH + LEAN * 410)  # it is the upper row

    def test_nonsense_that_is_like_nonsense_in_the_text_does_not_count_as_read(self):
        done = self.separate(Engine("בב ב ה", "בב ב ה", confidence=30.0), tail="בב ב ה מילה מילה")
        (box,) = done.unread
        self.assertGreater(box[3] - box[1], 1.5 * PITCH)

    def test_a_smeared_row_without_gaps_is_reported_if_letters_are_read_in_it(self):
        self.rule_for_a_row(2)
        (box,) = self.separate(Engine("שלטון האב", "ויהי השלום לא", confidence=50.0)).unread
        self.assertGreater(box[3] - box[1], 1.5 * PITCH)

    def test_a_place_in_two_lines_is_reported_once(self):
        places = []
        for box in ([10, 10, 90, 30], [8, 9, 100, 31], [12, 11, 80, 29], [8, 60, 100, 82]):
            _report(places, box)
        self.assertEqual(places, [[8, 9, 100, 31], [8, 60, 100, 82]])

    def test_letters_without_their_uprights_are_one_row(self):
        """The scan has kept only the tops and the feet of the letters, on the whole page."""
        self.draw.rectangle((0, 0, 1300, 620), fill=250)
        for y in range(28, 600, 75):
            for x in range(40, 1240, 40):
                self.draw.line([(x, y), (x + 26, y)], fill=30, width=11)
                self.draw.line([(x, y + 27), (x + 26, y + 27)], fill=30, width=11)
        left, right = self.nonsense[-1].bbox[0], self.nonsense[0].bbox[2]
        for w in self.nonsense:
            w.bbox[1], w.bbox[3] = 28 + 150 - 12.0, 28 + 150 + 27 + 18.0
        for one in self.lines:  # the page's other lines are level too
            for w in one.words:
                if w not in self.nonsense:
                    w.bbox[1:] = [one.bbox[1], w.bbox[2], one.bbox[1] + HEIGHT]
        self.assertEqual(find(self.page, OcrResult(self.lines)), [])
        with patch("heocr.pdf.ocrmerged._halves", return_value=False):
            self.assertEqual([one.box[::2] for one in find(self.page, OcrResult(self.lines))], [[left, right]])

    def test_a_run_does_not_reach_over_a_wide_gap(self):
        far = word("ם", (20, self.nonsense[0].bbox[1], 60, self.nonsense[0].bbox[3]), 9.0)
        self.lines[2] = line(*self.nonsense, far)
        (box,) = self.separate(Engine()).unread
        self.assertAlmostEqual(box[0], self.nonsense[-1].bbox[0], delta=3)

    def test_no_time_left(self):
        engine = Engine()
        self.assertEqual(len(self.separate(engine, stop=lambda: True).unread), 1)
        self.assertEqual(engine.crops, [])

    def untouched(self):
        engine = Engine()
        done = self.separate(engine)
        self.assertEqual((self.texts(), done.unread, engine.crops), (self.before, [], []))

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
