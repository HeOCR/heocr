"""The pointed model's frames give marks to the first reading's letters on a page (``crnn.constrained_marks`` around
``constrained_marks.point_letters``): letters never change, right-to-left order, the line gate (invented strings, synthetic
posteriors; no images)."""
import random
import unicodedata
import unittest
from unittest.mock import patch

import numpy as np

from heocr.ocr import crnn
from heocr.ocr.bidi import _reorder
from heocr.ocr.crnn import _strip_marks, constrained_marks

ALPHABET = tuple("אבגדהוזחטיךכלםמןנסעףפץצקרשת ,.-()0123456789AB"
                 "\u05b0\u05b1\u05b2\u05b3\u05b4\u05b5\u05b6\u05b7\u05b8\u05b9\u05ba\u05bb\u05bc\u05be\u05c1\u05c2\u05c7")
CLASS = {char: k for k, char in enumerate(ALPHABET, 1)}


def frames_of(visual, sure=0.9, gaps=1, skip=""):
    """Peaky CTC log-probabilities for a model that writes ``visual`` (left to right, marks before their letter): each
    character one frame at ``sure``, with ``gaps`` blank frames between. Characters in ``skip`` are not written."""
    rows = []

    def frame(cls, p):
        row = np.full(len(ALPHABET) + 1, (1 - p) / len(ALPHABET))
        row[cls] = p
        rows.append(row)

    for _ in range(gaps):
        frame(0, sure)
    for char in visual:
        if char in skip:
            continue
        frame(CLASS[char], sure)
        for _ in range(gaps):
            frame(0, sure)
    return np.log(np.array(rows))


def model_view(pointed):
    """What the model writes for a logical pointed line: the trainer's label order (bidi without L3: marks reversed with
    their letter, so before it)."""
    return _reorder(unicodedata.normalize("NFD", pointed), True, pair_brackets=False, base_first=False)[0]


def canonical(text):
    """Marks on each letter in canonical order, as the decoding writes them."""
    return unicodedata.normalize("NFD", text)


class ConstrainedMarksTest(unittest.TestCase):
    def decode(self, first, pointed, **options):
        return constrained_marks(first, frames_of(model_view(pointed), **options), ALPHABET)

    def test_marks_go_onto_the_first_readings_letters(self):
        pointed = "שָׁלוֹם עֲלֵיכֶם, 12 AB"
        first = _strip_marks(pointed)
        out = self.decode(first, pointed)
        self.assertTrue(out.taken)
        self.assertEqual(canonical(out.text), canonical(pointed))
        self.assertEqual(_strip_marks(out.text), first)
        self.assertEqual(out.marks, len(canonical(pointed)) - len(first))

    def test_right_to_left_order(self):
        # Marks are read before each letter in frame order: a mirrored reading would put them on the wrong letters.
        pointed = "בָּא גִּיל"
        self.assertEqual(model_view(pointed)[:5], "לי\u05bc\u05b4ג")  # the line's end first, and the marks before their letter
        out = self.decode("בא גיל", pointed)
        self.assertEqual(canonical(out.text), canonical(pointed))
        mixed = "סֵפֶר (2026) AB גַּן"
        self.assertEqual(canonical(self.decode(_strip_marks(mixed), mixed).text), canonical(mixed))

    def test_letters_never_change(self):
        out = self.decode("הילד הלך לגן", "הַיֶּלֶד הָלַךְ לַגַּן")
        self.assertEqual(_strip_marks(out.text), "הילד הלך לגן")
        # The model sees another letter in one place: that letter gets no marks, the rest do, the letters stay.
        out = self.decode("הילד הלך לגן", "הַיֶּלֶד הָלַךְ לַבַּן")
        self.assertTrue(out.taken)
        self.assertEqual(_strip_marks(out.text), "הילד הלך לגן")
        self.assertEqual(canonical(out.text), canonical("הַיֶּלֶד הָלַךְ לַגן"))

    def test_a_weak_alignment_leaves_the_line(self):
        for first in ("זה טקסט אחר לגמרי", "קקקק קקק"):
            with self.subTest(first=first):
                out = self.decode(first, "הַיֶּלֶד הָלַךְ לַגַּן")
                self.assertFalse(out.taken)
                self.assertEqual(out.text, first)
        out = self.decode("הילד הלך לגן", "הַיֶּלֶד הָלַךְ לַגַּן", sure=0.3)  # every frame unsure
        self.assertFalse(out.taken)
        self.assertLess(out.score, crnn.LINE_ALIGN_MIN)
        self.assertEqual(constrained_marks("הילד", frames_of("ה", gaps=0), ALPHABET).text, "הילד")  # no path

    def test_first_reading_marks_are_replaced_where_the_line_aligns(self):
        self.assertEqual(canonical(self.decode("הַילד", "הֶיֶלֶד").text), canonical("הֶיֶלֶד"))
        self.assertEqual(self.decode("הַילד", "קקקק").text, "הַילד")  # left: its own marks stay
        # A letter the model does not see gets no marks, its own as first read included.
        self.assertEqual(canonical(self.decode("הילדִים בגן", "הֶיֶלֶקִים בַּגַּן").text), canonical("הֶיֶלֶדים בַּגַּן"))

    def test_characters_the_model_cannot_write_are_kept_and_skipped(self):
        pointed = "בַּיִת X1 שָׁלוֹם"
        out = self.decode(_strip_marks(pointed), pointed.replace("X", ""))
        self.assertTrue(out.taken)
        self.assertEqual(canonical(out.text), canonical(pointed))

    def test_a_space_or_sign_the_model_does_not_write(self):
        pointed = "בַּיִת, גָּדוֹל"
        out = constrained_marks(_strip_marks(pointed), frames_of(model_view(pointed), skip=", "), ALPHABET)
        self.assertEqual(canonical(out.text), canonical(pointed))

    def test_marks_need_the_mark_minimum_and_a_legal_stack(self):
        bet, patah, qamats, dagesh, shin_dot = CLASS["ב"], CLASS["\u05b7"], CLASS["\u05b8"], CLASS["\u05bc"], CLASS["\u05c1"]

        def line(*rows):
            out = []
            for row in rows:
                p = np.full(len(ALPHABET) + 1, 1e-4)
                for cls, value in row.items():
                    p[cls] = value
                out.append(p / p.sum())
            return np.log(np.array(out))

        weak = line({0: 0.9}, {patah: 0.4, 0: 0.6}, {bet: 0.95}, {0: 0.9})
        self.assertEqual(constrained_marks("ב", weak, ALPHABET).text, "ב")
        two = line({0: 0.9}, {patah: 0.6, 0: 0.4}, {qamats: 0.8, 0: 0.2}, {dagesh: 0.9}, {bet: 0.95}, {0: 0.9})
        with patch.object(crnn, "POINTED_MARK_MIN", 0.5):
            self.assertEqual(constrained_marks("ב", two, ALPHABET).text, canonical("בָּ"))  # the surer vowel, and the dagesh
        with patch.object(crnn, "POINTED_MARK_MIN", 0.85):
            self.assertEqual(constrained_marks("ב", two, ALPHABET).text, canonical("בּ"))  # the vowel under the minimum
        dot = line({0: 0.9}, {shin_dot: 0.9}, {bet: 0.95}, {0: 0.9})
        self.assertEqual(constrained_marks("ב", dot, ALPHABET).text, "ב")  # a shin dot only on shin

    def test_letters_never_change_on_any_input(self):
        rng = random.Random(7)
        pool = "אבגדהוזחטיכלמנסעפצקרשת   ,.-()012AB\u05bc\u05b7\u05b8\u05b4X"
        for _ in range(300):
            first = "".join(rng.choice(pool) for _ in range(rng.randint(1, 25)))
            frames = np.log(np.random.default_rng(rng.randint(0, 10 ** 6)).dirichlet([0.2] * (len(ALPHABET) + 1),
                                                                                  size=rng.randint(1, 90)))
            out = constrained_marks(first, frames, ALPHABET)
            self.assertEqual(_strip_marks(out.text), _strip_marks(first))
            if not out.taken:
                self.assertEqual(out.text, first)

    def test_marks_onto_keeps_first_vowels_only_on_wholly_bare_words(self):
        class Pointed:
            alphabet = ALPHABET

            def frames_many(self, crops, convention_evidence=None):
                return [frames_of(model_view(text), sure=sure) for text, sure in crops]

        first = "זה הַסֵּפֶר שֶׁלָּנוּ"
        crops = [("זה הספר שֶלנו", 0.99), ("זה הספר שֶלנו", 0.7)]
        out, _ = crnn.marks_onto(Pointed(), crops, [first, first])
        self.assertEqual(out, ["זה הַסֵּפֶר שֶלנו", "זה הספר שֶלנו"])

    def test_keeping_vowels_requires_identical_text_and_a_run_of_vowels(self):
        keep = crnn._keep_vowelled_words
        first = "זה  (הַסֵּפֶר),\tפה"
        bare = "זה  (הספר),\tפה"
        self.assertEqual(keep(first, bare), first)
        for other in ("זה  (הספל),\tפה", "זה  (הספר),\tשם", "זה  (הספר)\tפה", "זה (הספר),\tפה",
                      "זה  (הסֵפר),\tפה", "זה  (הספר),\tפה 7"):
            with self.subTest(other=other):
                self.assertEqual(keep(first, other), other)
        for hint in ("הסּפר", "הַסֵפר", "הַסֵּפֶר־שם", "הַסֵּפֶר7", "הַסֵּפֶר ִ פה", "סֵפֶר", "ִהַסֵּפֶר"):
            with self.subTest(hint=hint):
                self.assertEqual(keep(hint, _strip_marks(hint)), _strip_marks(hint))

    def test_marks_onto_counts(self):
        class Pointed:
            alphabet = ALPHABET

            def frames_many(self, crops, convention_evidence=None):
                return [frames_of(model_view(text)) for text in crops]

        texts = ["הילד הלך", "זה אחר", "", "12"]
        out, counts = crnn.marks_onto(Pointed(), ["הַיֶּלֶד הָלַךְ", "קקק קקק", "", "12"], texts)
        self.assertEqual(out[1:], texts[1:])
        self.assertEqual(canonical(out[0]), canonical("הַיֶּלֶד הָלַךְ"))
        self.assertEqual((counts["lines_constrained"], counts["lines_left"], counts["marks_added"]), (1, 3, 7))
        self.assertLess(counts["mean_align"], 0)


if __name__ == "__main__":
    unittest.main()
