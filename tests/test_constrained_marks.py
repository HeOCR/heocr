import unicodedata
import unittest

import numpy as np

from heocr.ocr.constrained_marks import legal_marks, point_letters, strip_marks

LETTERS = "אבגדהוזחטיךכלםמןנסעףפץצקרשת"
MARKS = "".join(chr(c) for c in (*range(0x5B0, 0x5BE), 0x5BF, 0x5C1, 0x5C2, 0x5C7))
ALPHABET = tuple(LETTERS + MARKS + " ,0123456789")
QAMATS, HOLAM, SHIN_DOT, DAGESH, PATAH = "\u05b8", "\u05b9", "\u05c1", "\u05bc", "\u05b7"


def frames(*steps, peak=10.0):
    """One-hot-ish logits: each step is a character (None for blank), or a dict {character: logit} for one frame."""
    out = np.zeros((len(steps), len(ALPHABET) + 1))
    for t, step in enumerate(steps):
        for char, logit in (step if isinstance(step, dict) else {step: peak}).items():
            out[t, 0 if char is None else ALPHABET.index(char) + 1] = logit
    return out


def nfc(text):
    return unicodedata.normalize("NFC", text)


# "שלום" as the pointed model sees it, left to right: final mem, the vav's holam, vav, lamed, then the shin's marks
# in front of the shin.
SHALOM = frames("ם", None, HOLAM, "ו", None, "ל", None, QAMATS, None, SHIN_DOT, "ש", None)


class ConstrainedMarksTest(unittest.TestCase):
    def test_marks_land_on_the_first_readers_letters(self):
        pointing = point_letters(SHALOM, ALPHABET, "שלום")
        self.assertTrue(pointing.aligned)
        self.assertEqual(pointing.text, "ש" + QAMATS + SHIN_DOT + "לו" + HOLAM + "ם")
        self.assertEqual(nfc(pointing.text), nfc("שָׁלוֹם"))
        self.assertEqual({at for at, _, _ in pointing.marks}, {0, 2})

    def test_existing_marks_are_replaced(self):
        self.assertEqual(point_letters(SHALOM, ALPHABET, "ש" + PATAH + "לום").text,
                         "ש" + QAMATS + SHIN_DOT + "לו" + HOLAM + "ם")

    def test_a_letter_the_model_does_not_see_gets_no_marks(self):
        pointing = point_letters(SHALOM, ALPHABET, "שלזם")   # the first reader saw zayin where the model sees vav
        self.assertEqual(pointing.base, "שלזם")
        self.assertEqual(pointing.text, "ש" + QAMATS + SHIN_DOT + "לזם")
        self.assertLess(pointing.letters[2], 0.3)
        self.assertEqual(point_letters(SHALOM, ALPHABET, "שלזם", letter_min=0.0).text,
                         "ש" + QAMATS + SHIN_DOT + "לז" + HOLAM + "ם")

    def test_marks_hebrew_does_not_allow_are_dropped(self):
        steps = frames(QAMATS, None, "ם", None, SHIN_DOT, "ל")   # a vowel on a final mem, a shin dot on a lamed
        self.assertEqual(point_letters(steps, ALPHABET, "לם").text, "לם")

    def test_unsure_marks_follow_the_threshold(self):
        unsure = {QAMATS: 10.0, None: 9.8, PATAH: 9.8}   # the frame's best, at about 0.43
        steps = frames("ם", None, unsure, "ל")
        self.assertEqual(point_letters(steps, ALPHABET, "לם", mark_min=0.5).text, "לם")
        self.assertEqual(point_letters(steps, ALPHABET, "לם").text, "ל" + QAMATS + "ם")

    def test_spaces_and_punctuation_are_optional(self):
        # the first reader has a space and a comma the frames lack; the frames have a space it lacks
        steps = frames("ם", None, PATAH, "ל", " ", DAGESH, "ב")
        self.assertEqual(point_letters(steps, ALPHABET, "ב לם,").text, "ב" + DAGESH + " ל" + PATAH + "ם,")
        self.assertEqual(point_letters(steps, ALPHABET, "בלם").text, "ב" + DAGESH + "ל" + PATAH + "ם")

    def test_figures_keep_their_direction(self):
        steps = frames("1", "2", " ", DAGESH, "ב")   # "ב 12" seen left to right
        self.assertEqual(point_letters(steps, ALPHABET, "ב 12").text, "ב" + DAGESH + " 12")

    def test_doubled_letters_need_a_parting_frame(self):
        steps = frames("א", None, "ל", None, PATAH, "ל")
        self.assertEqual(point_letters(steps, ALPHABET, "ללא").text, "ל" + PATAH + "לא")

    def test_too_few_frames_leave_the_line_unpointed(self):
        pointing = point_letters(frames(QAMATS, "ש"), ALPHABET, "שלום")
        self.assertFalse(pointing.aligned)
        self.assertEqual(pointing.text, "שלום")
        self.assertEqual(point_letters(np.zeros((0, len(ALPHABET) + 1)), ALPHABET, "שלום").text, "שלום")

    def test_characters_outside_the_alphabet_pass_through(self):
        self.assertEqual(point_letters(SHALOM, ALPHABET, "שלום!").text, "ש" + QAMATS + SHIN_DOT + "לו" + HOLAM + "ם!")

    def test_other_characters_keep_their_composed_form(self):
        self.assertEqual(strip_marks("שָׁלוֹם café"), "שלום café")
        self.assertEqual(point_letters(SHALOM, ALPHABET, "שלום café").text, "ש" + QAMATS + SHIN_DOT + "לו" + HOLAM + "ם café")

    def test_legal_marks_and_strip(self):
        self.assertEqual(legal_marks("ש", [(SHIN_DOT, 0.9), (QAMATS, 0.8), (PATAH, 0.6)]),
                         [(QAMATS, 0.8), (SHIN_DOT, 0.9)])
        self.assertEqual(legal_marks("ך", [(PATAH, 0.9)]), [])
        self.assertEqual(legal_marks("ח", [(DAGESH, 0.9)]), [])
        self.assertEqual(legal_marks("ב", [(DAGESH, 0.6), ("\u05bf", 0.9)]), [("\u05bf", 0.9)])
        self.assertEqual(strip_marks("בְּרֵאשִׁ֖ית־"), "בראשית־")


if __name__ == "__main__":
    unittest.main()
