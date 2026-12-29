"""A page with many white strips is cut at each of them, side by side and one inside the other: the same words come back often."""

import unittest
from collections import Counter
from unittest import mock

from heocr.pdf import textcolumns
from heocr.pdf.lines import Atom, rows

ROW = ["כרטיס", "ישן", "ותיק", "גן", "מחסן", "דלת", "סוף", "עץ"]


def page(count: int = 26) -> list[Atom]:
    """Short rows of words with wide spaces that lie a little further along in each row."""
    out: list[Atom] = []
    for n in range(count):
        x = 540.0 - 7 * (n % 5)
        for k, word in enumerate(ROW[n % 3 :]):
            for ch in word:
                x -= 5
                out.append(Atom(ch, x, 60.0 + 14 * n, x + 5, 70.0 + 14 * n, 10, len(out)))
            x -= 14 + 9 * ((n + k) % 3)
    return out


class RepeatedCutsTest(unittest.TestCase):
    def test_the_same_words_are_measured_once(self) -> None:
        measured: Counter = Counter()
        side = textcolumns._side

        def counted(atoms, height, rtl):
            measured[height, rtl, *map(id, atoms)] += 1
            return side(atoms, height, rtl)

        atoms = page()
        with mock.patch.object(textcolumns, "_side", counted):
            for separate in (False, True):
                measured.clear()
                textcolumns._split(atoms, [], [], True, 0, {}, separate_flows=separate)
                with self.subTest(separate_flows=separate):
                    self.assertGreater(len(measured), 10)
                    self.assertEqual(max(measured.values()), 1)

    def test_rows_follow_the_mean_of_their_atoms(self) -> None:
        atoms = [Atom("א", 10.0 * n, y, 10.0 * n + 5, y + 10, 10, n) for n, y in enumerate((100.0, 101.5, 103.0, 104.4, 130.0))]
        self.assertEqual([[a.index for a in row] for row in rows(atoms, 10)], [[0, 1, 2, 3], [4]])


if __name__ == "__main__":
    unittest.main()
