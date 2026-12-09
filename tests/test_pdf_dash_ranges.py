"""Dash ranges between numbers in a visual line (invented text): UAX #9 draws "2020–2025" in a Hebrew line as
"2025–2020" (the dash is a neutral, and numbers count as R for neutrals), while a hyphen joins the numbers (W4)."""

import unittest

from heocr.pdf.lines import Atom, logical_text

HEIGHT = 12.0
GLYPH = 5.0


def visual(*parts) -> list[Atom]:
    """Atoms left to right: strings are glyphs drawn touching, numbers are the gaps between them."""
    atoms, x, index = [], 100.0, 0
    for part in parts:
        if isinstance(part, (int, float)):
            x += part
            continue
        for ch in part:
            atoms.append(Atom(ch, x, 100.0, x + GLYPH, 100.0 + HEIGHT, HEIGHT, index))
            x += GLYPH + 0.01
            index += 1
    return atoms


def text(atoms) -> str:
    return logical_text(atoms, True)[0]


class DashRangeTest(unittest.TestCase):
    def test_en_dash_range_in_hebrew_is_read_right_to_left(self) -> None:
        # logical "בשנים 2020–2025" is drawn "2025–2020 םינשב"
        self.assertEqual(text(visual("2025–2020", 3, "םינשב")), "בשנים 2020–2025")
        self.assertEqual(text(visual("אבג", 3, "20–10", 3, "ןיב")), "בין 10–20 גבא")

    def test_hyphen_range_keeps_its_order(self) -> None:
        self.assertEqual(text(visual("2020-2025", 3, "םינשב")), "בשנים 2020-2025")

    def test_dash_range_in_a_cell_without_hebrew_is_read_as_drawn(self) -> None:
        # direction unknown without Hebrew (a cell may be set left to right): unchanged
        self.assertEqual(text(visual("10–20")), "10–20")

    def test_dash_range_in_latin_keeps_its_order(self) -> None:
        self.assertEqual(text(visual("pages 10–20", 3, "האר")), "ראה pages 10–20")

    def test_spaced_dash_range_is_unchanged(self) -> None:
        self.assertEqual(text(visual("2025", 3, "–", 3, "2020", 3, "םינשב")), "בשנים 2020 – 2025")


if __name__ == "__main__":
    unittest.main()
