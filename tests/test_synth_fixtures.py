"""The Office fixtures build the same bytes whenever they are built, so tests may compare two builds' records."""

import unittest
from unittest import mock

from tests.synth.docx import Docx, para
from tests.synth.pptx import Deck, Slide, shape
from tests.synth.pptx import para as slide_para
from tests.synth.xlsx import Sheet, Workbook, c, row


def built_at(fixture, seconds: float) -> bytes:
    with mock.patch("time.time", return_value=seconds):
        return fixture.build()


class FixtureBytesTest(unittest.TestCase):
    def test_a_fixture_built_at_two_times_has_the_same_bytes(self) -> None:
        fixtures = [
            Workbook(sheets=[Sheet("א", rows=[row(1, [c("A1", inline="שם")])])]),
            Docx(body=[para("שורה")]),
            Deck(slides=[Slide(shapes=[shape([slide_para("שקופית")])])]),
        ]
        for fixture in fixtures:
            with self.subTest(type(fixture).__name__):
                self.assertEqual(built_at(fixture, 1_700_000_000.0), built_at(fixture, 1_700_000_004.0))


if __name__ == "__main__":
    unittest.main()
