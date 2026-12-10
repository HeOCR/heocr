"""Invented glyph geometry for a raised note beside an RTL year."""

import unittest

from heocr.pdf.lines import Atom, logical_text


def line(*, marker_y=1, marker_height=6, marker_run=1, tail=''):
    glyphs = [Atom('7', 0, marker_y, 3, marker_y + marker_height, marker_height, 0, run=(marker_run, 1))]
    for i, char in enumerate('2047' + tail, 1):
        x = 3 + (i - 1) * 4
        glyphs.append(Atom(char, x, 4, x + 4, 15, 11, i, run=(2, 1)))
    x = glyphs[-1].x1 + 6
    glyphs.append(Atom('ב', x, 4, x + 4, 15, 11, len(glyphs), run=(3, 1)))
    return logical_text(glyphs)[0]


class RaisedNumberMarkerTests(unittest.TestCase):
    def test_raised_marker_does_not_change_the_year(self):
        self.assertEqual(line(), 'ב 2047 7')

    def test_plain_digits_stay_in_the_same_number(self):
        self.assertEqual(line(marker_y=4, marker_height=11), 'ב 72047')
        self.assertEqual(line(marker_y=9), 'ב 72047')
        self.assertEqual(line(marker_run=2), 'ב 72047')
        self.assertEqual(line(tail='3'), 'ב 720473')
