"""Narrow columns of running text beside each other are read one at a time. All text is invented."""

import unittest
from types import SimpleNamespace
from unittest import mock

import heocr
from heocr.pdf.columns import _Row
from heocr.pdf.lines import Atom
from heocr.pdf.text_columns import find
from tests.synth.pdf import ADVANCE, DEFAULT_ADVANCE, PdfPage, TextLine, make_pdf

WORDS = ("הנחל זורם לאט ליד הגשר הישן והילדים אוספים אבנים חלקות בצבעים שונים כדי לבנות מגדל גבוה לפני הערב "
         "ואחר כך חוזרים בשביל הצר אל הכפר").split()


def width(text, size=10.0):
    return sum(ADVANCE.get(ch, DEFAULT_ADVANCE) for ch in text) * size / 1000


def wrap(words, room, size=10.0):
    """Lines broken where the next word has no room, as a layout program breaks them."""
    out = [words[0]]
    for word in words[1:]:
        if width(out[-1] + " " + word, size) <= room:
            out[-1] += " " + word
        else:
            out.append(word)
    return out


def columns(texts, room=110, step=130, top=600, right=545, figures=()):
    lines = [TextLine(f, right - k * step, top + 26, size=18) for k, f in enumerate(figures)]
    for k, text in enumerate(texts):
        lines += [TextLine(line, right - k * step, top - 14 * n, size=10) for n, line in enumerate(wrap(text, room))]
    return lines


def read(lines, rules=()):
    return heocr.extract(make_pdf([PdfPage(lines=lines, rules=list(rules))]), ocr=False)


def told(doc):
    return " ".join(" ".join(b.text or " ".join(c.text for row in b.cells for c in row) for b in doc.blocks).split())


def shifted(k, count):
    return [w + "אבגד"[k] for w in WORDS[k:] + WORDS[:k]][:count]


class RunningTextColumns(unittest.TestCase):
    def test_four_narrow_columns_of_different_lengths_are_read_one_at_a_time(self):
        texts = [shifted(k, n) for k, n in enumerate((20, 23, 14, 18))]
        doc = read(columns(texts))
        self.assertEqual(told(doc), " ".join(" ".join(t) for t in texts))
        self.assertIn("reading_order_column_major_unverified", doc.pages[0].flags)
        self.assertNotIn("reading_order_unresolved_columns", doc.pages[0].flags)

    def test_a_figure_stays_over_its_text_and_groups_stay_apart(self):
        upper, lower = [shifted(k, 18) for k in range(3)], [shifted(k, 16)[::-1] for k in range(3)]
        rows = max(len(wrap(t, 110)) for t in upper)
        lines = columns(upper, figures=("12", "34", "56"), top=650) + columns(lower, figures=("78", "90", "13"), top=650 - 14 * rows - 32)
        want = [" ".join([f, *t]) for f, t in zip(("12", "34", "56", "78", "90", "13"), upper + lower)]
        self.assertEqual(told(read(lines)), " ".join(want))

    def test_names_beside_their_roles_are_read_across(self):
        names, roles = ("דנה לוי", "אורי כץ", "מיכל בר", "נועם שקד", "יעל רון", "גיל אדר"), ("יושבת ראש", "גזבר", "חברה", "חבר", "מזכירה", "חבר")
        lines = [TextLine(t, x, 600 - 16 * n, size=10) for n, pair in enumerate(zip(names, roles)) for t, x in zip(pair, (545, 460))]
        lines.append(TextLine("נכחו", 545, 616, size=10))  # a line that could belong to the first column: no table is found
        doc = read(lines)
        self.assertNotIn("table", [b.kind for b in doc.blocks])
        self.assertEqual(told(doc), " ".join(["נכחו", *(f"{a} {b}" for a, b in zip(names, roles))]))

    def test_notes_in_the_margin_stay_beside_their_lines(self):
        body = wrap(shifted(0, 25) * 3, 330)
        lines = [TextLine(t, 440, 640 - 14 * n, size=10) for n, t in enumerate(body)]
        notes = [t for _ in range(3) for t in ("תיקון מספר", "חמש לחוק")][: len(body)]
        lines += [TextLine(t, 545, 640 - 14 * n, size=8) for n, t in enumerate(notes)]
        text = told(read(lines))
        self.assertLess(text.index(body[0].split()[0]), text.rindex("תיקון מספר"))

    def test_a_paragraph_across_the_page_is_not_split(self):
        lines = [TextLine(t, 545, 640 - 14 * n, size=10) for n, t in enumerate(wrap(WORDS * 6, 480))]
        self.assertEqual(told(read(lines)), " ".join(WORDS * 6))


def rows(columns, step=110, height=10.0, right=545.0, pitch=14.0, shift=None):
    """The rule's own input: line n of every column on row n. A letter is half the height wide, a space a quarter."""
    out = []
    for n in range(max(map(len, columns))):
        lines = []
        for k, column in enumerate(columns):
            x, atoms = right - k * step - (shift(k, n) if shift else 0), []
            for ch in column[n] if n < len(column) else "":
                w = height * (0.25 if ch == " " else 0.5)
                atoms.append(Atom(ch, x - w, n * pitch, x, n * pitch + height, height, len(atoms)))
                x -= w
            if atoms:
                lines.append(SimpleNamespace(atoms=atoms, bbox=[x, n * pitch, atoms[0].x1, n * pitch + height]))
        out.append(_Row(lines))
    return out


class TheRule(unittest.TestCase):
    """Each case differs from the first in one thing."""

    texts = [wrap(shifted(k, 24), 90) for k in range(3)]

    def count(self, *args, **more):
        return [len(bands) for _, _, bands in find(rows(*args, **more), set(), True)]

    def test_full_lines_from_one_edge_are_columns(self):
        self.assertEqual(self.count(self.texts), [3])

    def test_groups_far_apart_are_read_one_after_the_other(self):
        upper, lower = rows(self.texts), rows(self.texts)
        for row in lower:
            for line in row.lines:
                line.bbox[1], line.bbox[3] = line.bbox[1] + 14 * len(upper) + 30, line.bbox[3] + 14 * len(upper) + 30
                for atom in line.atoms:
                    atom.y0, atom.y1 = atom.y0 + 14 * len(upper) + 30, atom.y1 + 14 * len(upper) + 30
        self.assertEqual([(a, b) for a, b, _ in find(upper + lower, set(), True)], [(0, len(upper) - 1), (len(upper), 2 * len(upper) - 1)])

    def test_a_lone_line_apart_below_the_columns_is_not_theirs(self):
        texts = [text[:5] for text in self.texts]
        below = rows([["הערה קצרה כאן"]])[0]
        for line in below.lines:
            line.bbox[1], line.bbox[3] = 5 * 14 + 10, 5 * 14 + 20
            for atom in line.atoms:
                atom.y0, atom.y1 = 5 * 14 + 10, 5 * 14 + 20
        self.assertEqual([(a, b) for a, b, _ in find([*rows(texts), below], set(), True)], [(0, 4)])

    def test_rows_left_beside_columns_do_not_become_a_table(self):
        # Names beside their roles under a line that could belong to them: undecided, so no table. When columns take that line
        # and the first name, the rows below must not turn into one.
        names, roles = ("דנה לוי", "אורי כץ", "מיכל בר", "נועם שקד", "יעל רון", "גיל אדר"), ("יושבת ראש", "גזבר", "חברה", "חבר", "מזכירה", "חבר")
        lines = [TextLine(t, x, 600 - 16 * n, size=10) for n, pair in enumerate(zip(names, roles)) for t, x in zip(pair, (545, 400))]
        lines.append(TextLine("נכחו", 545, 616, size=10))
        with mock.patch("heocr.pdf.text_columns.find", lambda rows, blocked, rtl: [(0, 1, [rows[0].atoms + rows[1].atoms])]):
            doc = read(lines)
        self.assertNotIn("table", [b.kind for b in doc.blocks])

    def test_one_column_beside_a_few_lines_is_not(self):
        self.assertEqual(self.count([self.texts[0], self.texts[1][:3]]), [])

    def test_short_lines_are_not(self):
        # Every second line stops early, as a list's items do.
        short = [[line if n % 2 else "גן" for n, line in enumerate(text)] for text in self.texts]
        self.assertEqual(self.count(short), [])

    def test_lines_far_from_the_next_column_are_not(self):
        names = [["דנה לוי", "אורי כץ", "מיכל בר", "נועם שקד", "יעל רון", "גיל אדר"], ["ראש צוות המחקר", "חבר ועד מנהל", "חברת ועד מנהל", "יועץ ועד מנהל", "ראש אגף תכנון", "חבר ועד מנהל"]]
        names[0] = [name + " כהן" for name in names[0]]
        self.assertEqual(self.count(names), [])

    def test_lines_that_start_anywhere_are_not(self):
        self.assertEqual(self.count(self.texts, step=130, shift=lambda k, n: 7 * (n % 4)), [])

    def test_figures_are_not(self):
        figures = [["".join(str((ord(ch) + n) % 10) if ch != " " else ch for ch in line) for n, line in enumerate(text)] for text in self.texts]
        self.assertEqual(self.count(figures), [])

    def test_letters_one_under_the_other_are_not(self):
        self.assertEqual(self.count([list("מגדלור"), list("ספריות"), list("שבילים")], step=25), [])

    def test_notes_in_a_margin_are_not(self):
        body = wrap(shifted(0, 24) * 3, 300)
        self.assertEqual(self.count([wrap(shifted(1, 24), 75)[: len(body)], body]), [])


if __name__ == "__main__":
    unittest.main()
