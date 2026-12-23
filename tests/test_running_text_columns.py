"""Narrow columns of running text beside each other are read one at a time. All text is invented."""

import unittest

import heocr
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


if __name__ == "__main__":
    unittest.main()
