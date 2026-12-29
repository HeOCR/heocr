"""The translations, labels and table in these PDF text layers are invented."""

import unittest
from unittest.mock import patch

import heocr
from heocr.pdf.textcolumns import COLUMN_MAJOR
from tests.synth.pdf import PdfPage, TextLine, make_pdf

HE = ["הספירה כוללת את כל העצים", "שנטעו ילדי הכפר בגבעה.", "הסקר נערך בתחילת האביב."]
EN = ["The count covers all trees planted", "by the children on the hill.", "The survey began in early spring."]


def parallel(he=HE, en=EN, *, reverse=False, offset=0):
    lines = [TextLine(text, 265 if reverse else 545, 600 - i * 15) for i, text in enumerate(he)]
    lines += [TextLine(text, 330 if reverse else 50, 600 - i * 15 + offset, rtl=False) for i, text in enumerate(en)]
    return lines


def read(lines, rules=()):
    return heocr.extract(make_pdf([PdfPage(lines=lines, rules=list(rules))]), ocr=False)


class BilingualNotesTest(unittest.TestCase):
    def test_hebrew_then_english_on_either_side(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                doc = read(parallel(reverse=reverse))
                self.assertIn(COLUMN_MAJOR, doc.pages[0].flags)
                self.assertEqual(doc.text.split(), " ".join(HE + EN).split())
                self.assertNotIn("coverage_mismatch", doc.pages[0].flags)

    def test_numbered_margin_lines_stay_with_their_continuations(self):
        lines = parallel(he=["1 " + HE[0], HE[1], "2 " + HE[2]], en=["1 " + EN[0], EN[1], "2 " + EN[2]])
        for line in lines:
            line.y -= 510
        lines += [TextLine("מבוא לסקר", 500, 700), TextLine("תיאור העצים", 500, 400)]
        doc = read(lines)
        self.assertLess(doc.text.index("האביב"), doc.text.index("The count"))
        self.assertLess(doc.text.index("planted"), doc.text.index("children"))

    def test_table_ends_before_notes_and_footer_follows(self):
        xs, ys = [45, 280, 550], [678, 648, 618]
        rules = [(xs[0], y, xs[-1], y) for y in ys] + [(x, ys[0], x, ys[-1]) for x in xs]
        lines = parallel(en=EN + ["All trees were counted."], offset=3)
        entries = [["גבעה", "עצים"], ["מערב", "42"]]
        for y, row in zip(ys, entries):
            lines.extend(TextLine(word, x - 10, y - 20) for word, x in zip(row, reversed(xs)))
        doc = read(lines + [TextLine("סוף העמוד", 320, 494)], rules)
        table, = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual([[c.text for c in row] for row in table.cells], entries)
        self.assertEqual(" ".join(b.text for b in doc.blocks if b.kind != "table").split(),
                         (" ".join(HE + EN) + " All trees were counted. סוף העמוד").split())

    def test_table_values_and_missing_values_stay_with_labels(self):
        for filled in ((0, 1, 2), (1,)):
            with self.subTest(filled=filled):
                doc = read(parallel() + [TextLine(str(71 + i), 310, 600 - i * 15) for i in filled])
                self.assertNotIn(COLUMN_MAJOR, doc.pages[0].flags)
                self.assertLess(doc.text.index("trees"), doc.text.index("הסקר"))

    def test_word_list_keeps_each_translation_beside_its_term(self):
        pairs = [("חלון", "window"), ("סולם", "ladder"), ("שולחן", "table"), ("כיסא", "chair")]
        lines = []
        for i, (he, en) in enumerate(pairs):
            y = 600 - 15 * i
            lines += [TextLine(he, 321, y), TextLine(en, 241, y, rtl=False)]
        doc = read(lines)
        self.assertNotIn(COLUMN_MAJOR, doc.pages[0].flags)
        for current, following in zip(pairs, pairs[1:]):
            self.assertLess(max(map(doc.text.index, current)), min(map(doc.text.index, following)))

    def test_keep_staggered_table_rows_when_notes_set_the_line_height(self):
        # The two small labels share a baseline within the page tolerance.
        # Measuring the smaller type on its own would turn them into two rows.
        rows = [TextLine("גן", 545, 700, size=8), TextLine("12", 180, 696, size=8)]
        doc = read(rows + parallel())
        with patch("heocr.pdf.textcolumns._bilingual_notes", return_value=(), create=True):
            original = read(rows + parallel())
        self.assertEqual(doc.to_dict(), original.to_dict())

    def test_terms_short_notes_shared_text_and_rulings(self):
        for lines, rules in [
            (parallel() + [TextLine("12345", 305, 555), TextLine("תאריך", 540, 555),
                           TextLine("Date", 50, 555, rtl=False)], []),
            (parallel(["שמות עצים מן הגן", "שמות שיחים מן הגן", "שמות פרחים מן הגן"],
                      ["Trees in the garden", "Bushes in the garden", "Flowers in the garden"]), []),
            (parallel(HE[:2], EN), []),
            (parallel(en=[s.upper() for s in EN]), []),
            (parallel() + [TextLine("מעבר בין שני חלקי ההסבר לאורך העמוד", 390, 578)], []),
            (parallel(), [(35, 578, 555, 578)]),
            (parallel(en=EN + ["last line"], offset=-50), []),
        ]:
            with self.subTest(lines=lines, rules=rules):
                with patch("heocr.pdf.textcolumns._bilingual_notes", return_value=(), create=True):
                    original = read(lines, rules)
                self.assertEqual(read(lines, rules).to_dict(), original.to_dict())
