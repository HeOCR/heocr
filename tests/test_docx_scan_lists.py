"""Printed markers in Word. All lines and coordinates here are invented."""

import unittest

from defusedxml import ElementTree

import heocr
from heocr.contract import Block, Line, Page
from heocr.docx.writer import parts
from tests.test_docx_writer import W, _doc


def scan(*lines):
    doc = _doc(page_count=1)
    doc.pages = [Page(0, 600, 800, "T5", "ocr")]
    doc.blocks = [block(*lines)]
    return doc


def block(*lines):
    return Block("text", "\n".join(line.text for line in lines), source="ocr", lines=list(lines),
                 page=0, ocr={"status": "unverified"})


def row(text, y, x=100, right=520):
    return Line(text, [x, y, right, y + 12])


def word(doc):
    return ElementTree.fromstring(parts(doc)["word/document.xml"])


def items(doc):
    return ["".join(t.text or "" for t in p.iter(W + "t")) for p in word(doc).iter(W + "p")
            if p.find(f"{W}pPr/{W}ind") is not None]


class ScanListsTest(unittest.TestCase):
    def test_keep_literal_labels_and_split_items(self):
        doc = scan(row("הכנות לדרך", 40), row("8.מכינים את התיק", 60),
                   row("9. קונים פירות", 80), row("10. יוצאים ברגל", 100))
        before = doc.to_json(), doc.text, doc.markdown
        expected = ["8. מכינים את התיק", "9. קונים פירות", "10. יוצאים ברגל"]
        self.assertEqual(items(doc), expected)
        self.assertIsNone(word(doc).find(f".//{W}numPr"))
        self.assertEqual(len(list(word(doc).iter(W + "p"))), 4)
        self.assertEqual(before, (doc.to_json(), doc.text, doc.markdown))
        self.assertEqual(heocr.extract(doc.to_docx(), ocr=False).text.split(), ("הכנות לדרך " + " ".join(expected)).split())

    def test_markers_beside_text_across_blocks(self):
        intro = row("מתכון חדש", 40)
        one, two = row("1.2.3", 62, 485), row("1.2.4", 82, 485)
        a, b = row("קוטפים אגסים", 61, right=464), row("מוסיפים קינמון", 81, right=464)
        doc = scan(intro, one)
        doc.blocks.extend([block(a, two), block(b)])
        for join in (False, True):
            doc._join_paragraphs = join
            # An existing paragraph break between marker and content takes
            # precedence. Pin the label to the following paragraph instead.
            self.assertEqual(items(doc), ["1.2.3", "1.2.4"])
            paras = list(word(doc).iter(W + "p"))
            self.assertEqual(["".join(t.text or "" for t in p.iter(W + "t")) for p in paras],
                             ["מתכון חדש", "1.2.3", "קוטפים אגסים", "1.2.4", "מוסיפים קינמון"])
            self.assertEqual(len(list(word(doc).iter(W + "keepNext"))), 2)
            self.assertIsNone(word(doc).find(f".//{W}numPr"))

    def test_hebrew_labels_preserve_punctuation(self):
        doc = scan(row("(א) הליכה אל הגשר", 50), row("(ב) חוזרים ברכבת", 80))
        self.assertEqual(items(doc), ["(א) הליכה אל הגשר", "(ב) חוזרים ברכבת"])

    def test_keep_wraps_with_the_item_and_leave_the_next_paragraph_alone(self):
        doc = scan(row("1. מטיילים", 30), row("עם חברים", 45), row("2. חוזרים", 60),
                   row("3. אוכלים", 75), row("סיכום המפגש", 90))
        self.assertEqual(items(doc), ["1. מטיילים עם חברים", "2. חוזרים", "3. אוכלים"])
        paras = list(word(doc).iter(W + "p"))
        self.assertEqual(len(paras), 4)
        self.assertEqual(paras[0].find(f"{W}pPr/{W}spacing").get(W + "after"), "0")
        self.assertIsNone(paras[-1].find(f"{W}pPr/{W}ind"))

    def test_no_spaced_headings_or_repeated_ambiguous_start(self):
        doc = scan(row("1. פתיחה", 30), row("משפט בגוף המכתב", 45), row("2. סיום", 60))
        self.assertFalse(items(doc))
        doc = scan(row("1. נוסעים לים", 30), row("2. חוזרים הביתה", 50),
                   row("1. נוסעים לכפר", 70), row("2. חוזרים מאוחר", 90))
        self.assertFalse(items(doc))

    def test_no_years_amounts_or_suspect_sequences(self):
        for one, two in (("2024.", "2025."), ("1.25", "1.26"), ("1.25.", "1.26."),
                         ("2.3.24", "2.3.25"), ("1", "2"), ("1.", "3."),
                         ("1.", "1."), ("01.", "02."), ("99.", "100."), ("2.3.", "3.4.")):
            with self.subTest(one=one):
                self.assertFalse(items(scan(row(one + " סיכום ראשון", 50), row(two + " סיכום שני", 80))))
        self.assertFalse(items(scan(row("1. מיליון ש״ח", 50), row("2. מיליארד ש״ח", 70))))
        self.assertFalse(items(scan(row("1. שקל לכל נוסע", 70), row("2. שקלים לכל רכב", 90))))
        self.assertFalse(items(scan(row("1. בניין גבוה", 70), row("2. בניין נמוך", 90, right=300))))
        self.assertFalse(items(scan(row("1.", 50, 510), row("בניין גבוה", 70, right=480),
                                    row("2.", 90, 510), row("בניין נמוך", 110, right=480))))

    def test_never_cross_a_table_page_or_note(self):
        for barrier in ("table", "page", "note", "header", "native"):
            doc = scan(row("1. הולכים הביתה", 50))
            other = block(row("2. אוכלים מרק", 80))
            if barrier == "table":
                doc.blocks.append(Block("table", cells=[], page=0))
            elif barrier == "page":
                other.page = 1
            elif barrier == "note":
                other.note_refs = [{"id": "7", "kind": "footnote", "offset": 3}]
            elif barrier == "header":
                other.role = "header"
            else:
                other.source = "text_layer"
            doc.blocks.append(other)
            with self.subTest(barrier=barrier):
                self.assertEqual(items(doc), [])

    def test_complete_sequence_or_none(self):
        for labels in (("1.", "2.", "4."), ("א.", "ב.", "ד."), ("1.", "2.", "2.")):
            doc = scan(*(row(label + " טקסט לדוגמה", 50 + i * 18) for i, label in enumerate(labels)))
            self.assertEqual(items(doc), [])

    def test_nested_lists_can_repeat_labels_and_words(self):
        lines = ["1. הכנות", "א. ציוד", "ב. מפות", "2. נסיעה", "א. ציוד", "ב. מפות"]
        doc = scan(*(row(t, 50 + i * 18, right=520 if i % 3 == 0 else 485) for i, t in enumerate(lines)))
        self.assertEqual(items(doc), lines)
        self.assertEqual([int(e.get(W + "start")) for e in word(doc).iter(W + "ind")],
                         [360, 720, 720, 360, 720, 720])

    def test_bullet_wraps_and_aligned_tail(self):
        doc = scan(row("• מפת דרכים", 50), row("• בגדים חמים", 68),
                   row("לדרך חזרה", 85, right=490), row("אחרי הרשימה", 100))
        self.assertEqual(items(doc), ["• מפת דרכים", "• בגדים חמים לדרך חזרה"])
        self.assertEqual(len(list(word(doc).iter(W + "p"))), 3)

    def test_continuation_over_page_turn_keeps_the_break(self):
        doc = scan(row("א. מסלול", 710), row("ב. ציוד", 730))
        doc.pages.append(Page(1, 600, 800, "T5", "ocr"))
        doc.page_count = 2
        last = block(row("ג. הרשמה", 50))
        last.page = 1
        doc.blocks.append(last)
        self.assertEqual(items(doc), ["א. מסלול", "ב. ציוד", "ג. הרשמה"])
        self.assertEqual(len(list(word(doc).iter(W + "pageBreakBefore"))), 1)

    def test_wrapped_pair_and_later_hebrew_letters(self):
        doc = scan(row("י. מתחילים", 40), row("בדרך העפר", 55, right=490), row("כ. חוזרים", 70))
        self.assertEqual(items(doc), ["י. מתחילים בדרך העפר", "כ. חוזרים"])

    def test_list_and_prose_share_measured_type_without_losing_breaks(self):
        from tests.test_docx_print_size import scan as measured

        doc = measured((5, 10, 13))
        doc.blocks.append(block(row("1. יוצאים", 250), row("2. חוזרים", 270)))
        doc.blocks.append(block(row("בסוף היום", 300), row("הגענו הביתה", 320)))
        before = doc.text, doc.markdown, doc.to_json()
        root = word(doc)
        self.assertEqual(items(doc), ["1. יוצאים", "2. חוזרים"])
        self.assertEqual(len(list(root.iter(W + "p"))), 4)
        self.assertEqual(len(list(root.iter(W + "br"))), 12)
        self.assertEqual([e.get(W + "val") for e in root.iter(W + "pStyle")], ["ScanBody"] * 4)
        self.assertEqual(before, (doc.text, doc.markdown, doc.to_json()))
