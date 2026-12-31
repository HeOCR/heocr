"""Running words must repeat, even on an otherwise perfectly numbered page."""
import unittest

from heocr.pdf.document_roles import apply
from tests.test_repeated_scan_titles import book, furniture


class BookTitles(unittest.TestCase):
    def test_reversed_hebrew_folios_and_changing_chapter(self):
        titles = [
            "יב אגדות היער", "דברי הפתיחה יא", "י אגדות היער", "דברי הפתיחה ט",
            "ח אגדותהיער", "מכתב יחיד ז", "ו אגדות היער", "על שפת הנחל ה",
            "ד אַגָּדוֹת הַיַּעַר", "על שפת הנחל ג", "ב אגדות היער", "נספח אחרון א",
        ]
        doc = book(titles)
        plain = doc.text
        lines = [l for b in doc.blocks for l in b.lines]
        apply(doc)
        self.assertEqual(furniture(doc), [(i, "header", t) for i, t in enumerate(titles) if i not in (5, 11)])
        self.assertEqual([l for b in doc.blocks for l in b.lines], lines)
        self.assertEqual(doc.text, plain)

    def test_bad_folio_needs_same_words_on_both_sides_and_stays_as_read(self):
        titles = [f"שבילי הגן {n}" for n in range(71, 82)]
        titles[4] = "שבילי הגן 95."
        titles[6] = "שבילי הדן 77"
        titles[-1] = "שבילי הגן 80"
        doc = book(titles)
        apply(doc)
        self.assertIn((4, "header", titles[4]), furniture(doc))
        self.assertFalse({6, 10}.intersection(i for i, _, _ in furniture(doc)))

    def test_guide_words_do_not_borrow_the_folio(self):
        titles = [f"{word} {i}" for i, word in enumerate(
            ["אילן – בוקר", "בוקר – גדר", "גדר – דבש", "דבש – הדס", "הדס – ורד", "ורד – זהב"], 1)]
        doc = book(titles)
        apply(doc)
        self.assertEqual(furniture(doc), [])

    def test_same_words_on_the_wrong_side_are_not_a_series(self):
        titles = ["כפר האור 11", "כפר האור 12", "בקצה העיר 13", "הדרך הביתה 14",
                  "שירי הערב 15", "היער השחור 16", "האור הגנוז 17"]
        doc = book(titles)
        apply(doc)
        self.assertEqual(furniture(doc), [])

    def test_unsupported_hebrew_suffixes_do_not_make_a_count(self):
        titles = ["עצי השדה ד", "גן האגוזים ט", "עצי השדה ה", "גן האגוזים ב",
                  "עצי השדה כ", "גן האגוזים ז"]
        doc = book(titles)
        apply(doc)
        self.assertEqual(furniture(doc), [])

    def test_final_hebrew_word_cannot_be_dismissed_as_a_bad_number(self):
        headings = ["אור הגן " + w for w in ("א", "ב", "ג", "ד", "עד", "ו", "ז", "ח", "ט")]
        doc = book(headings)
        apply(doc)
        self.assertTrue(furniture(doc))
        self.assertNotIn((4, "header", headings[4]), furniture(doc))

    def test_whole_volume_can_corroborate_distant_even_leaves(self):
        titles = ["דברי השחר", "מכתב ב", "מבוא", "שמש", "ים", "כוכב", "ענף", "יער",
                  "דבריהשחר", "עלה", "אורה", "זית", "קול", "אבן", "אור", "שיר", "דִּבְרֵי הַשַּׁחַר"]
        doc = book(titles)
        apply(doc)
        self.assertEqual([p for p, _, _ in furniture(doc)], [0, 8, 16])

    def test_split_heading_keeps_all_pieces_and_rejects_a_changed_middle(self):
        from heocr.contract import Line

        doc = book([str(i) for i in range(21, 30)])
        for i, block in enumerate(doc.blocks):
            line = block.lines[0]
            y, end = line.bbox[1], line.bbox[3]
            block.lines[:1] = [Line(line.text, [470, y, 500, end]),
                               Line("גני הכפר" if i != 4 else "מקום אחר", [260, y, 360, end]),
                               Line("בחורף", [100, y, 200, end])]
            block.text = "\n".join(row.text for row in block.lines)
        before = doc.text
        apply(doc)
        self.assertEqual({i for i, _, _ in furniture(doc)}, set(range(9)) - {4})
        self.assertEqual(sum(len(b.lines) for b in doc.blocks if b.role == "header"), 24)
        self.assertEqual(doc.text, before)

    def test_dual_folios_have_to_agree(self):
        titles = ["סיפור האתמול " + w for w in ("א 1", "א 2", "ב 3", "ב 4", "כ 5", "ג 6", "ד 7")]
        doc = book(titles)
        apply(doc)
        self.assertTrue(furniture(doc))
        self.assertNotIn((4, "header", titles[4]), furniture(doc))

    def test_damaged_letter_can_support_an_exact_pair_but_cannot_move_alone(self):
        titles = ["חלומות הלילה 11", "שירי העמק 12", "חלומות הלינה 13",
                  "שירי העמק 14", "חלומות הלילה 15", "שירי העמק 16"]
        doc = book(titles)
        apply(doc)
        self.assertEqual([i for i, _, _ in furniture(doc)], [0, 1, 3, 4, 5])
        titles[2] = "מכתב לסבתא 13"
        doc = book(titles)
        apply(doc)
        self.assertEqual([i for i, _, _ in furniture(doc)], [1, 3, 5])

    def test_counting_exercises_are_not_folios(self):
        for word in ("תרגיל", "שיעור"):
            for numbers in (range(1, 9), "אבגדהוזח"):
                with self.subTest(word=word, numbers=numbers):
                    doc = book([f"{word} {n}" for n in numbers])
                    apply(doc)
                    self.assertEqual(furniture(doc), [])
