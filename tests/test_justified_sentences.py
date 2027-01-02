"""Copying a justified sentence from a PDF text layer. All text and positions are invented."""

import unittest

from heocr.docx.writer import parts
from tests.test_paragraphs import SECOND, block, make, paragraph, short_lines


TRIP = [
    "בבוקר יצאו ילדי השכונה לסיור רגלי מן הגשר של",
    "תחנת הרכבת הישנה דרך שדות החיטה והמטעים",
    "ועד לטחנת הקמח הקטנה שעומדת כבר שנים רבות",
    "על שפת הנהר.",
]
RETURN = [
    "לקראת הערב הצטרפו ההורים אל קבוצת המטיילים",
    "והביאו איתם כיכרות לחם חמות וסלסילות של",
    "פירות כדי שכולם יוכלו לאכול ארוחה קלה לפני הנסיעה",
    "בחזרה העירה.",
]


def layer(lines):
    return block(lines, source="text_layer")


class JustifiedSentences(unittest.TestCase):
    def test_copy_both_columns_in_order_without_changing_the_record(self):
        right = paragraph(TRIP, 100, indent=12)
        left = paragraph(RETURN, 100, right=SECOND)
        left[1][1][0] += 0.4  # rounding of a justified edge
        blocks = [layer(right[:2]), layer(right[2:]), layer(left)]
        doc = make(blocks)
        record = doc.to_dict()
        expected = " ".join(TRIP) + "\n\n" + " ".join(RETURN)
        self.assertEqual(doc.text, expected + "\n")
        self.assertEqual(doc.markdown.strip(), "<!-- page 1 -->\n\n" + expected)
        xml = parts(doc)["word/document.xml"]
        self.assertNotIn("<w:br", xml)
        for sentence in (TRIP, RETURN):
            self.assertIn(" ".join(sentence), xml)
        self.assertEqual(doc.to_dict(), record)
        off = make(blocks, join=False)
        self.assertEqual(off.text.splitlines(), TRIP + RETURN)
        self.assertIn("<w:br", parts(off)["word/document.xml"])

    def test_numbered_heading_above_a_sentence(self):
        title = "ב. בדרך לטחנה"
        doc = make([layer(short_lines([title], 74) + paragraph(TRIP, 100))])
        self.assertEqual(doc.text, title + "\n\n" + " ".join(TRIP) + "\n")

    def test_dense_column_with_a_shorter_line_before_a_numbered_heading(self):
        # A line with fewer letters still fills the column. Keep the break before the next title
        # even when joining another paragraph on the same page.
        opening = [*TRIP[:2], "ועד לגשר העץ הישן שבקצה הדרך לשוק", TRIP[-1]]
        title = "2. הדרך חזרה"
        first = paragraph(opening, 100)
        first[-1][1][0] -= 22
        blocks = [layer(first),
                  layer(short_lines([title], 170) + paragraph(RETURN, 195))]
        doc = make(blocks)
        self.assertEqual(doc.text.strip(), "\n\n".join((" ".join(opening), title, " ".join(RETURN))))
        self.assertIn("על שפת הנהר.\n\n" + title, doc.markdown)

    def test_uncertain_edges_and_short_runs_keep_their_breaks(self):
        ragged = paragraph(TRIP, 100)
        ragged[1][1][0] += 7
        # A two-line column ending in של already joins without this feature.
        first = ["בבוקר יצאו ילדי השכונה לסיור בשביל החדש שמוביל",
                 "מתחנת הרכבת הישנה דרך שדות החיטה והמטעים"]
        for lines in (ragged, paragraph(TRIP, 100, ending=False), paragraph(TRIP[1:], 100),
                      paragraph(first, 100, ending=False) + paragraph(TRIP[2:], 100, right=SECOND)):
            with self.subTest(lines=lines):
                self.assertEqual(make([layer(lines)]).text.splitlines(), [t for t, _ in lines])
        self.assertEqual(make([block(paragraph(TRIP, 100))]).text.splitlines(), TRIP)

    def test_separate_lines_despite_matching_edges(self):
        for opening in ("בבוקר שבו הציפורים לשיר מעל שדות החיטה",
                        "“מדוע לא נלך ביחד עד שייגמר היום הזה”",
                        "רחוב: הגבעה הגבוהה ליד השוק העירוני הישן",
                        "ב. החזרת כל הציוד למחסן עד סוף יום הלימודים",
                        "חתימה: נציגי חברי הוועד שליד בית הספר",
                        "* כולל תושבים שגרו מחוץ לעיר בתחילת השנה"):
            with self.subTest(opening=opening):
                lines = [TRIP[0], opening, *TRIP[2:]]
                self.assertEqual(make([layer(paragraph(lines, 100))]).text.splitlines(), lines)

    def test_full_unmarked_lines_are_not_evidence_of_a_sentence(self):
        # The short final line can even start with a conjunction.
        for lines in [
            ["מפתח ברגים גדול עם ידית אחיזה מרופדת", "צבת מתכת מחוסמת בעלת קצוות מחודדים",
             "קופסת מסמרים קטנים עם מכסה פלסטיק שקוף", "וברגים נוספים."],
            ["עופרי נחל אחראית על הפעילות הקהילתית", "סהר תמרי מרכז את צוות הסיוע למבקרים",
             "עמליה רגב מלווה את קבוצת הלימוד השנייה", "מור זיו מזכירה."],
            ["דרך היערות מאחורי תחנת הדלק הצפונית", "מושב השדות בשכונה החדשה שליד הבאר הישנה",
             "קריית הסופרים מול חנות המחשבים החדשה", "בית כחול."],
            ["אור חיוור עולה מעל לראש הגבעה הרחוקה", "בין העצים עונה לו בשירה ציפור קטנה",
             "העננים עודם חונים מעל לחצר בית הספר", "על הגגות."],
            ["המסעדה פתחה את דלתותיה לקהל הסועדים", "המבקרים ישבו במרפסת הפונה אל הנהר הגדול",
             "הילדים ביקשו להצטרף אל המבוגרים בחוץ", "וכולם הסכימו."],
        ]:
            with self.subTest(lines=lines):
                blocks = [layer(paragraph(lines, 100))]
                doc = make(blocks)
                before = make(blocks, join=False)
                self.assertEqual(doc.text.splitlines(), lines)
                self.assertEqual(doc.markdown, before.markdown)
                self.assertEqual(parts(doc)["word/document.xml"], parts(before)["word/document.xml"])

    def test_a_preposition_stranded_at_the_end_is_a_reason_to_join(self):
        lines = [
            "חוקרי המכון העבירו אתמול לעירייה את",
            "המפות החדשות שהוכנו במיוחד לצוות הגדול",
            "האחראי לתיקון הנזקים הרבים שנגרמו לכביש",
            "בסופה האחרונה.",
        ]
        self.assertEqual(make([layer(paragraph(lines, 100))]).text.strip(), " ".join(lines))

    def test_the_switch_does_not_disable_other_wraps(self):
        from unittest.mock import patch

        punctuated = [TRIP[0].replace("לסיור", "לסיור,"), *TRIP[1:]]
        with patch("heocr.paragraphs.JUSTIFIED_SENTENCES", False):
            self.assertEqual(make([layer(paragraph(TRIP, 100))]).text.splitlines(), TRIP)
            self.assertEqual(make([layer(paragraph(punctuated, 100))]).text.strip(), " ".join(punctuated))

    def test_an_isolated_comma_can_be_a_label(self):
        prose = [
            "כל מי שמעוניין להצטרף לקבוצת המטיילים",
            "השכונתית, מוזמן לפגוש אותנו בשער המזרחי",
            "הסמוך למגרש החניה של מרכז המבקרים החדש",
            "ביום שישי.",
        ]
        self.assertEqual(make([layer(paragraph(prose, 100))]).text.splitlines(), prose)
        labels = [
            "צפון, הבניין האדום מול תחנת האוטובוס",
            "דרום, השער הראשי ליד המדרגות הגדולות",
            "מרכז, העץ הגבוה בפינת הרחבה המרכזית",
            "מזרח, ליד הנחל.",
        ]
        self.assertEqual(make([layer(paragraph(labels, 100))]).text.splitlines(), labels)

    def test_even_verse_turns_and_inventories_keep_their_breaks(self):
        for lines in [
            ["בין ענפי הזית עוד נחה רוח הערב בשקט",
             "וחוט של שמש מטייל לו על המים הכחולים",
             "אחרי הסירה האחרונה החוזרת הביתה באפלה",
             "על קצות הגלים."],
            ["אתה בטוח שהרכבת תגיע לתחנה עוד הערב",
             "אחרי שבע כבר אין רכבות לתחנה הצפונית",
             "ואיך נחזור עכשיו הביתה בלי אף אוטובוס",
             "ברגל כמובן."],
            ["שלוש מחברות גדולות לכתיבה ולציור ביד,",
             "שתי חבילות נייר לבן למדפסת הביתית הישנה",
             "קופסה מלאה בעפרונות חדשים מכל הצבעים",
             "ומחק קטן."],
            # Previously accepted prose. Weak openings alone are ambiguous.
            ["בבוקר יצאו ילדי השכונה לסיור בשביל החדש שמוביל",
             "מתחנת הרכבת הישנה דרך שדות החיטה והמטעים", *TRIP[2:]],
        ]:
            with self.subTest(lines=lines):
                blocks = [layer(paragraph(lines, 100, indent=10))]
                doc = make(blocks)
                off = make(blocks, join=False)
                self.assertEqual(doc.text, off.text)
                self.assertEqual(doc.markdown, off.markdown)
                self.assertEqual(parts(doc)["word/document.xml"], parts(off)["word/document.xml"])

    def test_a_dangling_word_does_not_override_turns_or_unsteady_edges(self):
        for mark in ("-", "־", "‑", "—", "«", "„", "׳", "'"):
            with self.subTest(mark=mark):
                lines = [*TRIP[:2], mark + " " + TRIP[2], TRIP[-1]]
                self.assertEqual(make([layer(paragraph(lines, 100))]).text.splitlines(), lines)
        for edge in (0, 2):
            lines = paragraph(TRIP, 100)
            lines[2][1][edge] += 1.1
            lines[3 if edge == 2 else 0][1][edge] -= 1.1
            self.assertEqual(make([layer(lines)]).text.splitlines(), TRIP)
