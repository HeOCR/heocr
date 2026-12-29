"""Copying a justified sentence from a PDF text layer. All text and positions are invented."""

import unittest

from heocr.docx.writer import parts
from tests.test_paragraphs import SECOND, block, make, paragraph, short_lines


TRIP = [
    "בבוקר יצאו ילדי השכונה לסיור בשביל החדש שמוביל",
    "מתחנת הרכבת הישנה דרך שדות החיטה והמטעים",
    "ועד לטחנת הקמח הקטנה שעומדת כבר שנים רבות",
    "על שפת הנהר.",
]
RETURN = [
    "לקראת הערב הצטרפו ההורים אל קבוצת המטיילים",
    "והביאו איתם כיכרות לחם חמות וסלסילות של פירות",
    "כדי שכולם יוכלו לאכול ארוחה קלה לפני הנסיעה",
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
        for lines in (ragged, paragraph(TRIP, 100, ending=False), paragraph(TRIP[1:], 100),
                      paragraph(TRIP[:2], 100, ending=False) + paragraph(TRIP[2:], 100, right=SECOND)):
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
