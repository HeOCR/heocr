"""Copying a justified sentence from a PDF text layer. All text and positions are invented.

A word that needs the next one joins its own line to the next, and no other lines."""

import unittest
from unittest.mock import patch

import heocr

from heocr.docx.writer import parts
from tests.synth.pdf import ADVANCE, DEFAULT_ADVANCE, PdfPage, TextLine, make_pdf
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


TRIP_SHOWN = [" ".join(TRIP[:2]), *TRIP[2:]]
RETURN_SHOWN = [RETURN[0], " ".join(RETURN[1:3]), RETURN[3]]


def layer(lines):
    return block(lines, source="text_layer")


def views(doc):
    return doc.text, doc.markdown, parts(doc)["word/document.xml"]


def justified_pdf(lines, *, rtl=True, size=12.0):
    """A page with these lines set flush to both edges, as a browser does: wider spaces, and the last line as it falls."""
    def width(text):
        return sum(ADVANCE.get(ch, DEFAULT_ADVANCE) for ch in text) * size / 1000

    far = max(map(width, lines[:-1]))
    drawn = []
    for i, line in enumerate(lines):
        words = line.split()
        space = width(" ") if i == len(lines) - 1 else (far - sum(map(width, words))) / (len(words) - 1)
        at = 0.0
        for word in words:
            drawn.append(TextLine(word, 545.0 - at if rtl else 60.0 + at, 780.0 - 16 * i, size, rtl))
            at += width(word) + space
    return make_pdf([PdfPage(lines=drawn)])


class JustifiedSentences(unittest.TestCase):
    def test_copy_both_columns_in_order_without_changing_the_record(self):
        right = paragraph(TRIP, 100, indent=12)
        left = paragraph(RETURN, 100, right=SECOND)
        left[1][1][0] += 0.4  # rounding of a justified edge
        blocks = [layer(right[:2]), layer(right[2:]), layer(left)]
        doc = make(blocks)
        record = doc.to_dict()
        self.assertEqual(doc.text.splitlines(), TRIP_SHOWN + RETURN_SHOWN)
        xml = parts(doc)["word/document.xml"]
        for line in (TRIP_SHOWN[0], RETURN_SHOWN[1]):
            self.assertIn(line, doc.markdown)
            self.assertIn(line, xml)
        self.assertEqual(doc.to_dict(), record)
        off = make(blocks, join=False)
        self.assertEqual(off.text.splitlines(), TRIP + RETURN)
        self.assertIn("<w:br", parts(off)["word/document.xml"])

    def test_a_phrase_over_the_border_of_two_blocks(self):
        lines = paragraph(TRIP, 100)
        self.assertEqual(make([layer(lines[:1]), layer(lines[1:])]).text.splitlines(), TRIP_SHOWN)

    def test_only_the_line_break_changes(self):
        # Nothing around it does: not the space between blocks, and no empty line in or next to the sentence.
        title = "ב. בדרך לטחנה"
        pages = {
            "a heading in the block": [layer(short_lines([title], 74) + paragraph(TRIP, 100))],
            "headings between blocks": [layer(short_lines([title], 74)), layer(paragraph(TRIP, 100)),
                                        layer(short_lines(["2. הדרך חזרה"], 170)), layer(paragraph(RETURN, 195))],
        }
        for name, blocks in pages.items():
            with self.subTest(name):
                shown = views(make(blocks))
                with patch("heocr.paragraphs.JUSTIFIED_SENTENCES", False):
                    before = views(make(blocks))
                for now, then in zip(shown[:2], before):
                    for first, second in (TRIP[:2], RETURN[1:3]):
                        then = then.replace(f"{first}\n{second}", f"{first} {second}").replace(f"{first}  \n{second}", f"{first} {second}")
                    self.assertEqual(now, then)
                self.assertNotEqual(shown[2], before[2])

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
            # Names and nouns that look like a word that needs the next.
            ["מנהלת המחלקה לקשרי קהילה נועה בת אל", "רכזת המתנדבים בשכונה המזרחית דנה כרמי",
             "אחראי הציוד והמחסן הגדול יואב בן ארי", "מזכירת הוועד."],
            ["שיר ישן על תולדותיו ומסעותיו של כל עם", "ריקוד מעגל גדול ברחבת הכפר עם התזמורת",
             "הצגת ילדים קצרה באולם הקטן שליד השער", "כיבוד קל."],
            ["כרטיסי טיסה הלוך ושוב של חברת אל על", "הסעה משדה התעופה אל המלון שבמרכז העיר",
             "ארוחת ערב משותפת על שפת הים התיכון", "לינה אחת."],
            ["ציור שמן גדול של נמל הדייגים במסגרת", "מנורת שולחן ישנה עם אהיל מבד כחול כהה",
             "שטיח צמר ארוג ביד בצבעי אדום וחום", "כיסא עץ."],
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
        self.assertEqual(make([layer(paragraph(lines, 100))]).text.splitlines(), [" ".join(lines[:2]), *lines[2:]])
        # "את" is also "you": without "ה" after it, nothing says that it needs the next word.
        lines[1] = "מפות חדשות שהוכנו במיוחד לצוות הגדול"
        self.assertEqual(make([layer(paragraph(lines, 100))]).text.splitlines(), lines)

    def test_a_word_joins_its_own_line_only(self):
        # Entries of which one wraps, and verse: the other lines have nothing to do with each other.
        for lines in (
            ["הרצאה ראשונה על תולדות היישוב הקטן ועל", "הבתים הראשונים שנבנו בו לפני מאה שנה",
             "סדנת ציור לילדים ולהורים ברחבה המרכזית", "ליד הבאר."],
            ["בלילה ירדו הכוכבים לאיטם לנוח בשקט על", "ספסל ישן שעומד לבדו בקצה הגן הגדול",
             "ירח צהוב הציץ מבעד לחלון הקטן והחשוך", "ושתק."],
        ):
            with self.subTest(lines=lines):
                self.assertEqual(make([layer(paragraph(lines, 100))]).text.splitlines(), [" ".join(lines[:2]), *lines[2:]])

    def test_every_line_that_needs_the_next(self):
        lines = ["בבוקר יצאו ילדי השכונה לסיור רגלי מן הגשר של", "תחנת הרכבת הישנה דרך שדות החיטה ומטעים של",
                 "משפחות האיכרים הוותיקות שגרות כאן שנים רבות", "על שפת הנהר."]
        self.assertEqual(make([layer(paragraph(lines, 100))]).text.splitlines(), [" ".join(lines[:3]), lines[3]])

    def test_a_direction_mark_after_the_last_word(self):
        # RLM after a Hebrew word changes nothing in how the joined line is set. Marks that open or close a stretch may.
        for mark, joins in (("\u200f", True), ("\u200e", False), ("\u202c", False), ("\u2069", False)):
            with self.subTest(mark=ascii(mark)):
                lines = [line + mark for line in TRIP[:3]] + TRIP[3:]
                shown = make([layer(paragraph(lines, 100))]).text
                self.assertEqual(shown.strip("\n").split("\n"), [" ".join(lines[:2]), *lines[2:]] if joins else lines)

    def test_read_from_a_pdf(self):
        english = ["Early in the morning every child walked along the", "river towards an old mill where their grandmother",
                   "had baked bread since she was young and lived near", "the bridge."]
        programme = ["Morning class for new swimmers meets in hall A", "Evening class for older children meets in room six",
                     "Weekend practice with the town orchestra upstairs", "Lunch served."]
        stock = ["Three boxes of coloured pencils kept beside the", "Window in the smaller classroom on floor two",
                 "Seven folding chairs borrowed from our neighbours", "One ladder."]
        for name, lines, rtl, shown in (
            ("Hebrew sentence", TRIP, True, TRIP_SHOWN),
            ("English sentence", english, False, [" ".join(english[:2]), *english[2:]]),
            ("hall A is a name", programme, False, programme),
            ("an entry opens with a capital", stock, False, stock),
        ):
            with self.subTest(name):
                data = justified_pdf(lines, rtl=rtl)
                doc = heocr.extract(data)
                self.assertEqual(doc.text.splitlines(), shown)
                self.assertEqual(heocr.extract(data, join_paragraphs=False).text.splitlines(), lines)

    def test_the_switch_does_not_disable_other_wraps(self):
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
