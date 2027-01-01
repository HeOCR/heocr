"""A line box changes height in continuous prose. All text and boxes are invented."""

import unittest

from heocr import paragraphs as layout
from tests.test_paragraphs import block, make, paragraph, short_lines

LINES = [
    "הרוח נשבה בחצר, ובין העצים הסמוכים נמתח שביל צר",
    "המגיע עד לבית הספר הישן. כשירד הערב פנה השומר אל",
    "המחסן שבקצה הדרך, לקח משם את המפתח וצעד לעבר",
    "השער הרחוק, נעל אותו בזהירות רבה וחזר אל",
    "הכיתה האחרונה כדי לבדוק שכל החלונות נשארו סגורים",
    "למרות הגשם שירד באותו ערב, והמשיך ללכת עד שהגיע",
    "אל משרדו שבקצה השביל.",
]


def passage():
    pairs = paragraph(LINES, 100)
    _, box = pairs[3]
    box[1] -= 1.5
    box[3] += 1.5
    return pairs


class WithinPageTest(unittest.TestCase):
    def test_tall_box_inside_a_sentence(self) -> None:
        for source in ("ocr", "text_layer"):
            with self.subTest(source=source):
                body = block(passage(), source=source)
                doc = make([body])
                self.assertEqual(doc.text, " ".join(LINES) + "\n")
                self.assertEqual(body.text, "\n".join(LINES))
                self.assertEqual(make([body], join=False).text, body.text + "\n")

    def test_last_line_a_little_below_the_baseline(self) -> None:
        lines = paragraph(LINES, 100)
        last = lines[-1][1]
        last[1] += 4
        last[3] += 4
        self.assertEqual(make([block(lines)]).text, " ".join(LINES) + "\n")

    def test_no_new_join_before_an_item_or_another_speaker(self) -> None:
        for start in ("החלטה", "הוחלט", "הצבעה", "תוצאות ההצבעה", "דוברת:", "היו״ר", "א.", "–", "14.2.2031"):
            with self.subTest(start=start):
                pairs = passage()
                text, box = pairs[4]
                pairs[4] = (start + " " + text[len(start) + 1:], box)
                self.check_unchanged([block(pairs)])

    def test_no_boundary_crosses_a_block_or_a_page(self) -> None:
        pairs = passage()
        for page in (0, 1):
            self.check_unchanged([block(pairs[:4]), block(pairs[4:], page=page)])

    def test_layout_lookalikes(self) -> None:
        for name, texts in {
            "verse": ["אור אחרון עלי שלכת", "צל העץ נופל לאט", "שוב הביתה היא הולכת"],
            "address": ["לכבוד ועד הכפר", "רחוב הציפורים", "תיבת דואר 42"],
            "unmarked list": ["הכנת הציוד למפגש הבוקר", "איסוף המפות והכלים", "יציאה משותפת"],
            "signature": ["בברכה", "ניצן גבעול", "ועד הכפר"],
            "table notes": ["הערות לטבלה", "המספרים מעוגלים", "מקור: מחברת הכפר"],
            "heading": ["איסוף הזרעים בחורף", "והכנות לקראת האביב"],
            "title page": ["מדריך לציפורים", "מהדורה מעודכנת", "סדרת הטבע"],
        }.items():
            with self.subTest(name=name):
                pairs = passage()[:4] + short_lines(texts, 156)
                self.check_unchanged([block(pairs)])

    def check_unchanged(self, blocks) -> None:
        for source in ("ocr", "text_layer"):
            for b in blocks:
                b.source = source
            lines = layout._page_lines(blocks, {id(b): i for i, b in enumerate(blocks)}, None)
            layout._runs(lines)
            layout._measure(lines)
            before = layout._relations(lines)
            after = before.copy()
            layout._prose_breaks(lines, after)
            self.assertEqual(after, before)
