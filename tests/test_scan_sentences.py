"""Single-sentence paragraphs on scans. All lines and boxes are invented."""

import unittest

from heocr.docx.writer import parts
from tests.test_paragraphs import GARDEN, RIGHT, SECOND, below, block, each, make, paragraph

POND = [
    "בכל בוקר יצאו ילדי הכפר מן הבתים הקטנים וחצו",
    "את השביל המתפתל בין השדות עד שהגיעו אל שפת",
    "הבריכה הישנה.",
]


def pair(words=POND, *, indent=18, next_indent=18, right=RIGHT):
    a = paragraph(words, 100, indent=indent)
    b = paragraph(GARDEN, below(a), indent=next_indent, right=right)
    return a, b


class ScanSentences(unittest.TestCase):
    def test_matching_openings_on_a_scan_in_all_views(self):
        a, b = pair()
        doc = make(each(a + b))
        record = doc.to_dict()
        expected = " ".join(POND) + "\n\n" + " ".join(GARDEN)
        self.assertEqual(doc.text.strip(), expected)
        self.assertIn(expected, doc.markdown)
        xml = parts(doc)["word/document.xml"]
        self.assertIn(" ".join(POND), xml)
        self.assertNotIn("<w:br", xml)
        self.assertEqual(doc.to_dict(), record)
        self.assertEqual(make([block(a + b)], join=False).text.splitlines(), POND + GARDEN)

    def test_only_scanned_lines_in_the_same_column(self):
        a, b = pair()
        for blocks in ([block(a + b, source="text_layer")], [block(a), block(b, source="text_layer")],
                       [block(a), block(b, page=1)], [block(a + pair(right=SECOND)[1])]):
            self.assertIn("\n".join(POND), make(blocks, pages=2).text)

    def test_need_another_opening_and_a_return_to_the_margin(self):
        a, b = pair()
        for lines in (a, a + b[:1], a + pair(next_indent=0)[1], a + pair(next_indent=28)[1],
                      pair(indent=0)[0] + b):
            self.assertIn("\n".join(POND), make([block(lines)]).text)

    def test_uncertain_edges_and_endings_keep_their_lines(self):
        for name in ("start", "end", "full", "open", "one word", "stop"):
            with self.subTest(name=name):
                a, b = pair()
                if name == "start":
                    a[2][1][2] -= 6
                elif name == "end":
                    a[1][1][0] += 6
                elif name == "full":
                    a[-1][1][0] = a[1][1][0]
                    a[-1] = ("הבריכה הגדולה שמעבר לה עמדו כמה עצים גבוהים.", a[-1][1])
                elif name == "stop":
                    a[0] = (POND[0] + ".", a[0][1])
                else:
                    a[-1] = ("הבריכה" + (" הישנה" if name == "open" else "."), a[-1][1])
                self.assertIn("\n".join(t for t, _ in a), make([block(a + b)]).text)

    def test_deliberate_lines_even_when_the_edges_match(self):
        for kind, opening in [
            ("verse", "את השמש העולה נשאנו על כפינו כל הדרך עד הים"),
            ("address", "לכבוד: כל דיירי הבניין ברחוב הנחל ליד הגשר"),
            ("list", "ב. יש להודיע לשומר בכניסה על כל חפץ שאבד"),
            ("signature", "חתימה: חברי ועד הכפר והאחראים על שער החצר"),
            ("dialogue", "— ראית את המפתח הקטן שהיה מונח על השולחן"),
            ("contents", "הדרך אל הגשר הישן וחזרה אל הכפר .........."),
            ("table note", "הערה: נתוני החודש האחרון כוללים את כל הימים"),
        ]:
            with self.subTest(kind=kind):
                rows = [opening, *POND[1:]]
                a, b = pair(rows)
                self.assertIn("\n".join(rows), make([block(a + b)]).text)
