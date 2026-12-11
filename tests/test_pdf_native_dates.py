import unittest

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf


class NativeDateTest(unittest.TestCase):
    def test_repairs_only_witnessed_year_first_calendar_dates(self) -> None:
        dates = ["2032 / 02 / 26", "2036 - 02 - 29", "2033 / 02 / 29", "15 / 10 / 2037", "2029-08-13", "2030 / 04 / 28"]
        for ruled in (True, False):
            with self.subTest(ruled=ruled):
                ys = [720 - 30 * i for i in range(len(dates) + 1)]
                xs = [60, 205, 360, 520]
                lines = [line for index, (value, y) in enumerate(zip(dates, ys)) for line in (
                    TextLine("מועד התצפית", xs[-1] - 12, y - 20),
                    TextLine("מדידה חוזרת", xs[-2] - 12, y - 20),
                    TextLine(value, xs[1] - 100, y - 20, rtl=False, single_object=index < len(dates) - 1),
                )]
                rules = ([(x, ys[0], x, ys[-1]) for x in xs]
                         + [(xs[0], y, xs[-1], y) for y in ys]) if ruled else []
                source = make_pdf([PdfPage(lines=lines, rules=rules)])
                doc = heocr.extract(source, ocr=False)
                raw = heocr.extract(source, ocr=False, repairs=False)
                (table,) = [b for b in doc.blocks if b.kind == "table"]
                (raw_table,) = [b for b in raw.blocks if b.kind == "table"]
                before = [row[-1].text for row in raw_table.cells]
                after = [row[-1].text for row in table.cells]
                self.assertEqual(before[:2], ["26 / 02 / 2032", "29 - 02 - 2036"])
                self.assertEqual(after, dates[:2] + before[2:])
                changes = [repair for repair in table.repairs if repair["rule"] == "pdf_cell_date_order"]
                self.assertEqual(sum(repair["count"] for repair in changes), 2)
                self.assertEqual(heocr.validate(doc.to_dict()), [])
