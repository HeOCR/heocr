import io
import unittest
import zipfile
from dataclasses import replace

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf

XS = (100, 225, 350, 475)
HEADER = ("כמות", "קטגוריה", "פריט")


def fragment(y, rows, extra=(), header=HEADER):
    ys = [y - 30 * i for i in range(len(rows) + 2)]
    rules = [(XS[c], y, XS[c + 1], y) for y in ys for c in range(3)]
    rules += [(x, a, x, b) for x in XS for a, b in zip(ys, ys[1:])]
    lines = [TextLine(text, XS[c + 1] - 8, ys[r] - 20)
             for r, row in enumerate([header, *rows]) for c, text in enumerate(row)]
    return PdfPage(lines=lines + list(extra), rules=rules)


def form_part(y, rows, extra=(), xs=XS):
    """A question / answer / comment table with no header row, its top rule at ``y`` (from the bottom)."""
    ys = [y - 30 * i for i in range(len(rows) + 1)]
    rules = [(xs[c], y, xs[c + 1], y) for y in ys for c in range(3)]
    rules += [(x, a, x, b) for x in xs for a, b in zip(ys, ys[1:])]
    lines = [TextLine(text, xs[c + 1] - 8, ys[r] - 20) for r, row in enumerate(rows) for c, text in enumerate(row) if text]
    return PdfPage(lines=lines + list(extra), rules=rules)


# Left to right: comment, answer, question (RTL: the question is the rightmost cell).
FIRST = [("", "כן", "קיים ציוד תקין"), ("נדרש מעקב", "לא", "האם בוצעה בדיקה"), ("", "12", "פריטים שנבדקו"), ("", "", "פירוט הבדיקה")]
SECOND = [("נבדק במחסן", "0", "פריטים חסרים"), ("", "כן", "נדרש ציוד נוסף")]


def sample():
    return make_pdf([
        fragment(150, [("2", "אור", "סגול"), ("9", "צל", "ירוק")]),
        fragment(803, [("4", "צל", "צהוב"), ("7", "אור", "אדום")]),
    ])


class TableContinuationsTest(unittest.TestCase):
    def test_api_preserves_physical_tables_and_joins_both_exports(self):
        data = sample()
        base = heocr.extract(data, ocr=False)
        joined = heocr.extract(data, ocr=False, join_tables=True)
        self.assertEqual(len(base.tables_csv()), 2)
        self.assertEqual(joined.text, base.text)
        blocks = [b for b in joined.blocks if b.kind == "table"]
        self.assertEqual([b.checks["table_continuation"]["part"] for b in blocks], [0, 1])
        (csv,) = joined.tables_csv()
        self.assertEqual(csv.splitlines(), ["פריט,קטגוריה,כמות", "סגול,אור,2", "ירוק,צל,9", "צהוב,צל,4", "אדום,אור,7"])
        self.assertEqual(heocr.validate(joined.to_dict()), [])
        with zipfile.ZipFile(io.BytesIO(joined.to_xlsx())) as file:
            self.assertNotIn("xl/worksheets/sheet2.xml", file.namelist())
            self.assertEqual(file.read("xl/worksheets/sheet1.xml").decode().count("קטגוריה"), 1)

    def word_tables(self, doc):
        return [[[cell.text for cell in row] for row in b.cells] for b in heocr.extract(doc.to_docx()).blocks if b.kind == "table"]

    def test_markdown_and_word_write_the_joined_table_once(self):
        data = sample()
        base = heocr.extract(data, ocr=False)
        joined = heocr.extract(data, ocr=False, join_tables=True)
        self.assertEqual(base.markdown.count("|---|---|---|"), 2)
        self.assertEqual(joined.markdown.count("|---|---|---|"), 1)
        rows = [line for line in joined.markdown.splitlines() if line.startswith("| ")]
        self.assertEqual(rows, ["| פריט | קטגוריה | כמות |", "| סגול | אור | 2 |", "| ירוק | צל | 9 |", "| צהוב | צל | 4 |", "| אדום | אור | 7 |"])
        self.assertLess(joined.markdown.index("<!-- page 2 -->"), joined.markdown.index("table above goes on here"))
        self.assertEqual([len(table) for table in self.word_tables(base)], [3, 3])
        self.assertEqual([len(table) for table in self.word_tables(joined)], [5])

    def test_row_cut_by_the_page_is_one_row(self):
        doc = heocr.extract(make_pdf([form_part(160, FIRST), form_part(803, SECOND)]), ocr=False, join_tables=True)
        first, second = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual(second.checks["table_continuation"]["part"], 1)
        self.assertEqual(doc.markdown.count("| פירוט הבדיקה |"), 1)
        second.flags = [*second.flags, "table_row_continuation"]  # as a row whose lines go on over the page
        first.cells[-1][0].note_refs = [{"kind": "footnote", "id": "1", "offset": 5}]
        second.cells[0][0].note_refs = [{"kind": "footnote", "id": "2", "offset": 6}]
        self.assertIn("| פירוט[^1] הבדיקה<br>פריטים[^2] חסרים | 0 | נבדק במחסן |", doc.markdown)
        self.assertEqual([len(table) for table in self.word_tables(doc)], [5])
        self.assertEqual((first.cells[-1][0].text, second.cells[0][0].text), ("פירוט הבדיקה", "פריטים חסרים"))  # the record keeps its parts
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_new_labels_after_a_total_with_a_blank_corner(self):
        first = fragment(170, [("8", "עץ", "מדף"), ("8", "", 'סה"כ')])
        second = fragment(803, [("5", "ארגז", "חצר")], header=("כמות", "משלוח", ""))
        data = make_pdf([first, second])
        physical = heocr.extract(data, ocr=False)
        joined = heocr.extract(data, ocr=False, join_tables=True)
        self.assertEqual(len(physical.tables_csv()), 2)
        self.assertEqual(joined.tables_csv(), physical.tables_csv())
        self.assertEqual(joined.text, physical.text)
        self.assertFalse(any("table_continuation" in b.flags for b in joined.blocks))

    def test_total_alone_allows_repeated_header_and_body_rows(self):
        first = fragment(170, [("8", "עץ", "מדף"), ("8", "", "סך הכול")])
        rows = [("3", "בד", "וילון"), ("5", "עץ", "ארון")]
        for second in (fragment(803, rows), form_part(803, rows)):
            doc = heocr.extract(make_pdf([first, second]), ocr=False, join_tables=True)
            (csv,) = doc.tables_csv()
            self.assertIn("סך הכול", csv)
            self.assertEqual(len(csv.splitlines()), 5)

    def test_running_title_and_folio_between_matching_fragments(self):
        def furniture(n):
            return [TextLine("רשימת גוונים", 410, 755), TextLine(f"עמוד {n} מתוך 20", 340, 75)]

        first = fragment(215, [("2", "אור", "סגול"), ("9", "צל", "ירוק")], furniture(8))
        second = fragment(710, [("4", "צל", "צהוב")], furniture(9))
        doc = heocr.extract(make_pdf([first, second]), ocr=False, join_tables=True)
        tables = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual([b.page for b in tables], [0, 1])
        self.assertEqual([b.checks["table_continuation"]["part"] for b in tables], [0, 1])
        self.assertEqual(len(doc.tables_csv()), 1)
        self.assertEqual(len(doc.tables_csv()[0].splitlines()), 4)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

        for extra in (furniture(12), [*furniture(9), TextLine("פסקה חדשה", 460, 727)],
                      [TextLine("רשימת עצים", 410, 755), furniture(9)[1]]):
            other = fragment(710, [("4", "צל", "צהוב")], extra)
            separate = heocr.extract(make_pdf([first, other]), ocr=False, join_tables=True)
            self.assertEqual(len(separate.tables_csv()), 2)

    def test_running_title_alone_cannot_link_a_single_summary_row(self):
        title = [TextLine("מסמך דוגמאות", 410, 755)]
        first = fragment(180, [("2", "אור", "סגול")], title)
        second = fragment(710, [("4", "צל", "צהוב")], title)
        doc = heocr.extract(make_pdf([first, second]), ocr=False, join_tables=True)
        self.assertEqual(len(doc.tables_csv()), 2)

    def test_headings_between_fragments_or_conflicting_headers_abstain(self):
        first = fragment(150, [("2", "אור", "סגול"), ("9", "צל", "ירוק")])
        variants = (
            fragment(710, [("4", "צל", "צהוב")], extra=[TextLine("טבלה אחרת", 450, 767)]),
            fragment(803, [("4", "צל", "צהוב")], header=("מחיר", "קטגוריה", "פריט")),
        )
        for next_page in variants:
            with self.subTest():
                doc = heocr.extract(make_pdf([first, next_page]), ocr=False, join_tables=True)
                self.assertTrue(all("table_continuation" not in b.flags for b in doc.blocks))
                self.assertEqual(len(doc.tables_csv()), 2)


class HeaderlessContinuationTest(unittest.TestCase):
    """A form table that runs on to the next page without repeating a header (an outside retest's inspection forms)."""

    def joined(self, *pages):
        return heocr.extract(make_pdf(list(pages)), ocr=False, join_tables=True)

    def links(self, doc):
        return [(b.checks or {}).get("table_continuation") for b in doc.blocks if b.kind == "table"]

    def test_the_same_columns_at_the_page_edges_join_without_a_header(self):
        doc = self.joined(form_part(150, FIRST), form_part(803, SECOND))
        self.assertEqual(self.links(doc), [
            {"group": "table-p1", "part": 0, "repeated_header_rows": 0},
            {"group": "table-p1", "part": 1, "repeated_header_rows": 0, "basis": "columns"},
        ])
        (csv,) = doc.tables_csv()
        rows = csv.splitlines()
        self.assertEqual(len(rows), 6)  # no row dropped as a header
        self.assertEqual(rows[3], "פירוט הבדיקה,,")  # the row with no answer stays, its answer empty
        self.assertEqual(rows[4], "פריטים חסרים,0,נבדק במחסן")  # a printed 0 stays a value
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_heading_below_the_table_on_the_next_page_does_not_stop_the_join(self):
        doc = self.joined(form_part(150, FIRST), form_part(803, SECOND, extra=[TextLine("בדיקה תקופתית", 470, 700)]))
        self.assertEqual(self.links(doc)[1]["basis"], "columns")

    def test_parts_that_are_not_one_table_abstain(self):
        variants = {
            "a heading above the next part": form_part(760, SECOND, extra=[TextLine("נושא חדש", 470, 800)]),
            "other columns": form_part(803, SECOND, xs=(100, 260, 350, 475)),
            "a first row that is a header of its own": form_part(803, [("הערה", "תשובה", "שאלה"), *SECOND]),
        }
        for name, next_page in variants.items():
            with self.subTest(name):
                doc = self.joined(form_part(150, FIRST), next_page)
                self.assertEqual(self.links(doc), [None, None])
                self.assertEqual(len(doc.tables_csv()), 2)

    def test_a_repeated_header_is_still_joined_by_its_header(self):
        doc = heocr.extract(sample(), ocr=False, join_tables=True)
        self.assertEqual([link["repeated_header_rows"] for link in self.links(doc)], [0, 1])
        self.assertEqual(self.links(doc)[1]["basis"], "header")

    def test_a_part_cut_by_the_page_bottom_goes_on_with_a_row_of_labels(self):
        # Every cell of the next page's first row holds words, as a header's would; its answer is one the earlier
        # part already gave in that column, and the earlier part runs into the bottom margin.
        doc = self.joined(form_part(150, FIRST), form_part(803, [("אין הערות", "כן", "החדר מסודר"), *SECOND]))
        self.assertEqual(self.links(doc), [
            {"group": "table-p1", "part": 0, "repeated_header_rows": 0},
            {"group": "table-p1", "part": 1, "repeated_header_rows": 0, "basis": "page_bottom"},
        ])
        (csv,) = doc.tables_csv()
        self.assertEqual(len(csv.splitlines()), 7)  # the row of labels stays a row
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_row_of_labels_after_a_part_ending_mid_page_abstains(self):
        # The same rows, but the earlier table ends in the middle of its page: an unrelated table follows.
        doc = self.joined(form_part(500, FIRST), form_part(803, [("אין הערות", "כן", "החדר מסודר"), *SECOND]))
        self.assertEqual(self.links(doc), [None, None])
        doc = self.joined(form_part(500, FIRST), form_part(803, SECOND))
        self.assertEqual(self.links(doc), [None, None])

    def test_without_join_tables_nothing_is_linked(self):
        pages = [form_part(150, FIRST), form_part(803, [("אין הערות", "כן", "החדר מסודר"), *SECOND])]
        doc = heocr.extract(make_pdf(pages), ocr=False)
        self.assertFalse([b for b in doc.blocks if b.checks and ("table_continuation" in b.checks or "heading_continuation" in b.checks)])


BODY = [TextLine("פסקה ראשונה של גוף העמוד שממשיכה עד סוף השורה הזאת", 540, 780 - 16 * i) for i in range(3)]
PROSE = [TextLine("לא נבדק בביקור זה מפני שהצוות לא היה במקום", 540, 790), TextLine("ועוד שורה של הסבר שממשיכה את הפסקה", 540, 774)]


class HeadingContinuationTest(unittest.TestCase):
    """A heading left at the very bottom of a page and the paragraph it introduces at the top of the next."""

    def links(self, pages, **options):
        doc = heocr.extract(make_pdf(pages), ocr=False, **{"join_tables": True, **options})
        return doc, [(b.page, b.text.split("\n")[0], b.checks["heading_continuation"]) for b in doc.blocks
                     if b.checks and "heading_continuation" in b.checks]

    def test_a_heading_at_the_page_bottom_is_linked_to_the_prose_on_the_next_page(self):
        doc, links = self.links([PdfPage(lines=BODY + [TextLine("נוכחות צוות", 540, 90, size=14)]), PdfPage(lines=PROSE)])
        self.assertEqual(links, [
            (0, "נוכחות צוות", {"group": "heading-p1", "part": 0}),
            (1, PROSE[0].text, {"group": "heading-p1", "part": 1}),
        ])
        self.assertFalse([b for b in doc.blocks if b.kind == "table"])  # not a pair of table cells
        self.assertIn("heading_continuation", doc.blocks[1].flags)
        self.assertEqual(doc.text, heocr.extract(make_pdf([PdfPage(lines=BODY + [TextLine("נוכחות צוות", 540, 90, size=14)]),
                                                            PdfPage(lines=PROSE)]), ocr=False).text)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_heading_mid_page_is_not_linked(self):
        _, links = self.links([PdfPage(lines=BODY + [TextLine("נוכחות צוות", 540, 450, size=14)]), PdfPage(lines=PROSE)])
        self.assertEqual(links, [])

    def test_a_heading_with_text_below_it_or_a_long_last_line_is_not_linked(self):
        variants = {
            "a paragraph below the heading": BODY + [TextLine("נוכחות צוות", 540, 140, size=14)]
            + [TextLine("פסקה שלמה מתחת לכותרת שממשיכה עד סוף השורה הזאת", 540, 110 - 16 * i) for i in range(3)],
            "a sentence, not a heading": BODY + [TextLine("זהו משפט שלם שמסתיים בנקודה.", 540, 90)],
        }
        for name, lines in variants.items():
            with self.subTest(name):
                _, links = self.links([PdfPage(lines=lines), PdfPage(lines=PROSE)])
                self.assertEqual(links, [])

    def test_prose_below_the_top_of_the_next_page_is_not_linked(self):
        late = [TextLine(line.text, line.x, line.y - 400) for line in PROSE]
        _, links = self.links([PdfPage(lines=BODY + [TextLine("נוכחות צוות", 540, 90, size=14)]), PdfPage(lines=late)])
        self.assertEqual(links, [])

    def test_off_without_join_tables(self):
        _, links = self.links([PdfPage(lines=BODY + [TextLine("נוכחות צוות", 540, 90, size=14)]), PdfPage(lines=PROSE)],
                              join_tables=False)
        self.assertEqual(links, [])



# Invented form-report pages: numbered topics, short subheadings, and question / answer rows.
PARAGRAPH = [TextLine("המעלית נבדקה בשבוע שעבר ונמצאה תקינה לגמרי", 540, 790),
             TextLine("ובדיקה נוספת נקבעה לחודש הבא בבוקר", 540, 774)]
ROWS = [("האם הדלת הראשית ננעלת", "כן"), ("האם יש מטף בכל קומה", "לא"), ("האם המדרגות מוארות", "כן")]


def lowered(lines, by):
    return [TextLine(line.text, line.x, line.y - by, line.size) for line in lines]


class ConservativeHeadingContinuationTest(unittest.TestCase):
    """Only a line set off as a heading at a page bottom is linked, and only to prose that opens no section of its own."""

    def links(self, pages):
        doc = heocr.extract(make_pdf(pages), ocr=False, join_tables=True)
        return [(b.page, b.text.split("\n")[0]) for b in doc.blocks if b.checks and "heading_continuation" in b.checks]

    def test_a_heading_after_a_table_is_linked_to_the_short_answer_opening_the_next_page(self):
        first = form_part(330, FIRST, extra=[TextLine("בדיקת מעליות", 470, 110, size=14)])
        second = form_part(700, SECOND, extra=[TextLine("לא נמדד היום", 460, 790), TextLine("שער ראשי", 470, 730)])
        self.assertEqual(self.links([first, second]), [(0, "בדיקת מעליות"), (1, "לא נמדד היום")])

    def test_an_answer_just_under_its_subheading_is_not_a_heading(self):
        page = PdfPage(lines=BODY + [TextLine("תצפית בחצר", 540, 130), TextLine("לא נמדד היום", 530, 104)])
        self.assertEqual(self.links([page, PdfPage(lines=PARAGRAPH)]), [])

    def test_a_numbered_topic_or_item_opening_the_next_page_is_not_linked(self):
        page = PdfPage(lines=BODY + [TextLine("בדיקת מעליות", 540, 90)])
        for opening in ("פרק 4: גינה ושבילים", "4. גינה ושבילים", "4) גינה ושבילים", "2.1 גינה ושבילים"):
            with self.subTest(opening):
                nxt = PdfPage(lines=[TextLine(opening, 540, 790)] + lowered(PARAGRAPH, 40))
                self.assertEqual(self.links([page, nxt]), [])

    def test_the_last_entry_of_a_table_of_contents_is_not_linked(self):
        entries = ["ארכיון מסמכים", "חדר כביסה", "מחסן ציוד", "חניה ושער", "תאורת חוץ", "גינה ושבילים"]
        titles = PdfPage(lines=[TextLine("תוכן העניינים", 540, 780)]
                         + [TextLine(text, 540, 100 + 60 * (len(entries) - 1 - i)) for i, text in enumerate(entries)])
        leaders = PdfPage(lines=BODY + [TextLine(f"{text} .......... {n}", 540, 100 + 60 * (2 - n))
                                        for n, text in enumerate(entries[-3:])])
        for name, page in {"short titles": titles, "dot leaders": leaders}.items():
            with self.subTest(name):
                self.assertEqual(self.links([page, PdfPage(lines=PARAGRAPH)]), [])

    def test_a_question_cut_by_the_page_break_is_not_a_heading(self):
        rows = [TextLine(text, x, 220 - 40 * i) for i, (q, a) in enumerate(ROWS) for text, x in ((q, 540), (a, 300))]
        page = PdfPage(lines=BODY + rows + [TextLine("האם השער האחורי ננעל", 540, 100)])
        rest = {
            "the answer level with the rest": [TextLine("בכל לילה לפני סגירת הבניין", 540, 790), TextLine("כן", 300, 790)],
            "the answer between its lines": [TextLine("בכל לילה לפני סגירת הבניין", 540, 790), TextLine("כן", 300, 782)],
            "the answer read into the line": [TextLine("בכל לילה לפני סגירת הבניין" + " " * 6 + "כן", 540, 790)],
        }
        for name, lines in rest.items():
            with self.subTest(name):
                self.assertEqual(self.links([page, PdfPage(lines=lines + lowered(PARAGRAPH, 80))]), [])

    def test_only_a_line_that_looks_like_a_heading_beside_the_text_it_opens_is_linked(self):
        def pages(last, first=PARAGRAPH, bold=(False, False)):
            names = ["Invented-Bold" if b else "Invented" for b in bold]
            return [PdfPage(lines=BODY + [last], font_name=names[0]), PdfPage(lines=first, font_name=names[1])]

        title = [TextLine("תכנית העבודה לשנה הבאה", 540, 790, size=20)] + lowered(PARAGRAPH, 40)
        linked = [(0, "בדיקת מעליות"), (1, PARAGRAPH[0].text)]
        plain, blue = TextLine("בדיקת מעליות", 540, 90), (0, .5, .8)
        cases = {
            "larger": (pages(replace(plain, size=14)), linked),
            "of another colour": (pages(replace(plain, colour=blue)), linked),
            "bold, in slightly smaller letters": (pages(replace(plain, size=10.5), bold=(True, False)), linked),
            "the same print": (pages(plain), []),
            "smaller": (pages(replace(plain, size=9, colour=blue)), []),
            "a date before a title": (pages(TextLine("אפריל 2031", 540, 90, size=14), title), []),
            "plain before a bold line": (pages(replace(plain, colour=blue), bold=(False, True)), []),
        }
        for name, (made, expected) in cases.items():
            with self.subTest(name):
                self.assertEqual(self.links(made), expected)

    def test_a_heading_away_from_the_texts_column_is_not_linked(self):
        first = [TextLine("הדלת נבדקה", 300, 790), TextLine("ונמצאה תקינה", 300, 774)]
        page = PdfPage(lines=BODY + [TextLine("בדיקת מעליות", 540, 90, size=14)])
        self.assertEqual(self.links([page, PdfPage(lines=first)]), [])

    def test_a_heading_stands_at_its_texts_reading_edge_or_over_its_middle(self):
        from heocr.contract import Block, Page
        from heocr.pdf.table_continuations import _in_place

        page = Page(index=0, width=600, height=800, page_class="text", route="text_layer")
        for name, direction, heading, prose, expected in (
                ("the same right edge", "rtl", (440, 540), (60, 540), True),
                ("set in a little", "rtl", (400, 500), (60, 540), True),
                ("centred", "rtl", (250, 350), (60, 540), True),
                ("at the far edge", "rtl", (60, 160), (60, 540), False),
                ("over another column", "rtl", (440, 540), (60, 200), False),
                ("the same left edge", "ltr", (60, 160), (60, 540), True),
                ("at the far edge, left to right", "ltr", (440, 540), (60, 540), False)):
            with self.subTest(name):
                a, b = (Block(kind="text", direction=direction, bbox=[x0, 10, x1, 22]) for x0, x1 in (heading, prose))
                self.assertIs(_in_place(a, b, page, page), expected)


class PageCrossingTableTest(unittest.TestCase):
    """A table that crosses the page with no mark of its continuation (no repeated header, no "continued")."""

    def joined(self, *pages):
        doc = heocr.extract(make_pdf(list(pages)), ocr=False, join_tables=True)
        tables = [(b.checks or {}).get("table_continuation") for b in doc.blocks if b.kind == "table"]
        headings = [b for b in doc.blocks if b.checks and "heading_continuation" in b.checks]
        return doc, tables, headings

    def test_a_row_cut_by_the_page_break_joins_as_a_table_not_a_heading(self):
        cut = [*FIRST, ("", "", "האם השער האחורי ננעל")]
        doc, tables, headings = self.joined(form_part(180, cut), form_part(803, [("", "כן", "בכל לילה"), *SECOND]))
        self.assertEqual([link and link.get("basis") for link in tables], [None, "columns"])
        self.assertEqual(tables[0]["group"], tables[1]["group"])
        self.assertEqual(headings, [])
        (csv,) = doc.tables_csv()
        self.assertEqual(csv.splitlines()[4:6], ["האם השער האחורי ננעל,,", "בכל לילה,כן,"])

    def test_running_header_and_page_number_between_the_parts_do_not_stop_the_join(self):
        def furniture(n):
            return [TextLine("דוח תחזוקה שנתי", 400, 820, size=9), TextLine(f"עמוד {n}", 320, 20, size=9)]

        _, tables, _ = self.joined(form_part(150, FIRST, extra=furniture(1)), form_part(780, SECOND, extra=furniture(2)),
                                   PdfPage(lines=furniture(3) + BODY))
        self.assertEqual([link and link.get("basis") for link in tables], [None, "columns"])

    def test_the_same_columns_moved_across_the_page_do_not_join(self):
        shifted = tuple(x + 27 for x in XS)  # every column 4.5% of the page width to the left
        doc, tables, _ = self.joined(form_part(150, FIRST), form_part(803, SECOND, xs=shifted))
        self.assertEqual(tables, [None, None])
        self.assertEqual(len(doc.tables_csv()), 2)


class ScanTablePartsTest(unittest.TestCase):
    """Two parts the scan-table detector found: their pages are scanned at offsets of their own (heocr.pdf.scantables)."""

    PAGE = dict(width=600.0, height=850.0, page_class="T5", route="ocr")

    def part(self, x0, header, scanned=True, page=0):
        from heocr.contract import Block, Cell

        xs = [x0, x0 + 170, x0 + 340, x0 + 510]
        rows = [header, ("ביום שני", "לא", "סופי")]
        cells = [[Cell(text, bbox=[xs[c], 100 + 30 * r, xs[c + 1], 130 + 30 * r]) for c, text in enumerate(row)]
                 for r, row in enumerate(rows)]
        return Block("table", source="ocr", page=page, bbox=[x0, 100, x0 + 510, 160], direction="rtl", cells=cells,
                     flags=["unruled_table"] + (["scan_table_detected"] if scanned else []))

    def compatible(self, earlier, later):
        from heocr.contract import Page
        from heocr.pdf.table_continuations import _compatible

        return _compatible(earlier, later, Page(0, **self.PAGE), Page(1, **self.PAGE))

    def test_a_shifted_scan_still_joins(self):
        header = ("שאלה", "תשובה", "הערה")
        self.assertEqual(self.compatible(self.part(40, header), self.part(62, header, page=1)), "header")
        # Not both found by the detector: the usual slack.
        self.assertIsNone(self.compatible(self.part(40, header), self.part(62, header, scanned=False, page=1)))
        # Too far apart even for scans.
        self.assertIsNone(self.compatible(self.part(40, header), self.part(80, header, page=1)))

    def test_an_edge_two_cells_share_counts_once(self):
        """On an askew page each cell has a box of its own, so neighbours' edges lie a hair apart."""
        numbers = ("5", "כן", "")
        earlier, later = self.part(40, numbers, scanned=False), self.part(40, numbers, scanned=False, page=1)
        for row in later.cells:
            for col, cell in enumerate(row[1:], 1):
                cell.bbox[0] += .4 * col
        self.assertEqual(self.compatible(earlier, later), "columns")
        # A real gap between the cells is not one shared edge.
        for row in later.cells:
            row[1].bbox[0] += 12
        self.assertIsNone(self.compatible(earlier, later))

    def test_a_last_row_under_a_merged_cell_takes_its_columns_from_the_row_above(self):
        numbers = ("5", "כן", "")
        earlier, later = self.part(40, numbers, scanned=False), self.part(40, numbers, scanned=False, page=1)
        earlier.cells[1][0] = replace(earlier.cells[1][0], text="", bbox=None, flags=["merged_above"])
        earlier.cells[0][0].rowspan = 2
        self.assertEqual(self.compatible(earlier, later), "columns")

    def test_a_footer_of_several_lines_on_both_pages_does_not_stop_the_join(self):
        from types import SimpleNamespace

        from heocr.contract import Block, Page
        from heocr.pdf.table_continuations import mark

        def linked(second_footer, first_footer="עמוד 1 מתוך 2\nרחוב הדוגמה 5\nטלפון 000"):
            header, pages, blocks = ("שאלה", "תשובה", "הערה"), [], []
            for n, footer in enumerate((first_footer, second_footer)):
                part = self.part(40, header, scanned=False, page=n)
                part.cells.append([replace(cell, bbox=[*cell.bbox[:1], 160, cell.bbox[2], 190]) for cell in part.cells[1]])
                if n == 0:  # the first part ends at the foot of its page
                    for cell in (c for row in part.cells for c in row):
                        cell.bbox = [cell.bbox[0], cell.bbox[1] + 560, cell.bbox[2], cell.bbox[3] + 560]
                part.bbox = [40, part.cells[0][0].bbox[1], 550, part.cells[-1][0].bbox[3]]
                pages.append(Page(n, **self.PAGE))
                blocks += [part, Block("text", source="ocr", page=n, bbox=[95, 780, 492, 818], text=footer)]
            mark(SimpleNamespace(pages=pages, blocks=blocks))
            return [b for b in blocks if "table_continuation" in b.flags]

        self.assertEqual(len(linked("עמוד 2 מתוך 2\nרחוב הדוגמה 5\nטלפון 000")), 2)
        # Read a little differently on the second scan, but long and in the same place.
        self.assertEqual(len(linked("עמוד 2 מתוך 2\nרחוב הדוגמה הארוכה 5, קומה שנייה\nטלפון: 000",
                                    "עמוד 1 מתוך 2\nרחוב הדוגמה הארוכה 5, קומה שנייה\nטלפון 000")), 2)
        self.assertEqual(linked("הערה חדשה\nשאינה\nכותרת תחתונה"), [])

    def test_many_columns_run_on_past_a_footer_without_a_header(self):
        from types import SimpleNamespace

        from heocr.contract import Block, Cell, Page
        from heocr.pdf.table_continuations import mark

        def linked(columns):
            pages, blocks, xs = [], [], [40 + 510 * i / columns for i in range(columns + 1)]
            for n, top in enumerate((660, 60)):
                cells = [[Cell(str(10 * n + r) if c == 0 else "פריט", bbox=[xs[c], top + 30 * r, xs[c + 1], top + 30 * r + 30])
                          for c in range(columns)] for r in range(3)]
                pages.append(Page(n, **self.PAGE))
                blocks += [Block("table", source="ocr", page=n, bbox=[40, top, 550, top + 90], direction="rtl", cells=cells),
                           Block("text", source="ocr", page=n, bbox=[95, 780, 492, 805], text=f"{n + 28}\nהצהרת החותם")]
            mark(SimpleNamespace(pages=pages, blocks=blocks))
            return [b.checks["table_continuation"].get("basis") for b in blocks if "table_continuation" in b.flags]

        self.assertEqual(linked(5), [None, "columns"])
        self.assertEqual(linked(3), [])

    def test_a_header_read_a_little_differently(self):
        self.assertEqual(self.compatible(self.part(40, ("שאלה", "תשובה", "הערה")),
                                         self.part(40, ("שאלה", "תשובח", "הערה"), page=1)), "header")
        self.assertIsNone(self.compatible(self.part(40, ("שאלה", "תשובה", "הערה"), scanned=False),
                                          self.part(40, ("שאלה", "תשובח", "הערה"), scanned=False, page=1)))
        # Another header: no join by header, and its labels open a table of its own.
        self.assertIsNone(self.compatible(self.part(40, ("שאלה", "תשובה", "הערה")),
                                          self.part(40, ("נושא", "מקום", "שעה"), page=1)))

    def linked(self, logit, later_header=("נושא", "מקום", "שעה"), x_later=40, total=None):
        """Two scan parts on adjacent pages whose rules do not join (another header), the head's logit patched."""
        from unittest import mock

        from heocr.contract import Document, Page
        from heocr.pdf import scanlinks
        from heocr.pdf.table_continuations import mark

        earlier, later = self.part(40, ("שאלה", "תשובה", "הערה")), self.part(x_later, later_header, page=1)
        earlier.bbox, later.bbox = [40, 640, 550, 800], [x_later, 40, x_later + 510, 200]
        if total:
            earlier.cells[-1][0].text = total
            earlier.cells[-1][1].text = "18"
        earlier._scan_signature = later._scan_signature = ("ink",)
        doc = Document("0" * 64, 1, "pdf", "fixture", pages=[Page(0, **self.PAGE), Page(1, **self.PAGE)],
                       blocks=[earlier, later])
        with mock.patch.object(scanlinks, "describe", lambda page, table: table.page), \
                mock.patch.object(scanlinks, "logits", lambda pairs: [logit] * len(pairs)):
            mark(doc)
        return earlier, later

    def test_scan_link_cannot_override_new_labels_after_total(self):
        for total in ("סה״כ", "סך הכל", "Grand Total"):
            with self.subTest(total=total):
                earlier, later = self.linked(20.0, total=total)
                self.assertNotIn("table_continuation", earlier.checks or {})
                self.assertNotIn("table_continuation", later.checks)
                self.assertEqual(later.checks["scan_table"]["link_logit"], 20.0)

    def test_the_link_head_joins_what_the_rules_do_not(self):
        from heocr.pdf import scanlinks

        earlier, later = self.linked(scanlinks.LOGIT_CUT + 1)
        self.assertEqual(later.checks["table_continuation"]["basis"], "scan_link")
        self.assertEqual(later.checks["table_continuation"]["repeated_header_rows"], 0)
        self.assertEqual(earlier.checks["table_continuation"]["group"], later.checks["table_continuation"]["group"])
        self.assertEqual(later.checks["scan_table"]["link_logit"], round(scanlinks.LOGIT_CUT + 1, 3))
        # Below the head's threshold: no join, the logit recorded.
        earlier, later = self.linked(scanlinks.LOGIT_CUT - .01)
        self.assertNotIn("table_continuation", later.checks)
        self.assertIn("link_logit", later.checks["scan_table"])

    def test_a_join_by_the_rules_stays_theirs(self):
        header = ("שאלה", "תשובה", "הערה")
        earlier, later = self.linked(0.0, later_header=header, x_later=50)
        self.assertEqual(later.checks["table_continuation"]["basis"], "header")
        # The head joins a part whose header is read again: its repeated header is marked as such.
        earlier, later = self.linked(20.0, later_header=("שאלה", "תשובח", "הערה"), x_later=90)
        self.assertEqual(later.checks["table_continuation"]["basis"], "scan_link")
        self.assertEqual(later.checks["table_continuation"]["repeated_header_rows"], 1)

    def test_the_head_sure_of_no_join_undoes_the_rules_join(self):
        from heocr.pdf import scanlinks

        header = ("שאלה", "תשובה", "הערה")
        earlier, later = self.linked(scanlinks.VETO - .5, later_header=header, x_later=50)
        self.assertNotIn("table_continuation", later.checks)
        self.assertNotIn("table_continuation", earlier.checks or {})
        self.assertEqual(later.checks["scan_table"]["rule_join_vetoed"], "header")
        # Unsure: the rules' join stands.
        earlier, later = self.linked(scanlinks.VETO + .5, later_header=header, x_later=50)
        self.assertEqual(later.checks["table_continuation"]["basis"], "header")
        self.assertNotIn("rule_join_vetoed", later.checks["scan_table"])
