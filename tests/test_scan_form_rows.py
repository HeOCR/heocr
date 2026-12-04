"""Form values and column names read after the row they belong to."""
import unittest

from heocr.contract import Block, Line
from heocr.ocr.tesseract import OcrLine
from heocr.pdf.ocrfieldrows import detached, detached_on_tracks, header_reference, join_selected_rows
from heocr.pdf.ocrrows import Piece, TableRows, table_rows
from tests.test_ocr_rows import SCALE, line


class ScanFormRowsTest(unittest.TestCase):
    def test_partial_move_recounts_both_blocks_from_the_original_layout_words(self):
        label = Line("מספר:", [180, 40, 280, 52])
        value = Line("123", [90, 40, 130, 52])
        other = Line("דוגמה נוספת", [90, 68, 130, 80])
        host = Block("text", label.text, lines=[label],
                     ocr={"engine": "crnn", "model_sha256": "a" * 64, "layout_words": 2, "layout_confidence": 91.0})
        donor = Block("text", "123\nדוגמה נוספת", lines=[value, other], ocr={**host.ocr})
        raw = {id(row): OcrLine(row.text, row.bbox, scores)
               for row, scores in ((label, [91.0, -1]), (value, [55.0]), (other, [90.0, 70.0]))}
        blocks = [host, donor]
        join_selected_rows(blocks, [(label, value, False)], raw)
        self.assertEqual([b.text for b in blocks], ["מספר: 123", "דוגמה נוספת"])
        self.assertEqual((host.ocr["layout_words"], host.ocr["layout_confidence"]), (3, 73.0))
        self.assertEqual((donor.ocr["layout_words"], donor.ocr["layout_confidence"]), (2, 80.0))

    def test_moved_model_line_preserves_block_checks_and_layout_scores(self):
        label = Line("סכום:", [180, 40, 280, 52])
        value = Line("123", [90, 40, 130, 52])
        host = Block("text", label.text, lines=[label],
                     ocr={"engine": "tesseract", "words": 2, "mean_confidence": 87.0})
        evidence = {"first": "129", "second": "123", "used": True, "second_model": "crnn", "bbox": value.bbox}
        donor = Block("text", value.text, lines=[value], tool="crnn 1", flags=["number_readers_differ"],
                      ocr={"engine": "crnn", "model_sha256": "b" * 64, "layout_words": 1, "layout_confidence": 57.0},
                      checks={"number_readings": [evidence]})
        raw = {id(label): OcrLine(label.text, label.bbox, [90.0, 84.0]), id(value): OcrLine(value.text, value.bbox, [57.0])}
        blocks = [host, donor]
        join_selected_rows(blocks, [(label, value, False)], raw)
        self.assertEqual(blocks, [host])
        self.assertEqual(host.checks, {"number_readings": [evidence]})
        self.assertIn("number_readers_differ", host.flags)
        self.assertEqual(host.tool, "crnn 1")
        self.assertEqual(host.ocr, {"engine": "crnn", "model_sha256": "b" * 64, "layout_words": 3, "layout_confidence": 77.0})

    def test_checked_multiline_donor_keeps_its_evidence(self):
        label = Line("סכום:", [180, 40, 280, 52])
        value = Line("123", [90, 40, 130, 52])
        other = Line("יתרה 123", [90, 68, 160, 80])
        ocr = {"engine": "tesseract", "words": 2, "mean_confidence": 87.0}
        host = Block("text", label.text, lines=[label], ocr=dict(ocr))
        checks = {"number_readings": [{"first": "128", "second": "123"}]}
        donor = Block("text", "123\nיתרה 123", lines=[value, other], ocr=dict(ocr), checks=checks)
        blocks = [host, donor]
        raw = {id(row): OcrLine(row.text, row.bbox, [87.0]) for row in (label, value, other)}
        join_selected_rows(blocks, [(label, value, False)], raw)
        self.assertEqual(donor.checks, checks)
        self.assertEqual([b.text for b in blocks], ["סכום:", "123\nיתרה 123"])

    def test_header_reference_needs_an_unambiguous_opening_row(self):
        issuer = line([("המועצה המקומית", 1800, 2260)], 160, "1")
        heading = line([("אישור מגורים", 1910, 2260)], 242, "2")
        reference = line([("21-39481", 190, 344)], 159, "3")
        on_lower_row = line([("21-39481", 190, 344)], 244, "3")
        second = line([("14/08/2026", 480, 688)], 159, "4")
        self.assertEqual(header_reference([issuer, heading, reference], 2480, 3508, lambda box: box), 2)
        self.assertIsNone(header_reference([issuer, heading, on_lower_row], 2480, 3508, lambda box: box))
        self.assertIsNone(header_reference([issuer, heading, reference, second], 2480, 3508, lambda box: box))

    def test_missing_values_in_the_second_pair_join_their_printed_rows(self):
        source = [line([("שם מטופל:", 1890, 2050), ("חן לבנה", 1410, 1550), ("מספר ביקור:", 1030, 1170)], 300, "1"),
                  line([("תאריך:", 1940, 2050), ("12/10/2025", 1380, 1550), ("מטפל:", 1070, 1170)], 388, "1"),
                  line([("המשך המעקב", 1780, 2050)], 656, "2"),
                  line([("541234", 560, 730)], 305, "3"), line([("נועה גל", 585, 730)], 394, "3")]
        same = lambda box: box
        self.assertEqual(detached_on_tracks(source, SCALE, same, {}), {0: 3, 1: 4})
        self.assertEqual(detached_on_tracks([source[i] for i in (0, 2, 3, 4)], SCALE, same, {}), {})

        # A filled row establishes the same tracks even if only one value was read late.
        source[1] = line([("מטפל:", 1070, 1170), ("נועה גל", 585, 730)], 388, "1")
        self.assertEqual(detached_on_tracks(source[:-1], SCALE, same, {}), {0: 3})

    def test_nearby_column_with_captions_keeps_its_own_values(self):
        late = [line([("חשבון:", 1310, 1490)], 300, "1"), line([("תקופה:", 1300, 1490)], 388, "1"),
                line([("נכס:", 720, 820)], 470, "2"), line([("שובר:", 700, 820)], 556, "2"),
                line([("67233", 590, 700)], 300, "3"), line([("12/10/2025", 520, 700)], 388, "3")]
        self.assertEqual(detached_on_tracks(late, SCALE, lambda box: box, {}), {})
        late[2:4] = [line([("נכס:", 730, 820), ("קרקע", 646, 722)], 470, "2"),
                     line([("שובר:", 700, 820), ("46150", 616, 692)], 556, "2")]
        self.assertEqual(detached_on_tracks(late, SCALE, lambda box: box, {}), {})

    def test_detached_phone_and_date_match_their_own_labels(self):
        reading = [
            line([("טלפון לחזרה:", 1850, 2000)], 300, "1"),
            line([("תאריך הרישום", 1850, 2000)], 380, "1"),
            line([("אפשר לשמור עותק", 1700, 2000)], 490, "2"),
            line([("000-123-4567", 300, 490)], 303, "3"),
            line([("12/10/2025", 300, 490)], 377, "3"),
        ]
        self.assertEqual(detached(reading, SCALE), {0: 3, 1: 4})

    def test_three_pairs_confirm_a_common_vertical_offset(self):
        labels = [line([(text, 1850, 2000)], 300 + i * 120, "1") for i, text in
                  enumerate(("טלפון לחזרה:", "תאריך הרישום:", "תאריך מסירה:"))]
        values = [line([(text, 300, 490)], 278 + i * 120, "2") for i, text in
                  enumerate(("000-123-4567", "12/10/2025", "15/11/2025"))]
        self.assertEqual(detached(labels + values, SCALE), {0: 3, 1: 4, 2: 5})
        self.assertEqual(detached(labels[:2] + values[:2], SCALE), {})

    def test_ambiguous_and_invalid_values_stay_where_they_were(self):
        reading = [
            line([("טלפון:", 1820, 2000)], 300, "1"),
            line([("תאריך הרישום:", 1820, 2000)], 380, "1"),
            line([("000-123-4567", 400, 590)], 301, "2"),
            line([("000-654-3210", 400, 590)], 304, "3"),
            line([("32/10/2025", 400, 590)], 380, "3"),
        ]
        self.assertEqual(detached(reading, SCALE), {})

    def test_empty_fields_do_not_take_lone_values_from_left_column(self):
        # Left-column labels establish its edge without occupying the rows
        # of the two right-column blanks. The two stray values corroborate
        # each other geometrically, so distance and peer checks alone fail.
        reading = [
            line([("טלפון לחזרה:", 1860, 2000)], 300, "1"),
            line([("תאריך הרישום:", 1860, 2000)], 420, "1"),
            line([("טלפון במשרד:", 1010, 1160), ("000-123-1234", 615, 775)], 220, "2"),
            line([("תאריך מסירה:", 1025, 1160)], 540, "2"),
            line([("000-123-4567", 615, 775)], 300, "3"),
            line([("12/10/2025", 620, 775)], 420, "3"),
            line([("13/10/2025", 620, 775)], 540, "3"),
        ]
        self.assertEqual(detached(reading, SCALE), {3: 6})

    def test_wide_single_column_gap_needs_a_peer_and_has_a_limit(self):
        heading = line([("טלפון לחזרה:", 1900, 2070)], 300, "1")
        value = line([("000-123-4567", 160, 335)], 300, "2")  # 375.6 pt
        peer = line([("תאריך הרישום:", 1900, 2070), ("12/10/2025", 175, 335)], 420, "1")
        nearby = line([("000-123-4567", 1325, 1500)], 300, "2")
        self.assertEqual(detached([heading, nearby], SCALE), {0: 1})
        self.assertEqual(detached([heading, value], SCALE), {})
        self.assertEqual(detached([heading, peer, value], SCALE), {0: 2})

        # The same proof is available if the peer is already in a table.
        cells = [[Piece(peer, [word])] for word in peer.words]
        self.assertEqual(detached([heading, value], SCALE, [TableRows([cells])]), {0: 1})

        # Move the value and the peer's value together so that both tracks
        # still match, but the gap exceeds the printed form study's range.
        very_far = line([("000-123-4567", 30, 205)], 300, "2")
        far_peer = line([("תאריך הרישום:", 1900, 2070), ("12/10/2025", 45, 205)], 420, "1")
        self.assertEqual(detached([heading, far_peer, very_far], SCALE), {})

    def test_a_broken_first_data_row_does_not_strand_a_period_heading(self):
        columns = ((1840, 1940), (1300, 1440), (650, 790))
        header = ("סעיף", "2025", "רבעון 1")
        rows = [("ציוד", "190", "355"), ("קסדה", "45", "96"), ("כלים", "120", "274")]
        source = [line([(text, x0, x1)], 180, str(c)) for c, (text, (x0, x1)) in
                  enumerate(zip(header, columns, strict=True))]
        source.append(line([("תאורה", *columns[0])], 300, "0"))
        source.extend(line([(row[c], x0, x1)], 420 + 120 * r, str(c))
                      for c, (x0, x1) in enumerate(columns) for r, row in enumerate(rows))
        (table,) = table_rows(source, SCALE, rtl=True)
        self.assertEqual([[cell[0].text for cell in row] for row in table.rows], [list(row) for row in [header, *rows]])
        self.assertNotIn(source[3], table.lines)

    def test_year_and_quarter_above_amounts_are_column_names(self):
        columns = ((1840, 1940), (1300, 1440), (650, 790))
        rows = [("ציוד", "190", "355"), ("קסדה", "45", "96"), ("כלים", "120", "274")]

        def read(first, second_offset=0):
            source = [
                line([(item, x0, x1)],
                     180 + r * 120, str(c))
                for c, (x0, x1) in enumerate(columns) for r, item in
                enumerate(row[c] for row in [first, *rows])
            ]
            # Shift the heading's middle column only when testing misalignment.
            middle = source[len(rows) + 1]
            middle.bbox = [middle.bbox[0] + second_offset, middle.bbox[1],
                           middle.bbox[2] + second_offset, middle.bbox[3]]
            middle.words[0].bbox = middle.bbox[:]
            return [[" ".join(p.text for p in cell) for cell in row]
                    for table in table_rows(source, SCALE, rtl=True) for row in table.rows]

        header = ("סעיף", "2025", "רבעון 1")
        self.assertEqual(read(header), [list(row) for row in [header, *rows]])
        self.assertEqual(read(("טלפון", "2025", "רבעון 1")), [list(row) for row in rows])
        self.assertEqual(read(("סעיף:", "2025", "רבעון 1")), [list(row) for row in rows])
        self.assertEqual(read(header, 160), [list(row) for row in rows])
