from types import SimpleNamespace
import unittest

from heocr.contract import Document
from heocr.ocr.pieces import Piece
from heocr.pdf import reader
from tests.synth.list_stops import page


class ListStopTest(unittest.TestCase):
    def assemble(self, labels, *, model=True, picture=True, **options):
        image, rows = page(labels, **options)
        read, pieces = [], []
        for row in rows:
            for line in row:
                x, y, u, v = line.bbox
                read.append((line, len(pieces)))
                pieces.append(Piece(((x + u) / 2, (y + v) / 2), u - x, v - y, 0))
        doc = Document("", 0, "png", "")
        doc._rtl = doc._photo = True
        doc._crnn = object() if model else None
        engine = SimpleNamespace(version="invented", lang="heb", psm=7)
        reader._pieces_to_blocks(doc, 0, engine, read, pieces, 1.0, image.width, image=image if picture else None)
        return [line.text for block in doc.blocks for line in block.lines or []]

    def test_only_the_interior_labels_of_a_list_change(self):
        self.assertEqual(self.assemble(["1.", "", ".2", "", ".3", "", ".4"]),
                         ["1. פרטי ההצעה", "פרטי ההצעה", "2. פרטי ההצעה", "פרטי ההצעה",
                          "3. פרטי ההצעה", "פרטי ההצעה", ".4 פרטי ההצעה"])

    def test_decimal_and_other_lookalikes(self):
        for labels in ([".5"], [".75%"], ["1.", "2.", "3.", "4.", ".5", "6."], [".1", ".2", ".3"], ["1.", ".2"], ["1.", ".5", "3."],
                       ["1.", ".75%", "3."], ["1.", ".02", "3."], ["1.", ".2", "4."],
                       ["1.", "2.", "3.", "4.", ".5"], ["1.", "2.5", "3."], ["1.", "-.2", "3."]):
            with self.subTest(labels=labels):
                self.assertEqual(self.assemble(labels), [f"{n} פרטי ההצעה" for n in labels])

    def test_a_fraction_after_a_wrapped_item_is_not_the_next_label(self):
        for label in (".5", ".75%", ".05", "0.5", ".2%", "-.2", ".20", ".2"):
            with self.subTest(label=label):
                result = self.assemble(["1.", "", label, "4."])
                self.assertIn(label + " פרטי ההצעה", result)

    def test_require_the_ink_and_the_layout(self):
        for options in (dict(side="none"), dict(side="right"), dict(indent=2), dict(gap=120),
                        dict(body="פרטים"), dict(body="75% בלבד"), dict(body="Rate"), dict(body="% שינוי")):
            with self.subTest(options=options):
                self.assertIn(".2 " + options.get("body", "פרטי ההצעה"), self.assemble(["1.", "", ".2", "3."], **options))

    def test_even_wrapped_decimal_explanations_need_a_list_anchor(self):
        labels = [".1", "", ".2", "", ".3", "", ".4", "", ".5", "", ".6"]
        self.assertEqual(self.assemble(labels), [(n + " " if n else "") + "פרטי ההצעה" for n in labels])

    def test_the_fraction_after_a_list_stays_a_fraction(self):
        self.assertEqual(self.assemble(["1.", "2.", "3.", "4.", "", ".5"])[-1], ".5 פרטי ההצעה")
        self.assertIn(".75% פרטי ההצעה", self.assemble(["1.", "", ".75%", "3."]))

    def test_no_line_reader_or_no_picture(self):
        for option in ("model", "picture"):
            with self.subTest(option=option):
                self.assertIn(".2 פרטי ההצעה", self.assemble(["1.", "", ".2", "3."], **{option: False}))

    def test_checks_and_boxes_survive_and_the_original_pieces_are_unchanged(self):
        from heocr.ocr.list_stops import close_stops

        image, rows = page(["1.", "", ".2", "3."])
        middle = rows[2][0]
        check = {"first": "3", "second": "2", "used": False}
        middle.number_readings = [check.copy()]
        group = [(row, i) for i, row in enumerate(rows)]
        joined = [reader._one_line(row, i) for row, i in group]
        before = list(joined[2].bbox)
        close_stops(group, joined, image)
        self.assertEqual(joined[2].text, "2. פרטי ההצעה")
        self.assertEqual(joined[2].words[0].text, "2.")
        self.assertEqual(joined[2].bbox, before)
        self.assertEqual(joined[2].words[0].bbox, middle.bbox)
        self.assertEqual(joined[2].number_readings, [check])
        self.assertEqual((middle.text, middle.words[0].text), (".2", ".2"))
