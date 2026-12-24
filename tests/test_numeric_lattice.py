"""Invented sheets only. Exercise the actual fit and the reader without an OCR executable."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

import heocr
from heocr.cli import _parser
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
from heocr.pdf import numeric_lattice as lattice
from heocr.pdf.ocrrows import Piece
from scripts.fit_numeric_lattice import train
from tests.synth.numeric_scan import numeric_sheet
from tests.test_numeric_grid import rows


def linear(intercept=1):
    def head(n, bias):
        return {"mean": [0] * n, "std": [1] * n, "beta": [bias] + [0] * n}

    return {"schema": lattice.SCHEMA, "x": head(42, 0), "y": head(42, 0), "direction": head(13, intercept)}


class LatticeTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / "private-lattice.json"

    def write(self, model):
        data = json.dumps(model).encode()
        self.path.write_bytes(data)
        return sha256(data).hexdigest()

    def test_size_shape_and_digest(self):
        pin = self.write(linear())
        with self.assertRaisesRegex(ValueError, "mismatch"):
            lattice.load(self.path, "0" * 64)
        for field, value in [
            ("mean", [0]),
            ("std", [0] * 42),
            ("beta", [float("nan")] * 43),
            ("std", ["1"] * 42),
            ("mean", [False] * 42),
        ]:
            bad = linear()
            bad["x"][field] = value
            with self.assertRaisesRegex(ValueError, "invalid numeric"):
                lattice.load(self.path, self.write(bad))
        with self.assertRaisesRegex(ValueError, "oversized"):
            lattice.load(self.path, self.write(" " * 33000))
        with self.assertRaisesRegex(ValueError, "supply both"):
            heocr.extract(b"", ocr_numeric_lattice=self.path)
        with self.assertRaisesRegex(ValueError, "supply both"):
            heocr.extract(b"", ocr_numeric_lattice_sha256=pin)
        with self.assertRaisesRegex(ValueError, "require the numeric grid"):
            heocr.extract(b"", ocr_numeric_lattice=self.path, ocr_numeric_lattice_sha256=pin, ocr_numeric_grid=False)

    def test_missing_observations_keep_logical_order_and_word_identity(self):
        for sign in (1, -1):
            model = lattice.load(self.path, self.write(linear(sign)))
            result = rows()
            for r, line in enumerate(result.lines):
                if r % 3 == 0:
                    del line.words[3]
                for word in line.words:
                    word.bbox[0] += r // 5
                    word.bbox[2] += r // 5
            table, rtl = lattice.refine(result, numeric_sheet(), model, lambda: False)
            self.assertEqual(rtl, sign == 1)
            self.assertEqual((len(table.rows), len(table.rows[0])), (20, 10))
            self.assertFalse(table.rows[0][6 if rtl else 3])
            self.assertEqual(table.rows[0][-1 if rtl else 0][0].text, "1234")
            self.assertEqual(table.cell_boxes[0][0][0] > table.cell_boxes[0][-1][0], rtl)
            self.assertCountEqual(
                [id(word) for line in result.lines for word in line.words],
                [id(word) for row in table.rows for cell in row for piece in cell for word in piece.words],
            )

    def test_the_table_of_a_hebrew_page_starts_at_the_right(self):
        # The model says left to right each time.
        model = lattice.load(self.path, self.write(linear(-1)))
        title = OcrLine("לוח מספרים לדוגמה בעברית", [20, 0, 900, 12], words=[OcrWord("לוח מספרים לדוגמה בעברית", [20, 0, 900, 12], 94)])
        for name, side, other, page, expected in (
            ("year", -1, None, [title], True), ("שורה", -1, None, [title], True),
            ("year", 0, None, [title], False),  # its years on the left
            ("שורה", 0, None, [title], True),  # words in its last column
            ("שורה", -1, "שורה", [title], True),
            ("שורה", -1, "Row", [title], False),  # names in both languages
            ("year", -1, None, [], False),  # nothing says the page is in Hebrew
            (None, -1, None, [title], True),
            (None, -1, None, [], False),
        ):
            with self.subTest(name=name, side=side, other=other, title=bool(page)):
                result = rows()
                for r, line in enumerate(result.lines):
                    if name:
                        line.words[side].text = str(1990 + r) if name == "year" else name
                    if other:
                        line.words[0].text = other
                result.lines += page
                table, rtl = lattice.refine(result, numeric_sheet(), model, lambda: False)
                self.assertEqual(rtl, expected)
                self.assertEqual(table.cell_boxes[0][0][0] > table.cell_boxes[0][-1][0], expected)
                if expected:
                    self.assertEqual(table.rows[5][0][0].words[0].text, result.lines[5].words[-1].text)

    def test_the_whole_page_tells_the_language_of_a_table_of_figures(self):
        model = lattice.load(self.path, self.write(linear(-1)))
        words = [OcrWord("פסקה בעברית מתחת ללוח המספרים", [20, 800, 900, 812], 94)]
        page = OcrResult(rows().lines + [OcrLine(words[0].text, words[0].bbox, words=words)])
        self.assertFalse(lattice.refine(rows(), numeric_sheet(), model, lambda: False)[1])
        self.assertTrue(lattice.refine(rows(), numeric_sheet(), model, lambda: False, page=page)[1])

    def test_notes_and_titles_do_not_hide_years_on_the_left(self):
        def cell(text):
            words = [OcrWord(text, [0, 0, 10, 10], 94)] if text else []
            line = OcrLine(text, [0, 0, 10, 10], words=words)
            return [Piece(line, words)] if words else []

        figures = [["12.5", "340", str(year)] for year in range(2001, 2005)]
        notes = [["הערה ארוכה מתחת ללוח", "", ""]] * 6
        for grid, expected in ((figures + notes, True), (notes, True), ([row[::-1] for row in figures[:2]] + notes, True),
                               ([row[::-1] for row in figures] + notes, False)):
            cells = [[cell(text) for text in row] for row in grid]
            page = OcrResult([piece.line for row in cells for c in row for piece in c])
            self.assertEqual(lattice.hebrew_from_the_right(cells, page), expected)
        english = OcrResult([*page.lines, OcrLine("Notes", [0, 0, 9, 9], words=[OcrWord("Notes to the table", [0, 0, 9, 9], 94)])])
        cells = [[cell(text) for text in row] for row in figures]
        self.assertFalse(lattice.hebrew_from_the_right(cells, english))

    def test_right_and_decimal_anchors(self):
        words = [
            lattice.Token(50, 10, 40, 10, "1.23"),
            lattice.Token(45, 20, 50, 10, "12.34"),
            lattice.Token(55, 30, 30, 10, "123"),
        ]
        xy = lattice._positions(words)
        np.testing.assert_allclose(xy[:, 1], [70, 70, 70])
        np.testing.assert_allclose(xy[:, 2], [45, 45, 70])
        # Choose an anchor by actual dispersion, including mixed precision.
        _, _, modes = lattice._align(xy, np.array([50.0]), 10)
        self.assertEqual(modes[0], 1)
        _, _, modes = lattice._align(np.array([[20, 40, 30], [30, 50, 30], [40, 60, 30]]), np.array([30.0]), 10)
        self.assertEqual(modes[0], 2)

    def test_fitter_uses_local_training_geometry(self):
        manifest = self.root / "train.jsonl"
        data = []
        for rtl in [False, True]:
            sheet = numeric_sheet()
            file = self.root / f"{rtl}.png"
            sheet.save(file)
            result = rows(label="שורה" if rtl else None)
            data.append(
                dict(
                    image=file.name,
                    rtl=rtl,
                    split="train",
                    words=[list(lattice._token(w)) for line in result.lines for w in line.words],
                    x=[[x, 1] for x in range(81, 910, 92)],
                    y=[[y, 1] for y in range(10, 620, 30)],
                )
            )
        manifest.write_text("".join(json.dumps(d) + "\n" for d in data))
        model = lattice.load(self.path, self.write(train(manifest)))
        self.assertEqual(model.y.mean.shape, (42,))
        self.assertTrue(np.isfinite(model.direction.beta).all())
        manifest.write_text(json.dumps(dict(data[0], split="dev")))
        with self.assertRaisesRegex(ValueError, "training"):
            train(manifest)

    def test_interpolate_only_inside_the_numeric_body(self):
        # Strong separator scores everywhere, including whitespace under the title.
        def band(y, text):
            return [lattice.Token(x, y, 20, 12, text) for x in (25, 75, 125, 175)]

        numbers = [t for y in (60, 80, 100, 140, 160, 180, 200) for t in band(y, "123")]
        tracks, _ = lattice._rows(numbers, band(20, "Title") + numbers, 12, np.ones(230))
        np.testing.assert_allclose(tracks, [20, 60, 80, 100, 120, 140, 160, 180, 200])

    def test_a_long_name_is_not_cut_between_columns(self):
        def place(words, columns, figures=(), lines=None):
            """``words`` are (left, right); ``columns`` where each one's middle fell. Figures are 20 px high."""
            items = [(lines[k] if lines else "line", None) for k in range(len(words))]
            tokens = [lattice.Token((a + b) / 2, 10.0, b - a, 20.0, "") for a, b in words]
            figure = np.array([k in figures for k in range(len(words))])
            return lattice._whole_phrases(items, tokens, np.zeros(len(words), int), np.array(columns), figure, 20.0).tolist()

        # Three words with normal spaces go where most of their width stands, a figure on its own track stays.
        self.assertEqual(place([(0, 60), (70, 130), (138, 170), (178, 200)], [0, 0, 1, 1], figures={3}), [0, 0, 0, 1])
        self.assertEqual(place([(0, 30), (38, 130), (138, 200)], [0, 1, 1]), [1, 1, 1])
        # A wide gap, a figure between them or another line keeps words apart.
        self.assertEqual(place([(0, 60), (80, 130)], [0, 1]), [0, 1])
        self.assertEqual(place([(0, 60), (65, 80), (85, 130)], [0, 1, 2], figures={1}), [0, 1, 2])
        self.assertEqual(place([(0, 60), (70, 130)], [0, 1], lines=["one", "two"]), [0, 1])

    def test_abstain_on_sparse_or_stopped_reads(self):
        model = lattice.load(self.path, self.write(linear()))
        self.assertIsNone(lattice.refine(rows(2), numeric_sheet(), model, lambda: False))
        self.assertIsNone(lattice.refine(rows(), numeric_sheet(), model, lambda: True))

    def test_cli_and_routing_with_both_fallbacks(self):
        pin = self.write(linear())
        args = _parser().parse_args(
            ["--ocr-numeric-lattice", str(self.path), "--ocr-numeric-lattice-sha256", pin, "t.pdf"]
        )
        self.assertEqual((args.ocr_numeric_lattice, args.ocr_numeric_lattice_sha256), (str(self.path), pin))
        stream = BytesIO()
        numeric_sheet().save(stream, "PNG", dpi=(300, 300))
        for n, abstain in [(20, False), (20, True), (2, False)]:
            engine = Mock(lang="heb", psm=3, version="invented", route=None, failures=0)
            engine.recognize.side_effect = lambda *args, **kw: rows(n)
            proposer = Mock(record={"name": "tableformer"})
            proposer.page_tables.return_value = []
            with (
                patch("heocr.pdf.reader.engine_for", return_value=engine),
                patch("heocr.tableformer.TableFormerProposer", return_value=proposer),
                patch("heocr.ocr.table_turns.table_turn", return_value=0) as turn,
                patch.object(
                    lattice, "refine", side_effect=(lambda *args, **kw: None) if abstain else lattice.refine
                ) as fit,
            ):
                doc = heocr.extract(
                    stream.getvalue(),
                    tables="tableformer",
                    tables_models="unused",
                    ocr_numeric_lattice=self.path,
                    ocr_numeric_lattice_sha256=pin,
                    ocr_scan_tables=False,
                    ocr_try_turns=False,
                    ocr_photo_pieces=False,
                    ocr_line_reader=False,
                    check_numbers=False,
                )
            turn.assert_called_once()
            self.assertEqual(fit.called, n == 20)
            self.assertEqual(proposer.page_tables.called, n == 2)
            self.assertEqual("ocr_numeric_grid" in doc.pages[0].flags, n == 20)
            self.assertEqual("ocr_numeric_lattice" in doc.pages[0].flags, n == 20 and not abstain)
            if n == 20:
                (table,) = [b for b in doc.blocks if b.kind == "table"]
                self.assertEqual("ocr_numeric_lattice" in table.flags, not abstain)
            self.assertEqual(doc.options["ocr"]["numeric_lattice_sha256"], pin)
            self.assertNotIn(self.path.name, json.dumps(doc.to_dict()))
            self.assertEqual(heocr.validate(doc.to_dict()), [])
