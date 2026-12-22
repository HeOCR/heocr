from dataclasses import dataclass

from heocr.pdf.tall_rows import TALL_LINES, split_tall_rows, widen_figure_columns


@dataclass
class W:
    text: str
    bbox: list


@dataclass
class P:
    line: object
    words: list

    @property
    def bbox(self):
        return [min(w.bbox[0] for w in self.words), min(w.bbox[1] for w in self.words),
                max(w.bbox[2] for w in self.words), max(w.bbox[3] for w in self.words)]


def piece(text, x, y):
    words = [W(t, [x + 40 * i, y, x + 40 * i + 30, y + 10]) for i, t in enumerate(text.split())]
    return P(None, words)


def column(texts, x, ys):
    return [piece(t, x, y) for t, y in zip(texts, ys)]


def test_tall_row_becomes_one_row_per_line():
    ys = [100 + 20 * i for i in range(10)]
    rows = [[[piece("head", 0, 10)], [piece("head", 100, 10)]],
            [column([f"a{i}" for i in range(10)], 0, ys), column([f"b{i}" for i in range(10)], 100, ys)]]
    made = split_tall_rows(rows)
    assert made == [(1, 10)] and len(rows) == 11
    assert [row[0][0].words[0].text for row in rows[1:]] == [f"a{i}" for i in range(10)]
    assert rows[0][0][0].words[0].text == "head"


def test_columns_with_different_line_counts_align_by_position():
    ys = [100 + 20 * i for i in range(10)]
    ys_b = [y for i, y in enumerate(ys) if i != 3]  # one cell has no line at the fourth place
    rows = [[column([f"a{i}" for i in range(10)], 0, ys), column([f"b{i}" for i in range(9)], 100, ys_b)]]
    split_tall_rows(rows)
    assert len(rows) == 10 and rows[3][1] == [] and rows[4][1][0].words[0].text == "b3"


def test_short_or_mixed_rows_stay():
    ys = [100 + 20 * i for i in range(TALL_LINES - 1)]
    rows = [[column(["x"] * (TALL_LINES - 1), 0, ys)]]
    assert split_tall_rows(rows) == [] and len(rows) == 1
    ys = [100 + 20 * i for i in range(10)]
    rows = [[column(["x"] * 10, 0, ys), [piece("note", 100, 100)]]]  # one filled cell is short: the row stays
    assert split_tall_rows(rows) == [] and len(rows) == 1


def figures(lines, places=(100, 200, 300)):
    """One tall cell: a line per entry, its words at ``places`` (None: no word there)."""
    return [P(None, [W(t, [x, 100 + 20 * i, x + 30, 110 + 20 * i]) for t, x in zip(line, places) if t is not None])
            for i, line in enumerate(lines)]


def widened(lines, rtl=False, head=True):
    rows = [[[piece("total", 100, 10)]]] if head else []
    rows.append([figures(lines)])
    spans, ragged = widen_figure_columns(rows, split_tall_rows(rows), rtl)
    return [["".join(p.text for p in cell) if all(hasattr(p, "text") for p in cell) else "kept" for cell in row] for row in rows], spans, ragged


def test_figures_go_to_the_column_they_stand_in():
    lines = [["1", "2", "3"] for _ in range(10)]
    lines[4] = ["1", None, "3"]
    lines[6] = [None, None, "3"]
    cells, spans, ragged = widened(lines)
    assert not ragged and spans == {(0, 0): 3} and cells[0] == ["kept"]
    assert cells[1] == ["1", "2", "3"] and cells[5] == ["1", "", "3"] and cells[7] == ["", "", "3"]


def test_columns_are_in_reading_order():
    cells, _, _ = widened([["1", "2", "3"] for _ in range(10)], rtl=True)
    assert cells[1] == ["3", "2", "1"]


def test_a_line_of_words_spans_the_columns_and_a_stray_mark_keeps_its_place():
    lines = [["1", "2", "3"] for _ in range(12)]
    lines[0] = ["כלל", "הקבוצות", None]
    lines[5] = ["1", "ם", "3"]
    cells, spans, ragged = widened(lines, head=False)
    assert not ragged and spans == {(0, 0): 3} and cells[0] == ["kept"] and cells[5] == ["1", "ם", "3"]


def test_figures_without_clear_columns_change_nothing():
    rows = [[figures([["1", "2"]] * 10)]]
    for i, piece_ in enumerate(rows[0][0]):  # each line stands further to the right: no space runs down between them
        for word in piece_.words:
            word.bbox[0] += 25 * i
            word.bbox[2] += 25 * i
    made = split_tall_rows(rows)
    assert widen_figure_columns(rows, made, rtl=False) == ({}, True) and all(len(row) == 1 for row in rows)


def test_words_and_single_figures_stay_one_column():
    for lines in ([["אבג", "דהו", "זחט"]] * 10, [["1", None, None]] * 10):
        rows = [[figures(lines)]]
        assert widen_figure_columns(rows, split_tall_rows(rows), rtl=False) == ({}, False) and all(len(row) == 1 for row in rows)
