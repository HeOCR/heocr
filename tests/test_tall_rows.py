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


def test_figure_columns_widen_with_spans():
    ys = [100 + 20 * i for i in range(10)]
    rows = [[[piece("head", 0, 10)], [piece("total", 100, 10)]],
            [column([f"a{i}" for i in range(10)], 0, ys), column(["1,0 2,0 3,0"] * 10, 100, ys)]]
    made = split_tall_rows(rows)
    spans, ragged = widen_figure_columns(rows, made, rtl=False)
    assert not ragged and spans == {(0, 1): 3} and len(rows[0]) == 2 and len(rows[1]) == 4
    assert [p[0].words[0].text for p in rows[1][1:]] == ["1,0", "2,0", "3,0"]


def test_figure_columns_need_agreement_and_figures():
    ys = [100 + 20 * i for i in range(10)]
    texts = ["1 2 3"] * 8 + ["1 2", "1 2"]  # 80% agree: not enough
    rows = [[column(texts, 100, ys)]]
    assert widen_figure_columns(rows, split_tall_rows(rows), rtl=False) == ({}, True) and len(rows[0]) == 1
    rows = [[column(["אבג דהו"] * 10, 100, ys)]]  # words, not figures
    assert widen_figure_columns(rows, split_tall_rows(rows), rtl=False) == ({}, False)
