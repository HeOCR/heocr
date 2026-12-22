import random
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
    def text(self):
        return " ".join(w.text for w in self.words)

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
    return [["".join(p.text for p in cell) for cell in row] for row in rows], spans, ragged


def test_figures_go_to_the_column_they_stand_in():
    lines = [["1", "2", "3"] for _ in range(10)]
    lines[4] = ["1", None, "3"]
    lines[6] = [None, None, "3"]
    cells, spans, ragged = widened(lines)
    assert not ragged and spans == {(0, 0): 3} and cells[0] == ["total"]
    assert cells[1] == ["1", "2", "3"] and cells[5] == ["1", "", "3"] and cells[7] == ["", "", "3"]


def test_columns_are_in_reading_order():
    cells, _, _ = widened([["1", "2", "3"] for _ in range(10)], rtl=True)
    assert cells[1] == ["3", "2", "1"]


def test_a_line_of_words_spans_the_columns_and_a_stray_mark_keeps_its_place():
    lines = [["1", "2", "3"] for _ in range(12)]
    lines[0] = ["כלל", "הקבוצות", None]
    lines[5] = ["1", "ם", "3"]
    cells, spans, ragged = widened(lines, head=False)
    assert not ragged and spans == {(0, 0): 3} and cells[0] == ["כלל הקבוצות"] and cells[5] == ["1", "ם", "3"]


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


def test_stacked_lines_of_one_cell_never_share_a_row():
    ys = [100 + 20 * i for i in range(12)]
    ys[6] = ys[5] + 5  # closer than a row's step, but one line under the other
    cell = column([f"a{i}" for i in range(12)], 0, ys)
    for piece_ in cell[5:7]:
        piece_.words[0].bbox[3] = piece_.words[0].bbox[1] + 4
    rows = [[cell]]
    assert split_tall_rows(rows) == [(0, 12)] and all(len(row[0]) == 1 for row in rows)


def test_figures_fill_the_columns_only_the_header_has():
    rows = [[[piece("name", 0, 10)], [piece("a", 100, 10)], [piece("b", 200, 10)], [piece("c", 300, 10)]],
            [column([f"n{i}" for i in range(10)], 0, [100 + 20 * i for i in range(10)]), [], [], figures([["1", "2", "3"]] * 10)]]
    spans, ragged = widen_figure_columns(rows, split_tall_rows(rows), rtl=False)
    assert not ragged and spans == {} and all(len(row) == 4 for row in rows)
    assert [cell[0].text for cell in rows[0]] == ["name", "a", "b", "c"]
    assert [cell[0].text for cell in rows[1][1:]] == ["1", "2", "3"]


def test_two_columns_bridged_by_a_few_wide_figures_are_two():
    lines = figures([["1", "2"]] * 20, places=(100, 140))
    for piece_ in lines[:2]:
        piece_.words[0].bbox[2] = 138
    rows = [[lines]]
    spans, ragged = widen_figure_columns(rows, split_tall_rows(rows), rtl=False)
    assert not ragged and all(len(row) == 2 for row in rows)


def test_stacked_lines_on_a_tilted_page_keep_their_rows():
    def tilted(x):
        return [piece(f"r{i}", x, 100 + 13 * i + x // 40) for i in range(12)]  # the lines drop by most of a step across the page

    rows = [[tilted(0), tilted(100) + tilted(200) + tilted(300)]]
    assert split_tall_rows(rows) == [(0, 12)]
    assert all({p.text for cell in row for p in cell} == {f"r{i}"} and len(row[1]) == 3 for i, row in enumerate(rows))


def test_no_piece_is_lost_or_doubled():
    rng = random.Random(1)
    for _ in range(60):
        rows = [[[piece(f"{c}.{i}.{k} {rng.randrange(99)}", 300 * c + 120 * k + rng.randrange(20), 100 + rng.choice((9, 12, 20)) * i + rng.randrange(7))
                  for i in range(12) for k in range(rng.choice((1, 1, 2)))] for c in range(3)]]
        words = sorted(id(word) for cell in rows[0] for p in cell for word in p.words)
        made = split_tall_rows(rows)
        assert sorted(id(word) for row in rows for cell in row for p in cell for word in p.words) == words
        assert sum(n for _, n in made) == (len(rows) if made else 0)
        widen_figure_columns(rows, made, rtl=True)
        assert sorted(id(word) for row in rows for cell in row for p in cell for word in p.words) == words


def test_header_words_go_over_the_figures_they_name():
    ys = [100 + 20 * i for i in range(10)]
    figures = [P(None, [W(str(10 * i + k), [100 + 150 * k, y, 130 + 150 * k, y + 10]) for k in range(4)]) for i, y in enumerate(ys)]
    title = P(None, [W("both", [250, 10, 290, 20]), W("years", [295, 10, 440, 20])])
    rows = [[[P(None, [W("a", [100, 30, 120, 40])])], [title], [P(None, [W("d", [550, 30, 570, 40])])]],
            [[P(None, [W("x", [100, 60, 120, 70])])], [], [P(None, [W("y", [250, 60, 270, 70]), W("z", [400, 60, 420, 70])])]],
            [[], figures, []]]
    made = split_tall_rows(rows)
    spans, ragged = widen_figure_columns(rows, made, rtl=False)
    text = [["".join(p.text for p in cell) for cell in row] for row in rows]
    assert not ragged and spans == {(0, 1): 2}
    assert text[:3] == [["a", "both years", "d"], ["x", "y", "z", ""], ["0", "1", "2", "3"]]
