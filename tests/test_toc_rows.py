from heocr.contract import Block, Cell
from heocr.pdf.toc_rows import toc_tables_to_lists


def table(rows, flags=("unruled_table",)):
    return Block(kind="table", cells=[[Cell(text=t) for t in row] for row in rows], flags=list(flags), source="ocr")


TOC = [["1.1", "שאלת התקשורת", "3"], ["2.1", "התזה המרכזית", "3"], ["3.1", "מדוע לא", "4"]]


def test_contents_table_becomes_list_items():
    blocks = [Block(kind="text", text="a"), table(TOC), Block(kind="text", text="b")]
    assert toc_tables_to_lists(blocks, 0) == 1
    assert [b.kind for b in blocks] == ["text", "list_item", "list_item", "list_item", "text"]
    assert [b.label for b in blocks[1:4]] == ["1.1", "2.1", "3.1"]
    assert blocks[3].text == "מדוע לא 4" and "toc_list" in blocks[3].flags and "unruled_table" not in blocks[3].flags


def test_other_tables_stay():
    for rows in (TOC[:2], [r[:2] for r in TOC], [["1.1", "x", "5"], ["2.1", "yy", "3"], ["3.1", "zz", "4"]],
                 [["a", "שם", "3"], ["b", "שם", "3"], ["c", "שם", "3"]], [["1", "12", "3"], ["2", "34", "4"], ["3", "56", "5"]]):
        blocks = [table(rows)]
        assert toc_tables_to_lists(blocks, 0) == 0 and blocks[0].kind == "table"
    blocks = [table(TOC, flags=())]
    assert toc_tables_to_lists(blocks, 0) == 0
    blocks = [table(TOC)]
    assert toc_tables_to_lists(blocks, 1) == 0
