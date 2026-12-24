"""A second look at the rows and columns of a table on a scan or a photo.

heocr takes a table's grid from its ruling lines and from the gaps between its words. Where that goes wrong, rows or
columns are run together: a rule is missing or broken, or two lines stand close. For the page's largest table, when its
grid comes from rules or from the scan-table detector, a small network looks at the picture and names its rows, columns
and merged cells. Its grid is taken only if it has at least as many rows and as many columns as heocr's: with fewer it is
the network that runs them together, as it does on large tables, which it sees much reduced. The table's own words are then
put into that grid. This step reads no word again and adds or loses none, and words a space apart stay in one cell, so no
number is cut. heocr's usual checks of a table's numbers come after it and read the new cells, so a number can still come
out differently.

Two kinds of table are left alone. Dense number sheets and tables made from the places of words only have grids that the
network does not better. And a page on which heocr found no table never gets one: the network sees a table in any picture,
running text included, and is as sure of it as of a real one.

The network is PaddlePaddle's own ONNX release of SLANet_plus (Apache-2.0, ``heocr.models.TABLE_GRID``, 7.8 MB),
downloaded once, on the first table it is needed for, and run on the CPU with onnxruntime.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from heocr.pdf.ocrrows import Piece, TableRows

SIDE = 488  # the network's picture: the longer side of the table, the rest left empty
MARGIN = 0.01  # share of the page left around the table
WORD_SPACE = 0.6  # word heights: words this close are never put in two cells
TOKENS = ("sos", "<thead>", "</thead>", "<tbody>", "</tbody>", "<tr>", "</tr>", "<td", ">", "</td>",
          *(f' colspan="{n}"' for n in range(2, 21)), *(f' rowspan="{n}"' for n in range(2, 21)), "<td></td>", "eos")
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)



def network_for(doc) -> TableGrid | None:
    """The document's network, loaded once; None, with the document flag ``table_grid_unavailable``, when it cannot run here."""
    from http.client import HTTPException

    from heocr.models import TABLE_GRID, ModelError
    from heocr.ocr.crnn import _specialist_path

    key = ("table_grid",)
    if key not in doc._ocr_engines:
        try:
            doc._ocr_engines[key] = TableGrid(_specialist_path(doc, TABLE_GRID), TABLE_GRID.sha256)
            doc.components[f"table_grid:{TABLE_GRID.name}"] = f"sha256:{TABLE_GRID.sha256}"
        except (ModelError, HTTPException, ImportError, OSError, ValueError):
            doc._ocr_engines[key] = None
            doc.flags.append("table_grid_unavailable")
    return doc._ocr_engines[key]


class TableGrid:
    def __init__(self, path: Path, sha256: str):
        import onnxruntime

        data = Path(path).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError("the table network's file is not the pinned one")
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self._session = onnxruntime.InferenceSession(data, options, providers=["CPUExecutionProvider"])

    def cells(self, picture):
        """The table's cells, ``(row, column, rowspan, colspan, box)`` with columns from the left and boxes in the picture's
        pixels, and how many rows and columns there are. No cells: ``([], 0, 0)``."""
        import numpy as np
        from PIL import Image

        width, height = picture.size
        ratio = SIDE / max(width, height)
        small = picture.convert("RGB").resize((max(1, int(width * ratio)), max(1, int(height * ratio))), Image.Resampling.BILINEAR)
        values = (np.asarray(small, dtype=np.float32)[:, :, ::-1] / 255 - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
        page = np.zeros((1, 3, SIDE, SIDE), np.float32)
        page[0, :, :values.shape[0], :values.shape[1]] = values.transpose(2, 0, 1)
        boxes, scores = self._session.run(None, {self._session.get_inputs()[0].name: page})
        found, taken, row, column, opened = [], set(), 0, 0, None
        for step, index in enumerate(scores[0].argmax(axis=1)):
            token = TOKENS[index]
            if token == "eos" and step:
                break
            if token == "<tr>":
                column = 0
            elif token == "</tr>":
                row += 1
            elif token in ("<td", "<td></td>"):
                opened = [step, 1, 1]
            elif opened and "span" in token:
                opened[1 if "rowspan" in token else 2] = int(token.split('"')[1])
            if opened and token in (">", "<td></td>"):
                step, down, across = opened
                opened = None
                while (row, column) in taken:
                    column += 1
                across = next((n for n in range(across) if (row, column + n) in taken), across)
                taken |= {(row + r, column + c) for r in range(down) for c in range(across)}
                xs, ys = boxes[0, step, 0::2] * SIDE / ratio, boxes[0, step, 1::2] * SIDE / ratio
                found.append((row, column, down, across, [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]))
                column += across
        return found, max((c[0] + c[2] for c in found), default=0), max((c[1] + c[3] for c in found), default=0)


def _parts(piece: Piece) -> list[list]:
    """The piece's words in runs that stay together: a space no wider than between two words does not divide."""
    order = {id(word): k for k, word in enumerate(piece.words)}
    runs: list[list] = []
    for word in sorted(piece.words, key=lambda w: w.bbox[0]):
        if runs:
            last = max(runs[-1], key=lambda w: w.bbox[2])
            if word.bbox[0] - last.bbox[2] <= WORD_SPACE * min(word.bbox[3] - word.bbox[1], last.bbox[3] - last.bbox[1]):
                runs[-1].append(word)
                continue
        runs.append([word])
    return [sorted(run, key=lambda w: order[id(w)]) for run in runs]


def _nearest(words, cells) -> int:
    """The cell the middle of the words lies in, or else the closest one: every word gets a cell."""
    x = (min(w.bbox[0] for w in words) + max(w.bbox[2] for w in words)) / 2
    y = (min(w.bbox[1] for w in words) + max(w.bbox[3] for w in words)) / 2

    def away(k):
        x0, y0, x1, y1 = cells[k][4]
        return max(x0 - x, 0, x - x1) + 2 * max(y0 - y, 0, y - y1), (x1 - x0) * (y1 - y0)

    return min(range(len(cells)), key=away)


def worth_a_look(tables: list[TableRows]) -> TableRows | None:
    """The page's largest table, if its grid is of the kind the network can better."""
    table = max(tables, key=lambda t: sum(map(len, t.rows)), default=None)
    return table if table is not None and (table.closed or table.detector_score is not None) else None


def regrid(network: TableGrid, table: TableRows, image, rtl: bool) -> bool:
    """Give the table the network's rows and columns, in place, unless it sees fewer of them. Says whether it did."""
    x0, y0, x1, y1 = table.bbox
    side, top = MARGIN * image.width, MARGIN * image.height
    frame = [max(0, round(x0 - side)), max(0, round(y0 - top)), min(image.width, round(x1 + side)), min(image.height, round(y1 + top))]
    cells, height, width = network.cells(image.crop(frame))
    columns = max(sum(table.spans.get((r, c), 1) for c in range(len(row))) for r, row in enumerate(table.rows))
    if height < max(2, len(table.rows)) or width < max(2, columns):
        return False
    cells = [(r, width - c - across if rtl else c, down, across, [b[0] + frame[0], b[1] + frame[1], b[2] + frame[0], b[3] + frame[1]])
             for r, c, down, across, b in cells]
    held: list[list[Piece]] = [[] for _ in cells]
    for piece in (piece for row in table.rows for cell in row for piece in cell):
        parts: dict[int, list] = {}
        for run in _parts(piece):
            parts.setdefault(_nearest(run, cells), []).extend(run)
        for k, words in parts.items():
            held[k].append(Piece(piece.line, [word for word in piece.words if any(word is one for one in words)]))
    rows: list[list[list[Piece]]] = [[] for _ in range(height)]
    places: list[list[list[float]]] = [[] for _ in range(height)]
    spans, rowspans = {}, {}
    for k in sorted(range(len(cells)), key=lambda k: cells[k][:2]):
        r, _, down, across, _ = cells[k]
        if across > 1:
            spans[r, len(rows[r])] = across
        if down > 1:
            rowspans[r, len(rows[r])] = down
        rows[r].append(sorted(held[k], key=lambda p: (p.bbox[1] + p.bbox[3]) / 2))
        inside = [cells[k][4], *(piece.bbox for piece in held[k])]
        places[r].append([f(box[n] for box in inside) for n, f in enumerate((min, min, max, max))])
    table.rows, table.spans, table.rowspans = rows, spans, rowspans
    table.cell_boxes = places if table.cell_boxes is not None else None
    table.header_rows, table.row_major, table.wrapped_body = 0, False, False
    table.second_look = True
    return True
