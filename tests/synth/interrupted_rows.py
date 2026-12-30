"""Invented numbered entries with one interruption."""

from tests.test_ocr_rows import line


def ledger(*, wrap=True, extra="Delivery", shift=0, skip=0, side=0):
    lines = []
    for i in range(9):
        top = 100 + i * 82
        number = i + 1 + (skip if i > 4 else 0)
        if i == 4 and wrap:
            lines.append(line([(extra, 1100 + shift, 1170 + shift)], top - 16, "label"))
            continue
        name = "Local Door Service" if i != 4 else "Road service and delivery to all post offices in the central district"
        words = [(w, 1100 + j * 36, 1130 + j * 36) for j, w in enumerate(name.split())]
        cells = [[(str(number - (wrap and i > 4)) + ".", 1800, 1840)], words, [(str(500 + (i if not wrap else 3 * i)), 760, 860)]]
        if side:
            cells.reverse()
            cells[0] = [(cells[0][0][0], 1800, 1880)]
            cells[-1] = [(cells[-1][0][0], 760, 800)]
        lines.extend(line(c, top, str(j)) for j, c in enumerate(cells))
    return lines
