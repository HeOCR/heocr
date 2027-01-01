"""Invented tables with known label, unit and data positions."""

from heocr.contract import Block, Cell, Document, Page


def grid(widths, labels, count, headers=None):
    rows = []
    for i in range(count + 1):
        x = 20
        row = []
        for j, width in enumerate(widths):
            value = labels[j] if i == 0 else str(10 * i + j)
            row.append(Cell(value, bbox=[x, 90 + i * 12, x + width, 102 + i * 12]))
            x += width
        rows.append(row)
    return Block("table", page=0, cells=rows, bbox=[20, 90, x, 102 + count * 12], header_rows=headers)


def doc(*blocks):
    return Document("0" * 64, 0, "pdf", "synthetic", pages=[Page(0, 600, 850, "T1", "native")], blocks=list(blocks))


def wide():
    return grid([44] * 12, [f"חודש {i + 1}" for i in range(12)], 5, headers=1)


def captioned():
    return doc(Block("text", "סיכום התקופה", page=0),
               Block("heading", "טבלה א – מכירות הדוכן", page=0, bbox=[110, 53, 450, 65]),
               Block("text", "באלפי שקלים", page=0, bbox=[210, 68, 320, 80]),
               wide(),
               Block("text", "מקור: פנקס הדוכן", page=0, bbox=[270, 169, 510, 181]),
               Block("text", "כאן מתחיל הפרק הבא.", page=0))
