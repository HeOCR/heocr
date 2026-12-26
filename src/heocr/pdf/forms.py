"""Where an object inside a form stands on the page.

A PDF can keep part of a page as a form (a page in a page) and draw it moved or scaled. pdfium gives the objects inside with
places of the form's own space, and gives characters in the page's: without the form's matrix, a table's lines are not where
its text is.
"""

Matrix = tuple[float, float, float, float, float, float]
SAME: Matrix = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def form_matrix(obj) -> Matrix:
    """The matrix from the space of a pypdfium2 object's places to the page's: that of its form, and of each form around it."""
    out = SAME
    form = obj.container
    while form is not None:
        out = _then(out, form.get_matrix().get())
        form = form.container
    return out


def placed(matrix: Matrix, box) -> tuple[float, float, float, float]:
    """A box (left, bottom, right, top) after ``matrix``: the box around its four corners."""
    if matrix == SAME:
        return tuple(box)
    corners = [point(matrix, x, y) for x in (box[0], box[2]) for y in (box[1], box[3])]
    xs, ys = zip(*corners)
    return min(xs), min(ys), max(xs), max(ys)


def page_bounds(obj) -> tuple[float, float, float, float]:
    """An object's bounds (left, bottom, right, top) on the page."""
    return placed(form_matrix(obj), obj.get_bounds())


def point(matrix: Matrix, x: float, y: float) -> tuple[float, float]:
    a, b, c, d, e, f = matrix
    return a * x + c * y + e, b * x + d * y + f


def _then(first: Matrix, second: Matrix) -> Matrix:
    a, b, c, d, e, f = first
    return (*(v - w for v, w in zip(point(second, a, b), second[4:])), *(v - w for v, w in zip(point(second, c, d), second[4:])), *point(second, e, f))
