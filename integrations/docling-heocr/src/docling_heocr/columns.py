"""Preserve right-first prose columns through Docling's layout postprocessor."""

from __future__ import annotations

import re
from itertools import groupby

from docling.datamodel.base_models import Page
from docling_core.types.doc import BoundingBox, CoordOrigin, DocItemLabel
from docling_core.types.doc.page import TextCell


def _columns(lines, gap):
    """Find continuous gutters in this band using horizontal projections."""
    groups = []
    edge = -float("inf")
    for box, cell in sorted(lines, key=lambda pair: pair[0].l):
        if box.l - edge >= gap:
            groups.append([])
        groups[-1].append((box, cell))
        edge = max(edge, box.r)
    if len(groups) < 2:
        return []
    # Require parallel, multi-line Hebrew columns. Indented paragraphs
    # that start below one another do not make a column break.
    top, bottom = -float("inf"), float("inf")
    for group in groups:
        if len(group) < 2 or not any(re.search("[א-ת]", c.text) for _, c in group):
            return []
        top = max(top, min(box.t for box, _ in group))
        bottom = min(bottom, max(box.b for box, _ in group))
    if top >= bottom:
        return []
    return [
        cell
        for group in reversed(groups)
        for _, cell in sorted(group, key=lambda pair: (pair[0].t, -pair[0].r))
    ]


def order_columns(page: Page, cells: list[TextCell]) -> None:
    """Group parallel prose for assembly, keeping every cell's actual rectangle.

    Docling sorts disjoint clusters left first, but keeps cell index order
    within a cluster. Treat adjacent columns of one story as a single text
    region. Headings, tables and other non-prose regions separate stories.
    """
    assert page.size is not None
    layout = page.predictions.layout
    clusters = layout.clusters if layout else []
    barriers = [
        c.bbox.to_top_left_origin(page.size.height)
        for c in clusters
        if c.label != DocItemLabel.TEXT and c.confidence >= 0.45
    ]

    def band(item):
        box, _ = item
        if any(box.t < b.b and b.t < box.b for b in barriers):
            return None
        return sum(b.b <= box.t for b in barriers)

    lines = [
        (cell.rect.to_bounding_box().to_top_left_origin(page.size.height), cell)
        for cell in cells
    ]
    # A running title can be classified as plain text. Do not let a
    # page-wide line bridge an otherwise continuous column gutter.
    barriers.extend(box for box, _ in lines if box.width >= 0.70 * page.size.width)
    lines.sort(key=lambda item: item[0].t)
    for section, items in groupby(lines, key=band):
        if section is None:
            continue
        region = list(items)
        ordered = _columns(region, gap=0.015 * page.size.width)
        if not ordered:
            continue
        boxes = [box for box, _ in region]
        area = BoundingBox(
            l=min(b.l for b in boxes),
            r=max(b.r for b in boxes),
            t=min(b.t for b in boxes),
            b=max(b.b for b in boxes),
            coord_origin=CoordOrigin.TOPLEFT,
        )
        if layout is not None:
            prose = [
                c
                for c in layout.clusters
                if c.label == DocItemLabel.TEXT
                and area.intersection_area_with(
                    c.bbox.to_top_left_origin(page.size.height)
                )
                > 0
            ]
            if any(c.children or c.cells for c in prose):
                continue
            if prose:
                primary = max(prose, key=lambda c: c.confidence)
                removed = {c.id for c in prose}
                layout.clusters = [c for c in layout.clusters if c.id not in removed]
                layout.clusters.append(primary.model_copy(update={"bbox": area}))
        # The same OCR objects keep their coordinates and original Unicode.
        # Docling assigns their final indices in post_process_cells().
        members = {id(c) for c in ordered}
        positions = [i for i, c in enumerate(cells) if id(c) in members]
        for i, cell in zip(positions, ordered, strict=True):
            cells[i] = cell
