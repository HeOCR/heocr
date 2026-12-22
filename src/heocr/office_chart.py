"""The text of an Office chart (DrawingML ``c:chartSpace``): its titles, categories, series names and cached values.

A chart part carries the numbers and labels it draws as caches (``c:strCache`` / ``c:numCache``). They are read as
a table (categories down, series across) with the chart's titles before it, in the chart's own order. Nothing is
computed: values are the cached strings, which Office writes with full precision.
"""

from __future__ import annotations

from dataclasses import dataclass, field

C = "{http://schemas.openxmlformats.org/drawingml/2006/chart}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"


@dataclass
class Chart:
    titles: list[str] = field(default_factory=list)  # chart title, then axis titles
    categories: list[str] = field(default_factory=list)
    series: list[tuple[str, list[str]]] = field(default_factory=list)  # (name, one value per category)


def _rich(element) -> str:
    """The text of a ``c:tx/c:rich`` or ``c:tx/c:strRef`` title."""
    if element is None:
        return ""
    paragraphs = []
    for p in element.iter(A + "p"):
        text = "".join(t.text or "" for t in p.iter(A + "t"))
        if text.strip():
            paragraphs.append(text.strip())
    if paragraphs:
        return "\n".join(paragraphs)
    return " ".join((v.text or "").strip() for v in element.iter(C + "v") if (v.text or "").strip())


def _cache(ref) -> list[str]:
    """The points of a ``c:cat`` / ``c:val`` / ``c:tx`` reference, by index (a missing point is empty)."""
    if ref is None:
        return []
    cache = next((e for e in ref.iter() if e.tag in (C + "strCache", C + "numCache")), None)
    if cache is None:
        literal = next((e for e in ref.iter() if e.tag in (C + "strLit", C + "numLit")), None)
        cache = literal
    if cache is None:
        multi = next((e for e in ref.iter() if e.tag == C + "multiLvlStrCache"), None)
        return _multi_level(multi) if multi is not None else []
    count = cache.find(C + "ptCount")
    size = int(count.get("val", "0")) if count is not None and (count.get("val") or "").isdigit() else 0
    points: dict[int, str] = {}
    for pt in cache.findall(C + "pt"):
        index = pt.get("idx", "")
        value = pt.find(C + "v")
        if index.isdigit() and value is not None:
            points[int(index)] = (value.text or "").strip()
    size = max(size, max(points, default=-1) + 1)
    return [points.get(i, "") for i in range(size)]


def _multi_level(cache) -> list[str]:
    """Multi-level categories (``c:multiLvlStrCache``): each leaf label after the labels of the groups
    it is in, outermost first. The first ``c:lvl`` is the leaves; a group label holds from its index
    until the next label of its level."""
    levels = []
    for lvl in cache.findall(C + "lvl"):
        points = {}
        for pt in lvl.findall(C + "pt"):
            index, value = pt.get("idx", ""), pt.find(C + "v")
            if index.isdigit() and value is not None:
                points[int(index)] = (value.text or "").strip()
        levels.append(points)
    if not levels:
        return []
    count = cache.find(C + "ptCount")
    size = int(count.get("val", "0")) if count is not None and (count.get("val") or "").isdigit() else 0
    size = max(size, max(levels[0], default=-1) + 1)
    labels = [[levels[0].get(i, "")] for i in range(size)]
    for points in levels[1:]:
        current = ""
        for i in range(size):
            current = points.get(i, current)
            labels[i].insert(0, current)
    return [" ".join(part for part in parts if part) for parts in labels]


def read_chart(root) -> Chart:
    chart = Chart()
    space = root.find(C + "chart")
    if space is None:
        return chart
    title = space.find(C + "title")
    if title is not None and (text := _rich(title.find(C + "tx"))):
        chart.titles.append(text)
    plot = space.find(C + "plotArea")
    if plot is None:
        return chart
    for axis in plot:
        if axis.tag in (C + "catAx", C + "valAx", C + "dateAx", C + "serAx"):
            label = axis.find(C + "title")
            if label is not None and (text := _rich(label.find(C + "tx"))):
                chart.titles.append(text)
    for ser in plot.iter(C + "ser"):
        if not chart.categories:
            chart.categories = _cache(ser.find(C + "cat")) or _cache(ser.find(C + "xVal"))
        tx = ser.find(C + "tx")
        name = (" ".join(_cache(tx)) or (tx.findtext(C + "v") or "").strip()) if tx is not None else ""  # a reference, or a literal c:v
        values = _cache(ser.find(C + "val")) or _cache(ser.find(C + "yVal"))
        chart.series.append((name, values))
    return chart
