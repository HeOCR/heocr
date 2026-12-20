"""Partly pointed prose: lines with niqqud on a modern-reader page are read again by the pointed reader (marks only)."""
from types import SimpleNamespace

from PIL import Image

from heocr.models import LINE_READER
from heocr.ocr import crnn
from heocr.ocr.crnn import LineReading, pointed_lines


class _Reader:
    def __init__(self, texts, sha=LINE_READER.sha256):
        self.texts, self.sha256, self.calls = list(texts), sha, []

    def read_many(self, crops, **options):
        self.calls.append(len(crops))
        return [LineReading(self.texts.pop(0)) for _ in crops]


def _doc():
    return SimpleNamespace(options={}, flags=[], components={}, _ocr_engines={}, _deadline=None)


def _run(monkeypatch, first, second, sha=LINE_READER.sha256, pointed=True):
    doc = _doc()
    other = _Reader(second)
    monkeypatch.setattr(crnn, "_local_pointed_reader", lambda d: other if pointed else None)
    image = Image.new("L", (40, 40), 255)
    out = pointed_lines(doc, _Reader([], sha=sha), image, [(0, 0, 10, 10)] * len(first), [LineReading(t) for t in first])
    return doc, other, [r.text for r in out]


def test_marked_line_takes_pointed_marks(monkeypatch):
    doc, other, out = _run(monkeypatch, ["בַית ספר", "שלום לכם"], ["בַּיִת ספר"])
    assert out == ["בַּיִת ספר", "שלום לכם"]  # the unmarked line is not read again
    assert other.calls == [1] and doc.flags == ["pointed_lines_reread"]


def test_letters_never_change(monkeypatch):
    doc, _, out = _run(monkeypatch, ["בַית ספר"], ["בַּיִת סופר"])
    assert out == ["בַית ספר"] and doc.flags == []


def test_no_pointed_model_or_other_reader_is_a_no_op(monkeypatch):
    assert _run(monkeypatch, ["בַית"], ["בַּיִת"], pointed=False)[2] == ["בַית"]
    assert _run(monkeypatch, ["בַית"], ["בַּיִת"], sha="0" * 64)[2] == ["בַית"]


def test_option_turns_it_off(monkeypatch):
    doc = _doc(); doc.options["crnn"] = {"pointed_lines": False}
    monkeypatch.setattr(crnn, "_local_pointed_reader", lambda d: _Reader(["בַּיִת"]))
    out = pointed_lines(doc, _Reader([]), Image.new("L", (9, 9)), [(0, 0, 5, 5)], [LineReading("בַית")])
    assert [r.text for r in out] == ["בַית"]


def test_partly_pointed_page_reads_every_line(monkeypatch):
    first = ["בַית", "סֵפר", "גַן", "שלום"]
    _, other, out = _run(monkeypatch, first, ["בַּיִת", "סֵפֶר", "גַּן", "שָׁלוֹם"])
    assert other.calls == [4] and out == ["בַּיִת", "סֵפֶר", "גַּן", "שָׁלוֹם"]
