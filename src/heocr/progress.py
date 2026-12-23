"""Where a reading is, for a program that shows it: ``heocr.extract(source, progress=show)``.

``show`` gets a ``Progress`` when a stage starts and after each group of lines. It carries no text and no file name, and the
record is the same with and without it. When ``show`` returns exactly ``False``, ``extract`` raises ``Cancelled``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

STAGES = ("open", "layout", "ocr", "lines", "tables", "order", "finish")


class Cancelled(BaseException):
    """The caller's ``progress`` returned False. Not an ``Exception``: a route that goes on after an error must not go on after
    this."""


class CallbackError(BaseException):
    """Carries an error in the caller's ``progress`` past the routes that go on after an error; ``extract`` raises the error itself."""


@dataclass(frozen=True)
class Progress:
    """Where a reading is.

    ``stage`` is one of ``STAGES``; later versions can add others. ``page`` counts from 0, and ``pages`` is None until it is
    known. ``line`` is the number of lines read, out of ``lines``; a stage without a count has ``lines`` None. ``step`` counts the
    stages of a page from 0. A page's lines can be read more than once: each time is a step of its own, and ``line`` starts
    again from 0. Within a step it never goes down."""

    stage: str
    page: int = 0
    pages: int | None = None
    line: int = 0
    lines: int | None = None
    step: int = 0


class Reporter:
    """Tells the caller. It is called on the thread that called ``extract``."""

    def __init__(self, tell: Callable[[Progress], object]) -> None:
        self._tell = tell
        self._now: Progress | None = None

    def _send(self, now: Progress) -> None:
        self._now = now
        try:
            answer = self._tell(now)
        except Exception as error:
            raise CallbackError() from error
        if answer is False:
            raise Cancelled("cancelled by the caller")

    def page(self, page: int, pages: int | None) -> None:
        now = self._now
        self._send(Progress("layout", page, pages, step=now.step + 1 if now is not None and now.page == page else 0))

    def stage(self, stage: str, lines: int | None = None) -> None:
        now = self._now
        if now is None:
            self._send(Progress(stage, lines=lines))
        elif lines is not None or now.stage != stage:  # a stage without a count is told of once, however many calls it takes
            self._send(Progress(stage, now.page, now.pages, 0, lines, now.step + 1))

    def line(self, line: int) -> None:
        now = self._now
        if now is not None and now.lines is not None and line > now.line:
            self._send(Progress(now.stage, now.page, now.pages, min(line, now.lines), now.lines, now.step))


def _reporter(doc) -> Reporter | None:
    return getattr(doc, "_progress", None)


def page(doc, index: int, pages: int | None) -> None:
    if (reporter := _reporter(doc)) is not None:
        reporter.page(index, pages)


def stage(doc, name: str) -> None:
    if (reporter := _reporter(doc)) is not None:
        reporter.stage(name)


def lines(doc, total: int) -> Callable[[int], None] | None:
    """Start counting ``total`` lines: what to call with the number read so far. None when nobody asked, or there are none."""
    if (reporter := _reporter(doc)) is None or not total:
        return None
    reporter.stage("lines", total)
    return reporter.line


def counted(doc, total: int) -> dict:
    """``lines`` as an option of a line reader's ``read_many``. Nothing when nobody asked: a reader of another kind may stand in
    that has no such option."""
    tell = lines(doc, total)
    return {} if tell is None else {"progress": tell}
