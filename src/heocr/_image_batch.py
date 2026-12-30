"""Two independent image reads for the command line, with ordered results."""

from __future__ import annotations

import gc
import subprocess
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from pathlib import Path
from threading import Event, Lock

from heocr.progress import Cancelled

current: ContextVar[_Batch | None] = ContextVar("image_batch", default=None)
_resources: ContextVar[ExitStack] = ContextVar("image_command")


@contextmanager
def command():
    """Close the worker pool on every exit from this CLI invocation."""
    with ExitStack() as stack:
        token = _resources.set(stack)
        try:
            yield
        finally:
            _resources.reset(token)


def ordered_reader(outputs):
    """The CLI supplies the same options for every file. Start the batch on
    its first call, after all the output paths have passed validation."""
    from heocr.api import _extract_image

    take = None

    def read(source, **options):
        nonlocal take
        if take is None:

            def recognize(name):
                doc = _extract_image(Path(name), progress=current.get().check, **options)
                doc._ocr_engines.clear()  # only the record is needed for export
                return doc

            take = _resources.get().enter_context(parallel(recognize, outputs))
        try:
            return take(source)
        except (OSError, ValueError):
            raise
        except Exception as exc:
            # Report this file through the usual CLI error path. In particular,
            # do not strand successful results behind a decoder error.
            raise ValueError(f"{type(exc).__name__}: {exc}") from exc

    return read


class _Batch:
    def __init__(self):
        self.stopped = Event()
        self.inference = Lock()
        self.lock = Lock()
        self.children = set()

    def check(self, _progress=None):
        if self.stopped.is_set():
            raise Cancelled("image batch stopped")

    def stop(self):
        self.stopped.set()
        with self.lock:
            for child in self.children:
                if child.poll() is None:
                    child.kill()

    def run(self, cmd, timeout, env):
        # An interrupt goes to the main thread. It must also reach the Tesseract
        # processes awaited by the workers, even when only the parent was signalled.
        with self.lock:
            self.check()
            child = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
            self.children.add(child)
        try:
            with child:
                try:
                    out, err = child.communicate(timeout=timeout)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.communicate()
                    raise
                self.check()
                return subprocess.CompletedProcess(cmd, child.returncode, out, err)
        finally:
            with self.lock:
                self.children.remove(child)


@contextmanager
def parallel(read, outputs):
    """Give the writer a result per input, in order. Failures belong to
    individual futures so the writer can report the error and keep going."""
    batch = _Batch()

    def worker(name):
        token = current.set(batch)
        try:
            batch.check()
            return read(name)
        finally:
            current.reset(token)
            # Release page images in cycles before starting the next file.
            gc.collect()

    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="heocr-image") as pool:
        tasks = iter(outputs)
        pending = deque()

        def submit():
            item = next(tasks, None)
            if item is not None:
                pending.append(pool.submit(worker, item[0]))

        def take(_name):
            future = pending.popleft()
            # A cancelled wait must not start another read. Delay exceptions from
            # individual files until the writer can report them with the filename.
            wait((future,))
            submit()
            return future.result()

        try:
            submit()
            submit()
            yield take
        finally:
            batch.stop()
            for task in pending:
                task.cancel()


class _PhotoSession:
    """Keep the weights between looks at the same image, release the large
    inference buffers between calls. Only one worker uses these buffers at once."""

    def __init__(self, batch, create):
        self.batch = batch
        self.create = create
        self.session = create()

    def get_inputs(self):
        if self.session is None:
            self.session = self.create()
        return self.session.get_inputs()

    def run(self, *args):
        with self.batch.inference:
            self.batch.check()
            try:
                return (self.session or self.create()).run(*args)
            finally:
                self.session = None


def photo_session(create):
    batch = current.get()
    return _PhotoSession(batch, create) if batch else create()
