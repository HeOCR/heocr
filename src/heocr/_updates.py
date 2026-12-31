"""Optional pip upgrade notice. No document, filename or identifier enters this module."""
from __future__ import annotations

import os
import re
import sys
import threading
import time
from contextvars import ContextVar

offline = ContextVar("offline", default=False)
cli_worker = ContextVar("cli_worker", default=None)

_DAY = 86400
_next = 0.0


def _reserve(now):
    """Claim the day before network I/O, including on failure or concurrent starts."""
    import sqlite3
    from contextlib import closing

    from heocr.models import user_cache_dir

    root = user_cache_dir()
    root.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(root / "updates.sqlite", timeout=0)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS attempt (at REAL)")
        row = db.execute("SELECT at FROM attempt").fetchone()
        if row and now < row[0] + _DAY:
            return row[0] + _DAY
        db.execute("DELETE FROM attempt")
        db.execute("INSERT INTO attempt VALUES (?)", (now,))
    return None


def _version(value):
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,6}(?:\.[0-9]{1,6}){2,3}", value):
        parts = tuple(map(int, value.split(".")))
        return parts + (0,) * (4 - len(parts))
    return ()


def _latest():
    import http.client
    import json

    connection = http.client.HTTPSConnection("api.github.com", timeout=2)
    try:
        connection.request("GET", "/repos/HeOCR/heocr/releases/latest",
                           headers={"User-Agent": "research-crawler/1.0"})
        response = connection.getresponse()
        if response.status == 200:
            body = response.read(1_048_577)
            if len(body) <= 1_048_576:
                release = json.loads(body)
                if not release.get("draft") and not release.get("prerelease"):
                    tag = release["tag_name"]
                    if tag.startswith("v"):
                        return tag[1:]
    finally:
        connection.close()


def _notify(installed):
    try:
        latest = _latest()
        if sys.stderr is not None and _version(installed) and _version(latest) > _version(installed):
            print(f"HeOCR {latest} is available. Upgrade with pip install -U heocr", file=sys.stderr)
    except Exception:
        pass  # Offline, malformed response, or a closed stderr.


def check():
    """Start at most one anonymous check per user per day. Never hold up extraction."""
    global _next
    try:
        if os.environ.get("HEOCR_NO_UPDATE_CHECK") or time.time() < _next:
            return
        from heocr import __version__

        now = time.time()
        deadline = _reserve(now)
        _next = deadline or now + _DAY
        if deadline is None:
            worker = threading.Thread(target=_notify, args=(__version__,), daemon=True)
            worker.start()
            workers = cli_worker.get()
            if workers is not None:
                workers.append(worker)
            return worker
    except Exception:
        pass  # Read-only home, concurrent check, unavailable sqlite or threads.
