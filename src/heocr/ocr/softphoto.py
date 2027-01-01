"""A language check for a long, doubtful photo reading up against almost nothing."""

from __future__ import annotations

from collections import Counter
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

_TOKEN = re.compile(r"""[א-ת]+(?:["'][א-ת]+)*|\d+(?:[.,]\d+)*|[^\W\d_א-ת]+""")
_QUOTES = str.maketrans("״“”׳’‘", "\"\"\"'''")


def _words(text):
    text = "".join(c for c in unicodedata.normalize("NFKD", text)
                   if unicodedata.category(c) != "Mn" and c not in "\u200f\u200e")
    return [word.replace('"', "").replace("'", "") for word in _TOKEN.findall(text.translate(_QUOTES))]


def _long(words):
    return Counter(w for w in words if len(w) >= 3 and "א" <= w[0] <= "ת")


def _has_run(line, known):
    run = 0
    for word in _words(line):
        run = run + 1 if word in known else 0
        if run >= 4:
            return True
    return False


def _known(words):
    """Ask the local Hebrew dictionary once. Isolate the optional native API from the reader."""
    if getattr(sys, "frozen", False) or not sys.executable:
        return set()
    try:
        result = subprocess.run([sys.executable, "-I", "-S", str(Path(__file__).with_name("_hebwords.py"))],
                                input="\n".join(words).encode(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                timeout=5, check=True)
        return set(result.stdout.decode().splitlines()).intersection(words)
    except (OSError, UnicodeError, subprocess.SubprocessError):
        return set()


def fuller(pieces, ordinary):
    """Compare only. No word or line is taken out of one reading and put into the other."""
    if any(b.kind == "table" for b in ordinary):
        return False
    short = _words(" ".join(b.text or "" for b in ordinary))
    lines, texts = [], []
    for block in pieces:
        cells = [c for row in block.cells for c in row] if block.kind == "table" else []
        texts.append(" ".join(c.text or "" for c in cells) if cells else block.text or "")
        lines.extend(line.text for line in (cells or block.lines or []) if line.text)
    words = _words(" ".join(texts))
    if 4 * len(short) >= len(words):
        return False
    small, large = _long(short), _long(words)
    if large.total() < 60 or (small.total() >= 5 and 10 * (small & large).total() < small.total()):
        return False
    known = _known(large)
    hits = sum(large[w] for w in known)
    return (hits >= 60 and 10 * hits >= 7 * large.total()
            and sum(_has_run(line, known) for line in lines or texts) >= 5)
