#!/usr/bin/env python3
"""Score precomputed DEV readings; never opens images or invokes OCR.

Input JSONL: doc_id, page_id, half (A/B), kind, reference, auto,
fixed_default, fixed_kind, auto_routes, and seconds (auto/default/kind).
Run on one half at a time. Keep the B input inaccessible during rule tuning.
"""
import argparse
import json
import unicodedata
from collections import defaultdict
from pathlib import Path

KINDS = ('modern-documents', 'modern-literature', 'pointed', 'old-print')


def distance(a, b):
    a, b = unicodedata.normalize('NFC', a), unicodedata.normalize('NFC', b)
    try:
        from rapidfuzz.distance import Levenshtein
    except ImportError:
        pass
    else:
        return Levenshtein.distance(a, b)
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j-1] + (x != y)))
        previous = current
    return previous[-1]


def score(rows, half):
    docs, seen = {}, set()
    totals = {k: defaultdict(float) for k in KINDS}
    page_results = []
    for r in rows:
        doc, page, kind = r['doc_id'], r['page_id'], r['kind']
        if not isinstance(doc, str) or not doc or not isinstance(page, str) or not page:
            raise ValueError('document and page IDs must be nonempty strings')
        routes = r['auto_routes']
        if (r['half'] != half or kind not in KINDS or not isinstance(routes, list)
                or not routes or any(route not in KINDS for route in routes)):
            raise ValueError('invalid half, kind or route')
        if page in seen:
            raise ValueError('duplicate page ID')
        seen.add(page)
        if doc in docs and (docs[doc]['kind'], docs[doc]['half']) != (kind, half):
            raise ValueError('a document must have one kind and one half')
        d = docs.setdefault(doc, {'kind': kind, 'half': half, 'switched': False, 'auto': 0, 'default': 0})
        ref = r['reference']
        if not isinstance(ref, str) or not ref:
            raise ValueError('every page needs a nonempty reference')
        ref_len = len(unicodedata.normalize('NFC', ref))
        errors = {}
        t = totals[kind]
        for lane, field in (('auto', 'auto'), ('default', 'fixed_default'), ('kind', 'fixed_kind')):
            if not isinstance(r[field], str):
                raise ValueError('readings must be strings')
            e = distance(ref, r[field])
            seconds = r['seconds'][lane]
            if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 0 <= seconds < float('inf'):
                raise ValueError('times must be finite nonnegative seconds')
            errors[lane] = e
            t[lane] += e
            t[lane + '_seconds'] += seconds
        d['auto'] += errors['auto']
        d['default'] += errors['default']
        d['switched'] |= any(route != 'modern-documents' for route in routes)
        t['pages'] += 1
        t['reference_chars'] += ref_len
        page_results.append({'doc_id': doc, 'page_id': page, 'kind': kind, 'routes': routes,
                             'reference_chars': ref_len, 'errors': errors})
    if not rows:
        raise ValueError('no pages')
    out = {}
    for kind in KINDS:
        t = totals[kind]
        related = [d for d in docs.values() if d['kind'] == kind]
        if not related:
            out[kind] = {'documents': 0, 'pages': 0}
            continue
        gain = t['default'] - t['kind']
        out[kind] = {'documents': len(related), 'pages': int(t['pages']),
                     'reference_chars': int(t['reference_chars']),
                     'cer': {x: t[x] / t['reference_chars'] for x in ('auto', 'default', 'kind')},
                     'seconds': {x: t[x + '_seconds'] for x in ('auto', 'default', 'kind')},
                     'auto_gain_fraction': (t['default'] - t['auto']) / gain if gain > 0 else None}
        if kind == 'modern-documents':
            out[kind]['documents_switched'] = sum(d['switched'] for d in related)
            out[kind]['documents_worse'] = sum(d['auto'] > d['default'] for d in related)
            out[kind]['switched_documents_worse'] = sum(d['switched'] and d['auto'] > d['default'] for d in related)
    return {'half': half, 'categories': out, 'pages': page_results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('--half', choices=('A', 'B'), required=True)
    args = p.parse_args()
    with args.input.open(encoding='utf-8') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    print(json.dumps(score(rows, args.half), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
