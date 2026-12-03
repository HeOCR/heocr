"""Run the baseline HeOCR auto route and replay the margin on prepared DEV pages.

Use the baseline code at 466a834f. Pass one prepared, CLEAN-gated JSONL input
with id, doc, half, source, kind, path and sha fields for each page. Keep the
output outside the repository. It may contain a reading from a switched page.
"""
import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

from heocr import extract
from heocr.ocr import routes
from heocr.render import to_text

MODERN = routes.DEFAULT_DOMAIN
SWITCH_MARGIN = 0.02

def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]

def guard(route):
    chosen = route.get('domain')
    scores = route.get('scores') or {}
    if chosen in routes.SCAN_DOMAINS[1:]:
        advantage = round(scores.get(chosen, 0) - scores.get(MODERN, 0), 4)
        if MODERN not in scores or chosen not in scores or advantage < SWITCH_MARGIN:
            return MODERN
    return chosen

def run_image(item):
    start = perf_counter()
    try:
        data = Path(item['path']).read_bytes()
        if hashlib.sha256(data).hexdigest() != item['sha']:
            raise ValueError('input hash mismatch')
        doc = extract(data, ocr_model='auto', check_numbers=False, convert=False, time_limit=45)
        seconds = perf_counter() - start
        route = doc.options['ocr'].get('model_route') or {}
        expected = routes.model_for(route.get('domain')) if route.get('domain') in routes.DOMAINS else None
        effective = sorted({b.ocr['model_route']['model'] for b in doc.blocks if b.ocr and 'model_route' in b.ocr})
        healthy = (bool(effective) and effective == [expected] and expected == route.get('model')
                   and not route.get('probe_unavailable') and 'time_limit_reached' not in doc.flags)
        return {'id': item['id'], 'doc': item['doc'], 'half': item['half'], 'kind': item['kind'],
                'source': item['source'], 'seconds': seconds, 'route': route, 'effective': effective,
                'candidate': guard(route), 'healthy': healthy,
                'auto_text': to_text(doc) if healthy and route['domain'] != MODERN else None}
    except (OSError, ValueError, RuntimeError) as exc:
        return {**{k:item[k] for k in ('id','doc','half','kind','source')},
                'error': type(exc).__name__, 'healthy': False}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--half', required=True, choices=('A', 'B'))
    p.add_argument('--source')
    p.add_argument('--gate', type=Path, help='CLEAN work directory for matching page IDs')
    p.add_argument('--workers', type=int, choices=(1, 2, 3), default=2)
    p.add_argument('--limit', type=int)
    args=p.parse_args()
    approved=({r['id'] for r in rows(args.gate/'train/keep.jsonl')} if args.gate else None)
    seen=({r['id'] for r in rows(args.output)} if args.output.exists() else set())
    items=[r for r in rows(args.inputs)
           if r['half']==args.half and r['id'] not in seen and (approved is None or r['id'] in approved)
           and (args.source is None or r['source']==args.source)]
    if args.limit:
        items=items[:args.limit]
    counts=Counter()
    with args.output.open('a') as sink, ThreadPoolExecutor(args.workers) as pool:
        for result in pool.map(run_image,items):
            sink.write(json.dumps(result,ensure_ascii=False)+'\n')
            sink.flush()
            counts[result['route'].get('domain') if result.get('healthy') else 'failed']+=1
            if sum(counts.values()) % 10 == 0:
                print(args.half,dict(counts),flush=True)
    print(args.half,dict(counts),flush=True)

if __name__=='__main__':
    main()
