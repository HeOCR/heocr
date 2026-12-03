"""Score both crop geometries and the independent mark signal on one DEV half."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest
import argparse
from functools import lru_cache, partial
import json
from pathlib import Path
from time import perf_counter

from heocr.ocr import print_kind
from imagined import adversarial
from marks import crop_marks
from prepare import open_page


def score_image(page, predict, modes):
    results = {}
    body = None
    for mode in modes:
        t = perf_counter()
        if mode == 'original':
            strips = print_kind.crops(page)
        else:
            if body is None:
                body = print_kind.crops(page, body_only=True)
                body_seconds = perf_counter() - t
            strips = print_kind.upright_body_crops(page, body) if mode == 'upright' else body
        results[mode] = {'probs': predict(strips).tolist() if strips else [],
                         'marks': [crop_marks(c) for c in strips], 'seconds': perf_counter() - t}
        if mode == 'upright' and 'body' in results:
            results[mode]['seconds'] += body_seconds
    return results


@lru_cache(maxsize=1)
def get_predictor(classifier, sha256):
    return print_kind.predictor(classifier, sha256)


def score_document(pages, classifier, sha256, modes):
    predict = get_predictor(classifier, sha256)
    pages = sorted(pages, key=lambda r: (r.get('archive_leaf', r.get('pdf_page', 0)), r['id']))
    t = perf_counter()
    for row in pages:
        with Path(row['path']).open('rb') as f:
            if file_digest(f, 'sha256').hexdigest() != row['source_sha256']:
                raise ValueError(f"study source hash differs for {row['id']}")
    decode = perf_counter() - t
    images = []
    for index in print_kind.page_indexes(len(pages)):
        row = pages[index]
        t = perf_counter()
        with open_page(Path(row['path']), row['source'], row.get('pdf_page', 1)) as page:
            decode += perf_counter() - t
            images.append(score_image(page, predict, modes))
    return dict(doc=pages[0]['doc'], kind=pages[0]['kind'], pages=[r['id'] for r in pages],
                sampled=images, decode_seconds=decode)


def by_document(rows, classifier, sha256, modes, jobs):
    groups = defaultdict(list)
    for r in rows:
        groups[r['doc']].append(r)
    score = partial(score_document, classifier=classifier, sha256=sha256, modes=modes)
    if jobs == 1:
        yield from map(score, groups.values())
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for i, result in enumerate(pool.map(score, groups.values()), 1):
                if i % 20 == 0:
                    print(f'{i} of {len(groups)} documents', flush=True)
                yield result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs', type=Path)
    p.add_argument('classifier', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--half', choices=('A', 'B'), required=True)
    p.add_argument('--sha256', required=True)
    p.add_argument('--fonts', type=Path)
    p.add_argument('--jobs', type=int, choices=range(1, 17), default=1)
    p.add_argument('--modes', nargs='+', choices=('original', 'body', 'upright'))
    p.add_argument('--frozen', type=Path, help='the rule calibrated on A, required for B')
    args = p.parse_args()
    with args.inputs.open() as f:
        rows = [json.loads(line) for line in f]
    if {r['half'] for r in rows} != {args.half}:
        p.error('study input must contain the named half only')
    if args.half == 'B' and (args.frozen is None or args.modes or args.fonts):
        p.error('B uses only the frozen geometry and classifier selected on A')
    if args.frozen:
        rule = json.loads(args.frozen.read_text())
        if rule['classifier_sha256'] != args.sha256:
            p.error('classifier differs from the frozen model')
        modes = [rule['geometry']]
    else:
        modes = args.modes or ['original', 'body', 'upright']
    documents = list(by_document(rows, args.classifier, args.sha256, modes, args.jobs))
    if args.fonts:
        predict = get_predictor(args.classifier, args.sha256)
        documents.extend(dict(doc=label, kind='mixed', sampled=[score_image(img, predict, modes)])
                         for label, img in adversarial(args.fonts))
    args.output.write_text(json.dumps(dict(half=args.half, classifier_sha256=args.sha256, documents=documents), indent=2))
    print(f'{len(documents)} documents and invented cases scored', flush=True)


if __name__ == '__main__':
    main()
