"""Calibrate pixel evidence on A and apply the frozen rules to either half."""
import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
import json
from pathlib import Path
from statistics import median

import numpy as np

SPECIALISTS = ('pointed', 'old-print')
ORDINARY = 'modern-documents'
VARIANTS = ('classifier', 'marks', 'combined')


def features(document, geometry):
    pages = [sample[geometry] for sample in document['sampled']]
    strips = [p for page in pages for p in page['probs']]
    marks = [m for page in pages for strip in page['marks'] for m in strip]
    if len(strips) < 3:
        return None
    probabilities = np.clip(np.asarray(strips)[:, 1:], 1e-6, 1 - 1e-6)
    log_odds = np.clip(np.log(probabilities / (1 - probabilities)), -6, 6)
    # The mean is a sum with a threshold proportional to the number of strips.
    # Equal evidence produces the same route on a short and a long document.
    pooled = log_odds.mean(axis=0)
    marked_share = float(np.mean(np.asarray(marks) >= .18)) if marks else 0.0
    return {
        'classifier': {'pointed': float(pooled[0]), 'old-print': float(pooled[1])},
        'marks': {'pointed': marked_share},
        'combined': {'pointed': float(pooled[0] + 2.5 * (marked_share - .50)),
                     'old-print': float(pooled[1])},
    }


def calibrate(rows, geometry):
    negative = [features(row, geometry) for row in rows if row['kind'] not in SPECIALISTS]
    return {variant: {kind: max(floor, max((r[variant][kind] for r in negative if r), default=floor) + margin)
                      for kind in kinds}
            for variant, kinds, floor, margin in (
                ('classifier', SPECIALISTS, .25, .10),
                ('marks', ('pointed',), .50, .02),
                ('combined', SPECIALISTS, .25, .10))}


def choice(values, gates):
    if values is None:
        return ORDINARY
    accepted = [kind for kind, threshold in gates.items() if values[kind] >= threshold]
    return accepted[0] if len(accepted) == 1 else ORDINARY


def summarize(documents, geometry, thresholds):
    counts = {v: defaultdict(Counter) for v in VARIANTS}
    rows = []
    times = []
    for document in documents:
        label = document['kind']
        found = features(document, geometry)
        decisions = {v: choice(found[v] if found else None, thresholds[v]) for v in VARIANTS}
        for variant, decided in decisions.items():
            counts[variant][label][decided] += 1
        rows.append(dict(doc=document['doc'], kind=label, choices=decisions, scores=found,
                         pages=document.get('pages', [])))
        if 'decode_seconds' in document:
            times.append(document['decode_seconds'] + sum(p[geometry]['seconds'] for p in document['sampled']))
    return dict(geometry=geometry, thresholds=thresholds, tables=counts, decisions=rows,
                median_seconds=median(times) if times else None)


def select_calibration(rows):
    candidates = []
    for geometry in ('original', 'body', 'upright'):
        summary = summarize(rows, geometry, calibrate(rows, geometry))
        for variant in ('classifier', 'combined'):
            matrix = summary['tables'][variant]
            protection = ('modern-documents', 'modern-literature', 'mixed')
            switches = sum(matrix[kind][other] for kind in protection for other in SPECIALISTS)
            wrong = sum(matrix[kind][other] for kind in SPECIALISTS for other in SPECIALISTS if kind != other)
            score = (-switches, -wrong, matrix['pointed']['pointed'], matrix['old-print']['old-print'])
            candidates.append((score, summary, variant))
    _, best, variant = max(candidates, key=lambda entry: entry[0])
    return best['geometry'], best['thresholds'], variant


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scores', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--geometry', choices=('original', 'body', 'upright'))
    p.add_argument('--frozen', type=Path, help='geometry and thresholds exported from A')
    p.add_argument('--freeze', type=Path, help='save the rule after calibration on A')
    p.add_argument('--select', action='store_true', help='pick the rule on A by safety then specialist recall')
    args = p.parse_args()
    data = json.loads(args.scores.read_text())
    rows = data['documents']
    if args.frozen:
        rule = json.loads(args.frozen.read_text())
        if rule['classifier_sha256'] != data['classifier_sha256']:
            p.error('classifier differs from the model frozen on A')
        geometry, thresholds = rule['geometry'], rule['thresholds']
        if args.freeze or args.geometry or args.select:
            p.error('frozen measurements already specify geometry and thresholds')
        chosen = rule.get('selected_variant')
    else:
        if data['half'] != 'A' or bool(args.geometry) == args.select:
            p.error('calibration on A requires either --geometry or --select')
        if args.select:
            geometry, thresholds, chosen = select_calibration(rows)
        else:
            geometry = args.geometry
            thresholds = calibrate(rows, geometry)
            chosen = None
        if args.freeze:
            with args.scores.open('rb') as f:
                digest = file_digest(f, 'sha256').hexdigest()
            args.freeze.write_text(json.dumps(dict(geometry=geometry, thresholds=thresholds,
                                                   selected_variant=chosen,
                                                   classifier_sha256=data['classifier_sha256'],
                                                   calibration_sha256=digest), indent=2) + '\n')
    result = summarize(rows, geometry, thresholds)
    result['half'] = data['half']
    result['selected_variant'] = chosen
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'decisions'}, indent=2))


if __name__ == '__main__':
    main()
