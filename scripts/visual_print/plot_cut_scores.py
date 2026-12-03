"""Plot classifier score distributions and low-false-positive crop recall."""
import argparse
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

KINDS = ('modern-documents', 'pointed', 'old-print')
GROUPS = {
    'modern-documents': ('Ordinary', '#334155'),
    'pointed': ('Pointed', '#007c83'),
    'old-print': ('Old print', '#ad4b20'),
    'modern-literature': ('Unpointed literature', '#7852a2'),
    'mixed': ('Invented mixed', '#9b7019'),
}


def score_groups(rows):
    return {kind: np.array([strip for row in rows if row['kind'] == kind
                            for page in row['probs'] for strip in page])
            for kind in GROUPS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scores', type=Path, help='half A document records with per-page crop probabilities')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    raw = json.loads(args.scores.read_text())
    scores = score_groups(raw['scores'])
    figure = Figure(figsize=(10.6, 6.2), layout='constrained')
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(2, 6, height_ratios=[1, 1.05])
    figure.suptitle('Half A · visual print classifier on individual cut-outs', fontsize=15, fontweight='bold')
    thresholds = np.linspace(0, 1, 401)
    for i, kind in enumerate(KINDS):
        axis = figure.add_subplot(grid[0, i * 2:(i + 1) * 2])
        for source, (label, colour) in GROUPS.items():
            values = scores[source][:, i]
            at_least = (len(values) - np.searchsorted(np.sort(values), thresholds)) / len(values)
            axis.plot(thresholds, 100 * at_least, label=f'{label} ({len(values)})', color=colour, linewidth=1.8)
        axis.set(xlabel=f'{GROUPS[kind][0]} score threshold', xlim=(0, 1), ylim=(0, 104))
        axis.grid(alpha=.22)
        if i == 0:
            axis.set_ylabel('Cut-outs at or above threshold (%)')
        if i == 2:
            axis.legend(fontsize=7, loc='upper right', frameon=False)
    for i, kind in enumerate(KINDS[1:], 1):
        axis = figure.add_subplot(grid[1, (i - 1) * 3:i * 3])
        other = np.sort(scores['modern-documents'][:, i])
        target = np.sort(scores[kind][:, i])
        ticks = np.unique(np.r_[other, target, 1.0])[::-1]
        fp = len(other) - np.searchsorted(other, ticks)
        tp = len(target) - np.searchsorted(target, ticks)
        zero = int((target > other[-1]).sum())
        axis.step(fp, 100 * tp / len(target), where='post', color=GROUPS[kind][1], linewidth=2)
        axis.scatter([0], [100 * zero / len(target)], color=GROUPS[kind][1], zorder=3, clip_on=False)
        axis.annotate(f'{zero}/{len(target)} at zero false positives', (0, 100 * zero / len(target)),
                      xytext=(9, 8), textcoords='offset points', fontsize=8)
        axis.set(title=GROUPS[kind][0], xlim=(0, 120), ylim=(0, 104),
                 xlabel=f'False positives among {len(other)} ordinary cut-outs')
        axis.grid(alpha=.22)
        if i == 1:
            axis.set_ylabel('Specialist cut-outs found (%)')
    figure.savefig(args.output, dpi=135, facecolor='white')


if __name__ == '__main__':
    main()
