"""Plot nDCG@10 versus rerank rate on train (development) for each gate family.

One panel per benchmark. Lines are the upper (Pareto) envelope of each gate family
from analyze_rerank_dev.py; dashed gray is a random gate at the same rate; markers
show RRF (rate 0), always-rerank (rate 1) and the frozen policy.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLORS = {'both': '#257de0', 'agreement': '#f47230', 'gap': '#00b894'}  # categorical slots 1-3
INK, MUTED = '#222222', '#8a8a8a'
NAMES = {'scifact': 'SciFact', 'qasper': 'QASPER'}


def envelope(points):
    """Upper envelope: best metric seen at or below each rate."""
    best, out = float('-inf'), []
    for rate, value in sorted(points):
        if value > best:
            best = value
            out.append((rate, value))
    last_rate = max(rate for rate, _ in points)
    if out[-1][0] < last_rate:
        out.append((last_rate, best))  # extend the step to the largest rate in the family
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--analysis', type=Path, required=True)
    p.add_argument('--policy', type=Path, required=True)
    p.add_argument('--extra-policy', type=Path, action='append', default=[],
                   help='Per-benchmark frozen policies, drawn as hollow stars')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    analysis = json.loads(a.analysis.read_text())
    policy = json.loads(a.policy.read_text())
    datasets = list(analysis['datasets'])
    plt.rcParams.update({'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                         'xtick.color': INK, 'ytick.color': INK})
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.4 * len(datasets), 2.5))
    axes = [axes] if len(datasets) == 1 else list(axes)
    families = {'both': ['agreement', 'gap'], 'agreement': ['agreement'], 'gap': ['gap']}
    labels = {'both': 'agreement OR gap', 'agreement': 'agreement only', 'gap': 'gap only'}
    styles = {'both': '-', 'agreement': '--', 'gap': ':'}
    for ax, dataset in zip(axes, datasets):
        for family, signals in families.items():
            pts = [(e['per_dataset'][dataset]['rerank_rate'], e['per_dataset'][dataset]['ndcg'])
                   for e in analysis['sweep'] if e['signals'] == signals]
            xs, ys = zip(*envelope(pts))
            ax.plot(xs, ys, styles[family], color=COLORS[family], lw=2, label=labels[family], drawstyle='steps-post')
        refs = analysis['references'][dataset]
        ax.plot([r['rerank_rate'] for r in refs], [r['random']['ndcg'] for r in refs], '-', color=MUTED, lw=1,
                label='random gate')
        summary = analysis['datasets'][dataset]
        ax.plot(0, summary['rrf']['ndcg'], 'o', ms=7, color=INK, mec='white', mew=1.5, zorder=5, ls='none', label='RRF')
        ax.plot(1, summary['always']['ndcg'], 's', ms=7, color=INK, mec='white', mew=1.5, zorder=5, ls='none',
                label='always-rerank')
        chosen = policy['training_results'][dataset]
        ax.plot(chosen['rerank_rate'], chosen['ndcg'], '*', ms=12, color=COLORS['both'], mec='white', mew=1, zorder=6,
                ls='none', label='frozen gate (shared)')
        for extra in a.extra_policy:
            other = json.loads(extra.read_text())
            if dataset in other['training_results']:
                pt = other['training_results'][dataset]
                ax.plot(pt['rerank_rate'], pt['ndcg'], '*', ms=12, mfc='white', mec=COLORS['both'], mew=1.5, zorder=6,
                        ls='none', label='frozen gate (per-benchmark)')
        ax.set_title(f"{NAMES.get(dataset, dataset)} train (n={summary['eligible_queries']})", color=INK)
        ax.set_xlabel('fraction of queries reranked')
        ax.set_xlim(-0.03, 1.05)
        ax.grid(True, color='#e6e6e6', lw=0.6)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('nDCG@10')
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, frameon=False, loc='lower center', ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output, bbox_inches='tight')
    fig.savefig(a.output.with_suffix('.png'), dpi=200, bbox_inches='tight')
    print(a.output)


if __name__ == '__main__':
    main()
