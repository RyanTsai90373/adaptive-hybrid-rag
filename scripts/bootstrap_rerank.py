"""Paired bootstrap confidence intervals for held-out reranking differences.

Reads heldout-per-query.jsonl.gz (written by summarize_member3_heldout.py) and,
for each benchmark and metric, resamples eligible queries with replacement
(10,000 draws, fixed seed) to give a 95% percentile interval for the mean
difference between two systems on the same queries.
"""
import argparse
import gzip
import json
import random
from pathlib import Path

PAIRS = [('always', 'rrf'), ('adaptive', 'rrf'), ('adaptive', 'always'),
         ('adaptive_pb', 'rrf'), ('adaptive_pb', 'always')]
METRICS = {'ndcg': 'nDCG@10', 'rr': 'MRR@10', 'recall': 'Recall@10'}


def interval(diffs, draws, rng):
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--per-query', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--draws', type=int, default=10000)
    a = p.parse_args()
    with gzip.open(a.per_query, 'rt') as f:
        rows = [json.loads(line) for line in f]
    result = {'method': f'paired bootstrap over eligible queries, {a.draws} draws, seed 0, 95% percentile interval',
              'datasets': {}}
    for dataset in sorted({r['dataset'] for r in rows}):
        subset = [r for r in rows if r['dataset'] == dataset]
        out = {}
        for metric, label in METRICS.items():
            for x, y in PAIRS:
                rng = random.Random(0)
                diffs = [r[x][metric] - r[y][metric] for r in subset]
                lo, hi = interval(diffs, a.draws, rng)
                out[f'{label}: {x} - {y}'] = {'mean_diff': sum(diffs) / len(diffs), 'ci95': [lo, hi],
                                              'excludes_zero': lo > 0 or hi < 0}
        result['datasets'][dataset] = {'queries': len(subset), 'differences': out}
    a.output.write_text(json.dumps(result, indent=2) + '\n')
    for d, x in result['datasets'].items():
        for k, v in x['differences'].items():
            if k.startswith('nDCG'):
                print(d, k, round(v['mean_diff'], 4), [round(c, 4) for c in v['ci95']], '*' if v['excludes_zero'] else '')


if __name__ == '__main__':
    main()
