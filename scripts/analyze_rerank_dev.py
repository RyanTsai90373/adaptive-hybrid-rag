"""Development (train-only) analysis of the adaptive reranking signals.

Reports, per benchmark: RRF vs always-rerank quality, candidate-pool coverage,
how rerank benefit varies with each confidence signal, and the full threshold
sweep for both-signal, agreement-only and gap-only gates, plus random-gate and
oracle references at matched rerank rates. Writes one JSON file used by
tune_rerank_policy.py and plot_rerank_tradeoff.py.
"""
import argparse
import json
import random
from pathlib import Path

from rerank_analysis import mean, per_query_table, policy_metrics, rerank_mask

AGREEMENT_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.01]


def gap_grid(tables):
    gaps = sorted(r['gap'] for t in tables for r in t)
    points = {0.0, gaps[-1] + 1e-9}
    for i in range(1, 20):
        points.add(gaps[int((len(gaps) - 1) * i / 20)])
    return sorted(points)


def summarize(dataset, meta, table):
    rrf = policy_metrics(table, [False] * len(table))
    always = policy_metrics(table, [True] * len(table))
    helped = [r for r in table if r['always']['ndcg'] > r['rrf']['ndcg']]
    hurt = [r for r in table if r['always']['ndcg'] < r['rrf']['ndcg']]
    buckets = []
    for lo, hi in ((0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.01)):
        rows = [r for r in table if lo <= r['agreement'] < hi]
        buckets.append({'agreement_range': [lo, min(hi, 1.0)], 'queries': len(rows),
                        'rrf_ndcg': mean(r['rrf']['ndcg'] for r in rows),
                        'always_ndcg': mean(r['always']['ndcg'] for r in rows),
                        'mean_ndcg_gain': mean(r['always']['ndcg'] - r['rrf']['ndcg'] for r in rows)})
    gaps = sorted(r['gap'] for r in table)
    quart = [gaps[int((len(gaps) - 1) * x)] for x in (0.25, 0.5, 0.75)]
    gap_buckets = []
    for lo, hi in zip([float('-inf')] + quart, quart + [float('inf')]):
        rows = [r for r in table if lo < r['gap'] <= hi] if lo != float('-inf') else [r for r in table if r['gap'] <= hi]
        gap_buckets.append({'gap_range': [None if lo == float('-inf') else lo, None if hi == float('inf') else hi],
                            'queries': len(rows), 'mean_ndcg_gain': mean(r['always']['ndcg'] - r['rrf']['ndcg'] for r in rows)})
    return {
        'dataset': dataset, 'eligible_queries': len(table), 'model': meta['model'],
        'model_revision': meta['model_revision'], 'candidate_depth': meta['candidate_depth'],
        'agreement_depth': meta['agreement_depth'],
        'rrf': rrf, 'always': always,
        'pool_coverage': {'mean_recall_in_pool': mean(r['pool_recall'] for r in table),
                          'mean_recall_depth100': mean(r['depth100_recall'] for r in table),
                          'queries_with_no_gold_in_pool': sum(r['pool_recall'] == 0 for r in table),
                          'mean_distinct_units_in_pool': mean(r['pool_units'] for r in table)},
        'per_query_ndcg_change': {'helped': len(helped), 'hurt': len(hurt), 'unchanged': len(table) - len(helped) - len(hurt)},
        'agreement_buckets': buckets, 'gap_quartile_buckets': gap_buckets,
        'mean_cross_encoder_ms': mean(r['rerank_ms'] for r in table),
    }


def references(table, rates, seed=0):
    """Random gate (mean over 200 draws) and ndcg oracle at given rerank rates."""
    rng = random.Random(seed)
    gains = sorted(range(len(table)), key=lambda i: -(table[i]['always']['ndcg'] - table[i]['rrf']['ndcg']))
    out = []
    for rate in rates:
        n = round(rate * len(table))
        draws = []
        for _ in range(200):
            chosen = set(rng.sample(range(len(table)), n))
            draws.append(policy_metrics(table, [i in chosen for i in range(len(table))]))
        oracle = set(gains[:n])
        out.append({'rerank_rate': rate,
                    'random': {m: mean(d[m] for d in draws) for m in ('recall', 'rr', 'ndcg')},
                    'oracle': policy_metrics(table, [i in oracle for i in range(len(table))])})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scores', type=Path, action='append', required=True)
    p.add_argument('--processed-dir', type=Path, action='append', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if len(a.scores) != len(a.processed_dir) or a.output.exists():
        p.error('need matching --scores/--processed-dir pairs and a fresh output')
    loaded = []
    for scores, root in zip(a.scores, a.processed_dir):
        dataset, meta, table = per_query_table(scores, root)
        if meta['split'] != 'train' or meta['phase'] != 'development':
            p.error('development analysis accepts train-split scores only')
        loaded.append((dataset, meta, table))
    grid = gap_grid([t for _, _, t in loaded])
    sweep = []
    for signals in (('agreement', 'gap'), ('agreement',), ('gap',)):
        for at in (AGREEMENT_GRID if 'agreement' in signals else [0.0]):
            for gt in (grid if 'gap' in signals else [0.0]):
                entry = {'signals': list(signals), 'agreement_threshold': at, 'gap_threshold': gt, 'per_dataset': {}}
                for dataset, _, table in loaded:
                    entry['per_dataset'][dataset] = policy_metrics(table, rerank_mask(table, at, gt, signals))
                sweep.append(entry)
    result = {
        'phase': 'development (train split only)',
        'metric_cutoff': 10,
        'gate': 'rerank when agreement < agreement_threshold OR gap < gap_threshold',
        'inputs': {str(s): json.loads(s.with_suffix('.manifest.json').read_text())['output_sha256'][s.name] for s in a.scores},
        'datasets': {d: summarize(d, m, t) for d, m, t in loaded},
        'references': {d: references(t, [x / 10 for x in range(11)]) for d, _, t in loaded},
        'gap_grid': grid,
        'sweep': sweep,
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + '\n')
    for d in result['datasets'].values():
        print(json.dumps({k: d[k] for k in ('dataset', 'eligible_queries', 'rrf', 'always', 'pool_coverage', 'per_query_ndcg_change', 'agreement_buckets')}, indent=1))


if __name__ == '__main__':
    main()
