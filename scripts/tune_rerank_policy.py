"""Select and freeze the adaptive reranking gate on train data only.

Gate: rerank when agreement < A  OR  gap < G, where
  agreement = |BM25 top-10 (non-padding) ∩ dense top-10| / 10
  gap       = RRF score at rank 1 minus RRF score at rank 2.
Otherwise the RRF order is returned unchanged.

Selection rule (fixed before inspecting the sweep):
  For each benchmark, the gate must retain at least `--retain` (default 0.9) of
  always-rerank's nDCG@10 gain over RRF (if always-rerank does not beat RRF on a
  benchmark, the gate must be no worse than always-rerank there). Among gates that
  satisfy every benchmark, pick the lowest mean rerank rate; break ties by higher
  macro nDCG@10, then smaller thresholds. One shared (A, G) is used for both
  benchmarks. Thresholds are selected in-sample on train; held-out data is never read.
"""
import argparse
import json
from pathlib import Path

from analyze_rerank_dev import AGREEMENT_GRID, gap_grid
from rerank_analysis import per_query_table, policy_metrics, rerank_mask

METRIC = 'ndcg'


def feasible(stats, baselines, retain):
    for dataset, s in stats.items():
        rrf, always = baselines[dataset]
        gain = always - rrf
        floor = rrf + retain * gain if gain > 0 else always
        if s[METRIC] < floor - 1e-12:
            return False
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scores', type=Path, action='append', required=True)
    p.add_argument('--processed-dir', type=Path, action='append', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--retain', type=float, default=0.9)
    a = p.parse_args()
    if len(a.scores) != len(a.processed_dir) or not 0 <= a.retain <= 1 or a.output.exists():
        p.error('need matching inputs, retain in [0,1], and a fresh output')
    loaded, hashes = [], {}
    for path, root in zip(a.scores, a.processed_dir):
        prepared = json.loads((root / 'manifest.json').read_text())
        dataset, meta, table = per_query_table(path, root)
        if meta['split'] != 'train' or prepared['split'] != 'train' or meta['phase'] != 'development':
            p.error('only checksum-verified train scores are allowed')
        loaded.append((dataset, meta, table))
        hashes[str(path)] = meta['output_sha256'][path.name]
    if len({(m['candidate_depth'], m['agreement_depth'], m['model'], m['model_revision']) for _, m, _ in loaded}) != 1:
        p.error('candidate depth, agreement depth and model must match across benchmarks')
    baselines = {d: (policy_metrics(t, [False] * len(t))[METRIC], policy_metrics(t, [True] * len(t))[METRIC])
                 for d, _, t in loaded}
    options = []
    for at in AGREEMENT_GRID:
        for gt in gap_grid([t for _, _, t in loaded]):
            stats = {d: policy_metrics(t, rerank_mask(t, at, gt)) for d, _, t in loaded}
            if feasible(stats, baselines, a.retain):
                rate = sum(s['rerank_rate'] for s in stats.values()) / len(stats)
                macro = sum(s[METRIC] for s in stats.values()) / len(stats)
                options.append((rate, -macro, at, gt, stats))
    if not options:
        p.error('no feasible gate')
    rate, _, at, gt, stats = min(options, key=lambda x: (x[0], x[1], x[2], x[3]))
    meta = loaded[0][1]
    result = {
        'status': 'frozen', 'tuning_split': 'train only',
        'selection_rule': f'lowest mean rerank rate s.t. each benchmark keeps >= {a.retain:.0%} of always-rerank nDCG@10 gain over RRF; '
                          + ('shared thresholds' if len(loaded) > 1 else f'thresholds for {loaded[0][0]} only'),
        'gate': 'rerank if agreement < agreement_threshold or gap < gap_threshold',
        'agreement_threshold': at, 'gap_threshold': gt, 'retain': a.retain, 'metric': 'nDCG@10',
        'candidate_depth': meta['candidate_depth'], 'agreement_depth': meta['agreement_depth'],
        'model': meta['model'], 'model_revision': meta['model_revision'],
        'training_baselines': {d: {'rrf_ndcg@10': r, 'always_ndcg@10': al} for d, (r, al) in baselines.items()},
        'training_results': stats, 'mean_rerank_rate': rate, 'feasible_gates': len(options),
        'input_score_sha256': hashes,
        'limitations': ['in-sample threshold selection on train; no cross-validation',
                        'shared thresholds across benchmarks' if len(loaded) > 1 else
                        'per-benchmark variant added after inspecting the train sweep (still before any held-out scoring)',
                        'held-out labels never consulted'],
    }
    if len(loaded) == 1:
        result['benchmark'] = loaded[0][0]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
