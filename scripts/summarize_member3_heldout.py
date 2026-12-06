"""Evaluate all five systems on the held-out splits and summarize reranking cost.

Systems: BM25, dense (BGE-M3), RRF, always-rerank, adaptive-rerank (live run).
Retrieval quality uses evaluate_retrieval.evaluate (same eligibility, unit
folding and padding rules as the rest of the team). Cost is reported per query
with the shared nearest-rank estimator. Also writes per-query metrics for
error analysis next to the summary.
"""
import argparse
import gzip
import json
import math
from pathlib import Path

from apply_rerank import order
from evaluate_retrieval import evaluate, read, sha
from rerank_analysis import load_gold, mean, query_metrics

SPLITS = {'scifact': 'test', 'qasper': 'dev'}


def stats(values):
    data = sorted(values)
    if not data:
        return {'count': 0}
    rank = lambda f: data[max(math.ceil(f * len(data)) - 1, 0)]
    return {'count': len(data), 'mean_ms': sum(data) / len(data), 'p50_ms': rank(0.5), 'p95_ms': rank(0.95)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--heldout-dir', type=Path, required=True)
    p.add_argument('--policy', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    policy = json.loads(a.policy.read_text())
    summary = {'policy': {k: policy[k] for k in ('agreement_threshold', 'gap_threshold', 'selection_rule', 'model', 'model_revision', 'candidate_depth')},
               'policy_sha256': sha(a.policy), 'metric_policy': None, 'datasets': {}}
    per_query_rows = []
    for dataset, split in SPLITS.items():
        root = Path('data/processed') / dataset / split
        base = Path('runs') / f'{dataset}-{split}-provisional'
        out = a.heldout_dir / f'{dataset}-{split}'
        idx = Path('data/indexes')
        systems = {
            'bm25': (base / 'bm25.jsonl', idx / f'{dataset}-{split}-bm25' / 'bm25_index_manifest.json'),
            'dense': (base / 'dense-bge-m3.jsonl', idx / f'{dataset}-{split}-bge-m3-fp16-mps' / 'dense_index_manifest.json'),
            'rrf': (base / 'rrf.jsonl', None),
            'always_rerank': (out / 'always.jsonl', None),
            'adaptive_rerank': (out / 'adaptive-live.jsonl', None),
            'adaptive_rerank_cached': (out / 'adaptive.jsonl', None),
        }
        quality = {}
        for name, (run, manifest) in systems.items():
            result = evaluate(root, run, manifest)
            summary['metric_policy'] = result['policy']
            quality[name] = {'run_sha256': result['run_sha256'], **result['metrics']}
        scores_meta = json.loads((out / 'scores.manifest.json').read_text())
        score_rows = list(read(out / 'scores.jsonl'))
        live_meta = json.loads((out / 'adaptive-live.manifest.json').read_text())
        live = list(read(out / 'adaptive-live.decisions.jsonl'))
        verification = json.loads((out / 'verification.json').read_text())
        gold, mapping, unit, _ = load_gold(root)
        decided = {r['query_id']: r['reranked'] for r in live}
        eligible = [r for r in score_rows if r['query_id'] in gold]
        helped = hurt = 0
        for r in eligible:
            rrf_m = query_metrics(order(r, False), gold[r['query_id']], mapping)
            alw_m = query_metrics(order(r, True), gold[r['query_id']], mapping)
            ada_m = alw_m if decided[r['query_id']] else rrf_m
            helped += alw_m['ndcg'] > rrf_m['ndcg']
            hurt += alw_m['ndcg'] < rrf_m['ndcg']
            pool = set(dict.fromkeys(mapping[c] for c in r['chunk_ids'][:len(r['cross_scores'])]))
            per_query_rows.append({'dataset': dataset, 'split': split, 'query_id': r['query_id'],
                                   'agreement': r['agreement'], 'gap': r['gap'], 'adaptive_reranked': decided[r['query_id']],
                                   'pool_recall': len(pool & gold[r['query_id']]) / len(gold[r['query_id']]),
                                   'rrf': rrf_m, 'always': alw_m, 'adaptive': ada_m})
        rows_d = [x for x in per_query_rows if x['dataset'] == dataset]
        summary['datasets'][dataset] = {
            'split': split, 'queries': len(score_rows), 'eligible_queries': len(eligible), 'unit': unit,
            'retrieval_quality': quality,
            'candidate_pool': {'depth_chunks': scores_meta['candidate_depth'],
                               'mean_recall_in_pool': mean(x['pool_recall'] for x in rows_d),
                               'queries_with_no_gold_in_pool': sum(x['pool_recall'] == 0 for x in rows_d)},
            'always_vs_rrf_per_query_ndcg@10': {'helped': helped, 'hurt': hurt, 'unchanged': len(eligible) - helped - hurt},
            'adaptive_decisions': {'reranked': live_meta['counts']['reranked'], 'queries': live_meta['counts']['queries'],
                                   'rerank_rate': live_meta['rerank_rate'], 'cross_encoder_pairs': live_meta['counts']['pairs'],
                                   'reranked_eligible': sum(x['adaptive_reranked'] for x in rows_d)},
            'cost_ms_per_query': {
                'always_rerank_cross_encoder': stats([r['rerank_ms'] for r in score_rows]),
                'adaptive_live_stage': stats([r['stage_latency_ms'] for r in live]),
                'adaptive_live_cross_encoder_only_reranked': stats([r['cross_encoder_ms'] for r in live if r['reranked']]),
                'scope': 'reranking stage only (pair construction, cross-encoder, sort); excludes retrieval, fusion, model loading, warm-up, writing',
                'always_pairs_per_query': scores_meta['candidate_depth'], 'batch_size': scores_meta['batch_size'],
                'device': scores_meta['device'], 'environment': scores_meta.get('environment')},
            'verification': verification,
        }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(summary, indent=2) + '\n')
    with gzip.open(a.output.with_name('heldout-per-query.jsonl.gz'), 'wt') as f:
        for row in per_query_rows:
            f.write(json.dumps(row) + '\n')
    for d, s in summary['datasets'].items():
        print(d, {k: round(v['ndcg@10'], 4) for k, v in s['retrieval_quality'].items()}, 'rate', round(s['adaptive_decisions']['rerank_rate'], 3))


if __name__ == '__main__':
    main()
