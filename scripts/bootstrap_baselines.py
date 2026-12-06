"""Paired bootstrap confidence intervals for fusion against the two baselines.

The reranking bootstrap (bootstrap_rerank.py) covers always/adaptive against
RRF, because those three systems share a cached per-query table. The report
also claims that fusion improves on both required baselines, which needs
per-query BM25 and dense metrics; this script recomputes them from the
handed-off runs and reports the same kind of interval.

Scoring reuses evaluate_retrieval.py's rules through rerank_analysis.py: fold
chunks to distinct QASPER paragraphs or SciFact documents by best rank, drop
explicitly marked BM25 padding, and score at depth 10. Recomputed macro means
are checked against the saved held-out summary before any resampling, so the
per-query table is provably the same quantity the report's table reports.
"""
import argparse
import json
import random
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

from bootstrap_rerank import interval
from evaluate_retrieval import evaluate, read, sha
from rerank_analysis import load_gold, query_metrics
from verify_final_evaluation import ROOT, close, extract

HELDOUT = (('scifact', 'test'), ('qasper', 'dev'))
RUNS = {'bm25': 'bm25', 'dense': 'dense-bge-m3', 'rrf': 'rrf'}
INDEX_SUFFIX = {'bm25': 'bm25', 'dense': 'bge-m3-fp16-mps'}
PAIRS = [('rrf', 'bm25'), ('rrf', 'dense'), ('dense', 'bm25')]
METRICS = {'ndcg': 'nDCG@10', 'rr': 'MRR@10', 'recall': 'Recall@10'}


def per_query(run, gold, mapping):
    """One metric record per eligible query, in the run's own rank order."""
    rankings = defaultdict(list)
    for row in read(run):
        if not row.get('is_padding', False):
            rankings[row['query_id']].append((row['rank'], row['chunk_id']))
    table = {}
    for query_id, relevance in gold.items():
        chunk_ids = [chunk for _, chunk in sorted(rankings[query_id])]
        if not chunk_ids:
            raise ValueError(f'no scored rows for eligible query {query_id}')
        table[query_id] = query_metrics(chunk_ids, relevance, mapping)
    return table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--summary', type=Path,
                   default=ROOT / 'results/member3-rerank-v1/heldout-summary.json')
    p.add_argument('--output', type=Path,
                   default=ROOT / 'results/member4-evaluation-v1/baseline-bootstrap.json')
    p.add_argument('--draws', type=int, default=10000)
    a = p.parse_args()
    if a.output.exists():
        p.error('output exists; choose a new output path')
    saved = json.loads(a.summary.read_text())
    archive_path = ROOT / 'handoff/member2-retrieval-v1.zip'
    result = {'method': f'paired bootstrap over eligible queries, {a.draws} draws, seed 0, '
                        '95% percentile interval',
              'scope': 'fusion against the two required baselines; complements '
                       'heldout-bootstrap.json, which compares reranking against fusion',
              'scoring': 'evaluate_retrieval.py rules via rerank_analysis.query_metrics; '
                         'macro means checked against heldout-summary.json before resampling',
              'input_sha256': {str(path.relative_to(ROOT)): sha(path)
                               for path in (archive_path, a.summary)},
              'datasets': {}}
    with tempfile.TemporaryDirectory(prefix='baseline-bootstrap-') as temp:
        temporary = Path(temp)
        with zipfile.ZipFile(archive_path) as archive:
            for dataset, split in HELDOUT:
                prefix = f'data/processed/{dataset}/{split}/'
                names = ['manifest.json', 'corpus.jsonl', 'queries.jsonl']
                names += ['gold.jsonl', 'evidence_manifest.json'] if dataset == 'qasper' else ['qrels.jsonl']
                for name in names:
                    extract(archive, prefix + name, temporary)
                root = temporary / f'data/processed/{dataset}/{split}'
                gold, mapping, _, _ = load_gold(root)

                tables = {}
                for system, filename in RUNS.items():
                    base = f'runs/{dataset}-{split}-provisional/'
                    run = extract(archive, base + filename + '.jsonl', temporary)
                    extract(archive, base + filename + '.manifest.json', temporary)
                    index = None
                    if system in INDEX_SUFFIX:
                        index = extract(archive, f'data/indexes/{dataset}-{split}-'
                                        f'{INDEX_SUFFIX[system]}/{system}_index_manifest.json', temporary)
                    aggregate = evaluate(root, run, index)
                    expected = saved['datasets'][dataset]['retrieval_quality'][system]
                    for metric, value in aggregate['metrics'].items():
                        close(value, expected[metric], f'{dataset}/{system}/{metric}')
                    tables[system] = per_query(run, gold, mapping)
                    count = len(tables[system])
                    for metric, label in METRICS.items():
                        key = {'ndcg': 'ndcg@10', 'rr': 'mrr@10', 'recall': 'recall@10'}[metric]
                        close(sum(r[metric] for r in tables[system].values()) / count,
                              expected[key], f'{dataset}/{system}/per-query mean {label}')

                queries = sorted(gold)
                differences = {}
                for metric, label in METRICS.items():
                    for x, y in PAIRS:
                        diffs = [tables[x][q][metric] - tables[y][q][metric] for q in queries]
                        lo, hi = interval(diffs, a.draws, random.Random(0))
                        differences[f'{label}: {x} - {y}'] = {
                            'mean_diff': sum(diffs) / len(diffs), 'ci95': [lo, hi],
                            'excludes_zero': lo > 0 or hi < 0}
                result['datasets'][dataset] = {'queries': len(queries), 'differences': differences}

    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    for dataset, block in result['datasets'].items():
        for key, value in block['differences'].items():
            print(dataset, key, round(value['mean_diff'], 4),
                  [round(c, 4) for c in value['ci95']], '*' if value['excludes_zero'] else '')


if __name__ == '__main__':
    main()
