"""Shared per-query evaluation helpers for reranking analysis (Member 3).

Every function works on the cached score files written by rerank_candidates.py:
one row per query with the RRF-ordered chunk IDs, RRF scores, cross-encoder
scores for the first `candidate_depth` chunks, and the two confidence signals.
Metrics use the same unit/deduplication/eligibility rules as
evaluate_retrieval.py: QASPER paragraphs (fully mapped evidence only), SciFact
positive document qrels; chunks are folded to distinct units by best rank.
"""
import json
from collections import defaultdict
from pathlib import Path

from apply_rerank import order
from evaluate_retrieval import read, score, sha

METRIC_K = 10


def load_gold(root):
    """Return (gold: query_id -> set(unit), chunk -> unit mapping, unit name, dataset)."""
    root = Path(root)
    prepared = json.loads((root / 'manifest.json').read_text())
    if prepared['output_sha256']['corpus.jsonl'] != sha(root / 'corpus.jsonl'):
        raise ValueError('corpus checksum mismatch')
    if prepared['dataset'] == 'qasper':
        evidence = json.loads((root / 'evidence_manifest.json').read_text())
        if evidence['output_sha256']['gold.jsonl'] != sha(root / 'gold.jsonl'):
            raise ValueError('QASPER gold checksum mismatch')
        gold = {r['query_id']: set(r['paragraph_ids']) for r in read(root / 'gold.jsonl')
                if r['all_evidence_mapped'] and r['paragraph_ids']}
        unit = 'paragraph_id'
    elif prepared['dataset'] == 'scifact':
        if prepared['output_sha256']['qrels.jsonl'] != sha(root / 'qrels.jsonl'):
            raise ValueError('SciFact qrels checksum mismatch')
        gold = defaultdict(set)
        for r in read(root / 'qrels.jsonl'):
            if r['score'] > 0:
                gold[r['query_id']].add(r['doc_id'])
        gold = dict(gold)
        unit = 'doc_id'
    else:
        raise ValueError('unsupported dataset')
    mapping = {r['chunk_id']: r[unit] for r in read(root / 'corpus.jsonl')}
    return gold, mapping, unit, prepared['dataset']


def distinct_units(chunk_ids, mapping):
    return list(dict.fromkeys(mapping[c] for c in chunk_ids))


def query_metrics(chunk_ids, gold, mapping, k=METRIC_K):
    result = score(distinct_units(chunk_ids, mapping), gold, k)
    return {'recall': result['recall'], 'rr': result['rr'], 'ndcg': result['ndcg'], 'hit': result['hit']}


def per_query_table(scores_path, processed_dir):
    """One record per eligible query: signals, RRF metrics, always-rerank metrics, pool coverage."""
    gold, mapping, _, dataset = load_gold(processed_dir)
    meta = json.loads(Path(scores_path).with_suffix('.manifest.json').read_text())
    if meta['output_sha256'][Path(scores_path).name] != sha(Path(scores_path)):
        raise ValueError('score file checksum mismatch')
    if meta['input_sha256']['corpus.jsonl'] != sha(Path(processed_dir) / 'corpus.jsonl'):
        raise ValueError('score file built from a different corpus')
    table = []
    for row in read(Path(scores_path)):
        q = row['query_id']
        if q not in gold:
            continue
        pool = row['chunk_ids'][:len(row['cross_scores'])]
        pool_units = set(distinct_units(pool, mapping))
        all_units = set(distinct_units(row['chunk_ids'], mapping))
        table.append({
            'query_id': q, 'agreement': row['agreement'], 'gap': row['gap'], 'rerank_ms': row['rerank_ms'],
            'rrf': query_metrics(order(row, False), gold[q], mapping),
            'always': query_metrics(order(row, True), gold[q], mapping),
            'pool_recall': len(pool_units & gold[q]) / len(gold[q]),
            'depth100_recall': len(all_units & gold[q]) / len(gold[q]),
            'pool_units': len(pool_units),
        })
    if not table:
        raise ValueError('no eligible queries')
    return dataset, meta, table


def rerank_mask(table, agreement_threshold, gap_threshold, signals=('agreement', 'gap')):
    """Low confidence (rerank) when agreement < a OR gap < g; a signal not in `signals` never fires."""
    return [('agreement' in signals and r['agreement'] < agreement_threshold) or
            ('gap' in signals and r['gap'] < gap_threshold) for r in table]


def policy_metrics(table, mask):
    n = len(table)
    out = {'queries': n, 'rerank_rate': sum(mask) / n}
    for metric in ('recall', 'rr', 'ndcg', 'hit'):
        out[metric] = sum(r['always' if m else 'rrf'][metric] for r, m in zip(table, mask)) / n
    return out


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None
