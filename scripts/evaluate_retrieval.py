"""Score ranked chunks against QASPER paragraphs or SciFact document qrels."""
import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def read(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(x) for x in f if x.strip()]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def score(ranking, gold, k):
    hits = [int(x in gold) for x in ranking[:k]]
    num = sum(hits)
    rr = next((1 / i for i, hit in enumerate(hits, 1) if hit), 0.0)
    dcg = sum(hit / math.log2(i + 1) for i, hit in enumerate(hits, 1))
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(k, len(gold)) + 1))
    return {'recall': num / len(gold), 'hit': float(num > 0), 'rr': rr, 'ndcg': dcg / ideal}


def evaluate(root, run, index_manifest=None):
    manifest = json.loads((root / 'manifest.json').read_text())
    corpus_path, queries_path = root / 'corpus.jsonl', root / 'queries.jsonl'
    if manifest['output_sha256']['corpus.jsonl'] != sha(corpus_path):
        raise ValueError('prepared corpus checksum mismatch')
    corpus = read(corpus_path)
    chunks = {r['chunk_id']: r for r in corpus}
    queries = {r['query_id'] for r in read(queries_path)}
    if len(chunks) != len(corpus) or not queries:
        raise ValueError('duplicate corpus IDs or no queries')
    dataset = manifest['dataset']
    if dataset == 'qasper':
        evidence = json.loads((root / 'evidence_manifest.json').read_text())
        if evidence['input_sha256']['manifest.json'] != sha(root / 'manifest.json') or any(evidence['output_sha256'][name] != sha(root / name) for name in ('queries.jsonl', 'gold.jsonl')):
            raise ValueError('QASPER annotation provenance mismatch')
        goldrows = read(root / 'gold.jsonl')
        if len({r['query_id'] for r in goldrows}) != len(goldrows):
            raise ValueError('duplicate gold query IDs')
        gold = {r['query_id']: set(r['paragraph_ids']) for r in goldrows if r['all_evidence_mapped'] and r['paragraph_ids']}
        unit = 'paragraph_id'
    elif dataset == 'scifact':
        if any(manifest['output_sha256'][name] != sha(root / name) for name in ('queries.jsonl', 'qrels.jsonl')):
            raise ValueError('SciFact annotation provenance mismatch')
        gold = defaultdict(set)
        for r in read(root / 'qrels.jsonl'):
            if r['score'] > 0:
                gold[r['query_id']].add(r['doc_id'])
        gold = dict(gold)
        unit = 'doc_id'
    else:
        raise ValueError('unsupported dataset')
    if not gold or not set(gold).issubset(queries):
        raise ValueError('invalid gold query set')
    metadata = json.loads(run.with_suffix('.manifest.json').read_text())
    if metadata['output_sha256'][run.name] != sha(run) or metadata['input_sha256']['queries.jsonl'] != sha(queries_path):
        raise ValueError('run/query checksum mismatch')
    corpus_hash = sha(corpus_path)
    if metadata.get('corpus_sha256') != corpus_hash:
        if index_manifest is None:
            raise ValueError('index manifest required for corpus provenance')
        index = json.loads(index_manifest.read_text())
        if index['corpus_sha256'] != corpus_hash or metadata['input_sha256'][index_manifest.name] != sha(index_manifest):
            raise ValueError('index provenance mismatch')
    rankings = defaultdict(list)
    seen = defaultdict(set)
    for r in read(run):
        q, cid, rank = r['query_id'], r['chunk_id'], r['rank']
        if q not in queries or cid not in chunks or type(rank) is not int or rank != len(rankings[q])+1 or cid in seen[q]:
            raise ValueError('invalid query, chunk, rank or duplicate')
        if not isinstance(r['score'], (float, int)) or not math.isfinite(r['score']):
            raise ValueError('non-finite score')
        rankings[q].append(r)
        seen[q].add(cid)
    if set(rankings) != queries:
        raise ValueError('run does not cover all queries')
    totals = defaultdict(float)
    for q, relevance in gold.items():
        distinct, observed = [], set()
        for row in rankings[q]:
            if row.get('is_padding', False):
                continue
            ident = chunks[row['chunk_id']][unit]
            if ident not in observed:
                distinct.append(ident)
                observed.add(ident)
        for k in (1, 5, 10, 20, 100):
            result = score(distinct, relevance, k)
            totals[f'recall@{k}'] += result['recall']
            totals[f'hit@{k}'] += result['hit']
            if k == 10:
                totals['mrr@10'] += result['rr']
                totals['ndcg@10'] += result['ndcg']
    return {'dataset': dataset, 'split': manifest['split'], 'query_count': len(queries),
            'eligible_queries': len(gold), 'excluded_queries': len(queries)-len(gold),
            'unit': unit, 'run': str(run), 'run_sha256': sha(run), 'corpus_sha256': corpus_hash,
            'policy': 'QASPER all_evidence_mapped with nonempty positives; SciFact positive document qrels; deduplicate by best rank; remove explicit padding',
            'metrics': {k: v / len(gold) for k, v in totals.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--processed-dir', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--index-manifest', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error('output exists')
    result = evaluate(a.processed_dir, a.run, a.index_manifest)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
