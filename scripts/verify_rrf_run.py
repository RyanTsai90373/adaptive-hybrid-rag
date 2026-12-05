"""Independently check run hashes, query coverage, ranks, and RRF scores."""
import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def rows(path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--processed-dir', type=Path, required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--dense-name', default='dense-bge-m3')
    p.add_argument('--rrf-name', default='rrf')
    args = p.parse_args()
    corpus = args.processed_dir / 'corpus.jsonl'
    query_path = args.processed_dir / 'queries.jsonl'
    query_ids = {r['query_id'] for r in rows(query_path)}
    chunk_ids = {r['chunk_id'] for r in rows(corpus)}
    paths = {'bm25': args.run_dir / 'bm25.jsonl', 'dense-bge-m3': args.run_dir / (args.dense_name + '.jsonl'), 'rrf': args.run_dir / (args.rrf_name + '.jsonl')}
    manifests = {name: json.loads(path.with_suffix('.manifest.json').read_text()) for name,path in paths.items()}
    for name,path in paths.items():
        if manifests[name]['output_sha256'][path.name] != sha(path):
            raise ValueError(f'{name} output checksum mismatch')
    m = manifests['rrf']
    if m['corpus_sha256'] != sha(corpus) or m['input_sha256']['queries.jsonl'] != sha(query_path) or m['input_sha256']['bm25_run'] != sha(paths['bm25']) or m['input_sha256']['dense_run'] != sha(paths['dense-bge-m3']):
        raise ValueError('RRF input checksum mismatch')
    scores = defaultdict(lambda: defaultdict(float))
    for name in ('bm25', 'dense-bge-m3'):
        prev = defaultdict(int)
        seen = defaultdict(set)
        for r in rows(paths[name]):
            q,c,rank = r['query_id'],r['chunk_id'],r['rank']
            if q not in query_ids or c not in chunk_ids or rank != prev[q]+1 or c in seen[q] or not math.isfinite(r['score']):
                raise ValueError(f'{name} invalid row')
            prev[q] = rank
            seen[q].add(c)
            if rank <= m['input_depth'] and not (name == 'bm25' and r.get('is_padding') is True):
                scores[q][c] += 1/(m['k']+rank)
        if set(prev) != query_ids or any(n < m['input_depth'] for n in prev.values()):
            raise ValueError(f'{name} query coverage or depth invalid')
    expected = {q: sorted(v.items(), key=lambda x:(-x[1],x[0]))[:m['output_depth']] for q,v in scores.items()}
    count = defaultdict(int)
    for r in rows(paths['rrf']):
        q = r['query_id']
        if q not in expected or count[q] >= len(expected[q]):
            raise ValueError('unexpected RRF row')
        chunk, score = expected[q][count[q]]
        count[q] += 1
        if r['rank'] != count[q] or r['chunk_id'] != chunk or not math.isclose(r['score'], score, rel_tol=1e-12):
            raise ValueError('RRF score or rank mismatch')
    if set(count) != query_ids or any(count[q] != len(expected[q]) for q in query_ids):
        raise ValueError('RRF coverage mismatch')
    print(f'Verified {len(count)} queries and {sum(count.values())} RRF rows; all scores and ranks recomputed.')

if __name__ == '__main__':
    main()
