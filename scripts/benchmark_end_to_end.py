"""Same-machine per-query retrieval latency for all five systems (Member 3).

For every held-out query, in one warm process on one device, this measures each
stage in sequence: BM25, dense encoding + FAISS search, RRF, the adaptive gate
(agreement + gap), and cross-encoder scoring + sorting of the 50-chunk pool.
Per-query system latency is the sum of the stages that system executes:

  BM25      = bm25                   Dense = dense
  RRF       = bm25 + dense + fusion
  Always    = RRF + cross-encoder
  Adaptive  = RRF + gate + (cross-encoder if the frozen gate fires)

The cross-encoder is run for every query so that always-rerank and adaptive
see the same measured cost on the same query; adaptive only adds it when its
gate fires. Stages run sequentially (BM25 and dense are not parallelized).
Excludes model/index loading, warm-up, answer generation and output writing.

Indexes used here were rebuilt on this machine (BM25 is byte-identical to the
evaluated index; dense float16 vectors can differ slightly by device), so the
script also reports how often its fused ranking and pool match the evaluated
RRF run. Quality numbers come from the evaluated runs, not from this script.
"""
import argparse
import json
import math
import platform
import statistics
import time
from pathlib import Path

from apply_rerank import should_rerank
from bm25_retrieve import tokenize, top_ranked_documents
from rerank_candidates import records, sha
from rrf_retrieve import fuse


def stats(values):
    data = sorted(values)
    rank = lambda f: data[max(math.ceil(f * len(data)) - 1, 0)]
    return {'count': len(data), 'mean_ms': statistics.mean(data), 'p50_ms': rank(0.5), 'p95_ms': rank(0.95)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('processed-dir', 'bm25-index', 'dense-index', 'reference-rrf', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--policy', type=Path, action='append', required=True, help='Frozen gate(s); first is primary')
    p.add_argument('--cross-encoder', default='cross-encoder/ms-marco-MiniLM-L6-v2')
    p.add_argument('--cross-revision', default='233902d25c440f23af6f7d6e94d2946bac0bee0a')
    p.add_argument('--dense-revision', default='5617a9f61b028005a4858fdac845db406aefb181')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--trials', type=int, default=3)
    a = p.parse_args()
    manifest_path = a.output.with_suffix('.manifest.json')
    if a.output.exists() or manifest_path.exists() or a.trials < 1:
        p.error('fresh output and positive trials required')

    # Import torch (via sentence-transformers) before FAISS; the reverse order segfaults on macOS.
    from sentence_transformers import CrossEncoder, SentenceTransformer
    import faiss
    import sentence_transformers
    import torch
    # One FAISS thread: avoids the torch/FAISS OpenMP clash (segfault on the larger QASPER
    # index) and matches Member 2's single-thread timing setup.
    faiss.omp_set_num_threads(1)

    prepared = json.loads((a.processed_dir / 'manifest.json').read_text())
    corpus_hash = sha(a.processed_dir / 'corpus.jsonl')
    bm25_meta = json.loads((a.bm25_index / 'bm25_index_manifest.json').read_text())
    dense_meta = json.loads((a.dense_index / 'dense_index_manifest.json').read_text())
    if bm25_meta['corpus_sha256'] != corpus_hash or dense_meta['corpus_sha256'] != corpus_hash:
        p.error('index built from a different corpus')
    for directory, meta in ((a.bm25_index, bm25_meta), (a.dense_index, dense_meta)):
        for name, digest in meta['output_sha256'].items():
            if sha(directory / name) != digest:
                p.error(f'index checksum mismatch: {directory / name}')
    policies = [json.loads(x.read_text()) for x in a.policy]
    for policy in policies:
        if policy.get('status') != 'frozen' or policy.get('benchmark', prepared['dataset']) != prepared['dataset']:
            p.error('policies must be frozen and match the benchmark')
    pool_depth, agreement_depth = policies[0]['candidate_depth'], policies[0]['agreement_depth']

    corpus = {r['chunk_id']: r['text'] for r in records(a.processed_dir / 'corpus.jsonl')}
    queries = list(records(a.processed_dir / 'queries.jsonl'))
    reference = {}
    for r in records(a.reference_rrf):
        reference.setdefault(r['query_id'], []).append(r['chunk_id'])
    sparse_index = json.loads((a.bm25_index / 'bm25_index.json').read_text())
    sparse_ids = json.loads((a.bm25_index / 'chunk_ids.json').read_text())
    zero_order = sorted(range(len(sparse_ids)), key=lambda i: sparse_ids[i])
    dense_ids = json.loads((a.dense_index / 'chunk_ids.json').read_text())
    index = faiss.read_index(str(a.dense_index / 'index.faiss'))
    encoder = SentenceTransformer(dense_meta['model'], device='mps', revision=a.dense_revision,
                                  model_kwargs={'dtype': dense_meta.get('model_dtype', 'float32')})
    reranker = CrossEncoder(a.cross_encoder, device='mps', max_length=512, revision=a.cross_revision)
    # Warm up every stage outside the measured loop.
    warm = queries[0]['text']
    top_ranked_documents(tokenize(warm), sparse_index, sparse_ids, 100, zero_order)
    index.search(encoder.encode([warm], normalize_embeddings=True, convert_to_numpy=True), 100)
    reranker.predict([(warm, corpus[dense_ids[0]])] * 2, batch_size=a.batch_size, show_progress_bar=False)
    fuse([], [], 60, 100, 100)

    names = ['adaptive'] + [('adaptive_per_benchmark' if pol.get('benchmark') else f'adaptive_{i}') for i, pol in enumerate(policies[1:], 2)]
    per_trial = []
    agreement_with_reference = {'identical_ranking': 0, 'identical_pool_set': 0, 'queries': len(queries)}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as out:
        for trial in range(1, a.trials + 1):
            totals = {k: [] for k in ['bm25', 'dense', 'rrf', 'always'] + names}
            stage_lists = {k: [] for k in ('bm25', 'dense', 'fusion', 'gate', 'cross_encoder')}
            fired = {n: 0 for n in names}
            for number, query in enumerate(queries, 1):
                text = query['text']
                t0 = time.perf_counter_ns()
                sparse = top_ranked_documents(tokenize(text), sparse_index, sparse_ids, 100, zero_order)
                sparse_rows = [{'chunk_id': sparse_ids[i], 'rank': r, 'is_padding': s == 0.0}
                               for r, (i, s) in enumerate(sparse, 1)]
                t1 = time.perf_counter_ns()
                vector = encoder.encode([text], normalize_embeddings=True, convert_to_numpy=True)
                _, neighbors = index.search(vector, 100)
                if any(i < 0 or i >= len(dense_ids) for i in neighbors[0]):
                    raise ValueError('invalid FAISS neighbor')
                dense_rows = [{'chunk_id': dense_ids[i], 'rank': r} for r, i in enumerate(neighbors[0], 1)]
                t2 = time.perf_counter_ns()
                fused = fuse(sparse_rows, dense_rows, 60, 100, 100)
                t3 = time.perf_counter_ns()
                top_sparse = {r['chunk_id'] for r in sparse_rows[:agreement_depth] if not r['is_padding']}
                top_dense = {r['chunk_id'] for r in dense_rows[:agreement_depth]}
                row = {'agreement': len(top_sparse & top_dense) / agreement_depth,
                       'gap': fused[0][1] - fused[1][1] if len(fused) > 1 else 0.0}
                decisions = [should_rerank(row, 'adaptive', policy) for policy in policies]
                t4 = time.perf_counter_ns()
                pool = [c for c, _ in fused[:pool_depth]]
                scores = reranker.predict([(text, corpus[c]) for c in pool], batch_size=a.batch_size,
                                          show_progress_bar=False, convert_to_numpy=True)
                order = sorted(range(len(pool)), key=lambda i: (-float(scores[i]), i))
                _ = [pool[i] for i in order] + [c for c, _ in fused[pool_depth:]]
                t5 = time.perf_counter_ns()
                ms = lambda x, y: (y - x) / 1e6
                stage = {'bm25': ms(t0, t1), 'dense': ms(t1, t2), 'fusion': ms(t2, t3), 'gate': ms(t3, t4),
                         'cross_encoder': ms(t4, t5)}
                for k, v in stage.items():
                    stage_lists[k].append(v)
                rrf_ms = stage['bm25'] + stage['dense'] + stage['fusion']
                system = {'bm25': stage['bm25'], 'dense': stage['dense'], 'rrf': rrf_ms,
                          'always': rrf_ms + stage['cross_encoder']}
                for name, decided in zip(names, decisions):
                    fired[name] += decided
                    system[name] = rrf_ms + stage['gate'] + (stage['cross_encoder'] if decided else 0.0)
                for k, v in system.items():
                    totals[k].append(v)
                if trial == 1:
                    ids = [c for c, _ in fused]
                    agreement_with_reference['identical_ranking'] += ids == reference[query['query_id']]
                    agreement_with_reference['identical_pool_set'] += set(ids[:pool_depth]) == set(reference[query['query_id']][:pool_depth])
                out.write(json.dumps({'trial': trial, 'query_id': query['query_id'], 'stage_ms': stage,
                                      'system_ms': system, 'decisions': dict(zip(names, decisions)), **row}) + '\n')
                if number % 100 == 0:
                    print(f'trial {trial}: {number}/{len(queries)}', flush=True)
            per_trial.append({'systems': {k: stats(v) for k, v in totals.items()},
                              'stages': {k: stats(v) for k, v in stage_lists.items()},
                              'rerank_rate': {n: c / len(queries) for n, c in fired.items()}})
    median = lambda key, group, field: statistics.median(t[group][key][field] for t in per_trial)
    summary = {g: {k: {f: median(k, g, f) for f in ('mean_ms', 'p50_ms', 'p95_ms')} for k in per_trial[0][g]}
               for g in ('systems', 'stages')}
    manifest = {
        'faiss_threads': 1, 'scope': __doc__.split('\n\n')[1].replace('\n', ' '), 'dataset': prepared['dataset'], 'split': prepared['split'],
        'queries': len(queries), 'trials': a.trials, 'device': 'mps', 'batch_size': a.batch_size,
        'dense_model': dense_meta['model'], 'dense_revision': a.dense_revision, 'dense_dtype': dense_meta.get('model_dtype'),
        'cross_encoder': a.cross_encoder, 'cross_revision': a.cross_revision, 'pool_depth': pool_depth,
        'policies': {n: str(x) for n, x in zip(names, a.policy)}, 'policy_sha256': {n: sha(x) for n, x in zip(names, a.policy)},
        'fused_ranking_vs_evaluated_rrf': agreement_with_reference,
        'median_over_trials': summary, 'per_trial': per_trial,
        'estimator': 'nearest-rank percentiles over one latency per query; median of per-trial statistics',
        'environment': {'python': platform.python_version(), 'platform': platform.platform(), 'torch': torch.__version__,
                        'sentence_transformers': sentence_transformers.__version__, 'faiss': faiss.__version__},
        'input_sha256': {'corpus.jsonl': corpus_hash, 'queries.jsonl': sha(a.processed_dir / 'queries.jsonl'),
                         'reference_rrf': sha(a.reference_rrf)},
        'output_sha256': {a.output.name: sha(a.output)},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest['median_over_trials'], indent=2))
    print(json.dumps(agreement_with_reference))


if __name__ == '__main__':
    main()
