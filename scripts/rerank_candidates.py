"""Score the first 50 RRF chunks with a cross-encoder and save per-query evidence."""
import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()

def records(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def grouped(path):
    data = defaultdict(list)
    for row in records(path):
        data[row['query_id']].append(row)
    for q, rows in data.items():
        rows.sort(key=lambda r: r['rank'])
        if [r['rank'] for r in rows] != list(range(1, len(rows)+1)) or len({r['chunk_id'] for r in rows}) != len(rows):
            raise ValueError(f'invalid ranking for {q}')
    return data

def environment():
    import platform
    import sentence_transformers
    import torch
    import transformers
    return {'python': platform.python_version(), 'platform': platform.platform(), 'machine': platform.machine(),
            'torch': torch.__version__, 'transformers': transformers.__version__,
            'sentence_transformers': sentence_transformers.__version__}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--processed-dir', type=Path, required=True)
    p.add_argument('--rrf', type=Path, required=True)
    p.add_argument('--bm25', type=Path, required=True)
    p.add_argument('--dense', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='mps')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--candidate-depth', type=int, default=50)
    p.add_argument('--agreement-depth', type=int, default=10)
    p.add_argument('--model', default='cross-encoder/ms-marco-MiniLM-L6-v2')
    p.add_argument('--revision', default='233902d25c440f23af6f7d6e94d2946bac0bee0a', help='Pinned model repository revision')
    p.add_argument('--phase', choices=['development','heldout'], required=True)
    p.add_argument('--policy', type=Path, action='append', help='Frozen train-only policy required for held-out scoring (repeatable)')
    args = p.parse_args()
    if args.output.exists() or args.output.with_suffix('.manifest.json').exists():
        p.error('output exists')
    if args.batch_size < 1 or args.candidate_depth < 1 or args.agreement_depth < 1:
        p.error('depth and batch size must be positive')
    prepared = json.loads((args.processed_dir / 'manifest.json').read_text())
    if args.phase == 'development' and prepared['split'] != 'train':
        p.error('development scoring requires train split')
    if args.phase == 'heldout':
        if prepared['split'] not in ('dev', 'test') or not args.policy:
            p.error('held-out scoring requires dev/test split and frozen train policy')
        for policy_path in args.policy:
            policy = json.loads(policy_path.read_text())
            if policy.get('status') != 'frozen' or policy.get('tuning_split') != 'train only' or policy.get('model') != args.model or policy.get('model_revision') != args.revision or policy.get('candidate_depth') != args.candidate_depth or policy.get('agreement_depth') != args.agreement_depth:
                p.error(f'policy {policy_path} is not frozen or settings mismatch')
            if policy.get('benchmark', prepared['dataset']) != prepared['dataset']:
                p.error(f'policy {policy_path} was tuned for another benchmark')
    corpus = {r['chunk_id']: r['text'] for r in records(args.processed_dir / 'corpus.jsonl')}
    queries = {r['query_id']: r['text'] for r in records(args.processed_dir / 'queries.jsonl')}
    if len(corpus) == 0 or len(queries) == 0:
        p.error('empty corpus or queries')
    meta = json.loads(args.rrf.with_suffix('.manifest.json').read_text())
    if meta['output_sha256'][args.rrf.name] != sha(args.rrf) or meta['corpus_sha256'] != sha(args.processed_dir / 'corpus.jsonl') or meta['input_sha256']['queries.jsonl'] != sha(args.processed_dir / 'queries.jsonl') or meta['input_sha256']['bm25_run'] != sha(args.bm25) or meta['input_sha256']['dense_run'] != sha(args.dense):
        p.error('input provenance mismatch')
    rrf, sparse, dense = grouped(args.rrf), grouped(args.bm25), grouped(args.dense)
    if any(set(g) != set(queries) for g in (rrf, sparse, dense)):
        p.error('run query sets differ')
    from sentence_transformers import CrossEncoder
    model = CrossEncoder(args.model, device=args.device, max_length=512, revision=args.revision)
    revision = args.revision
    # Warm up so model loading and MPS kernel compilation are not charged to the first query.
    model.predict([('warm up', 'warm up')] * min(args.batch_size, 2), batch_size=args.batch_size, show_progress_bar=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as out:
        for number, q in enumerate(sorted(queries), 1):
            ranked = rrf[q]
            if not ranked or any(r['chunk_id'] not in corpus for r in ranked):
                raise ValueError(f'empty or unknown candidates for {q}')
            pairs = [(queries[q], corpus[r['chunk_id']]) for r in ranked[:args.candidate_depth]]
            start = time.perf_counter()
            scores = model.predict(pairs, batch_size=args.batch_size, show_progress_bar=False, convert_to_numpy=True)
            elapsed = (time.perf_counter()-start)*1000
            vals = [float(x) for x in scores]
            if len(vals) != len(pairs) or not all(math.isfinite(x) for x in vals):
                raise ValueError(f'invalid scores for {q}')
            a = {r['chunk_id'] for r in sparse[q][:args.agreement_depth] if not r.get('is_padding', False)}
            b = {r['chunk_id'] for r in dense[q][:args.agreement_depth]}
            agreement = len(a & b) / args.agreement_depth
            gap = float(ranked[0]['score'] - ranked[1]['score']) if len(ranked) > 1 else 0.0
            out.write(json.dumps({'query_id':q,'chunk_ids':[r['chunk_id'] for r in ranked], 'rrf_scores':[r['score'] for r in ranked], 'cross_scores':vals, 'agreement':agreement, 'gap':gap, 'rerank_ms':elapsed})+'\n')
            if number % 100 == 0:
                print(f'scored {number}/{len(queries)}', flush=True)
    result = {'dataset':prepared['dataset'], 'split':prepared['split'], 'phase':args.phase, 'model':args.model, 'model_revision':revision, 'max_length':512, 'truncation':'cross-encoder tokenizer truncates query-passage pair to 512 tokens', 'candidate_depth':args.candidate_depth, 'agreement_depth':args.agreement_depth, 'agreement':'intersection size divided by agreement depth; BM25 padding removed', 'gap':'RRF score at rank 1 minus rank 2', 'device':args.device, 'batch_size':args.batch_size, 'input_sha256':{'rrf':sha(args.rrf),'bm25':sha(args.bm25),'dense':sha(args.dense),'corpus.jsonl':sha(args.processed_dir/'corpus.jsonl'),'queries.jsonl':sha(args.processed_dir/'queries.jsonl'),'policy':sorted(sha(x) for x in args.policy) if args.policy else None}, 'output_sha256':{args.output.name:sha(args.output)}, 'queries':len(queries), 'timing':'per-query cross-encoder scoring of the whole pool (= always-rerank stage cost); after one warm-up call; cached scores are not adaptive runtime', 'environment':environment()}
    args.output.with_suffix('.manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__ == '__main__':
    main()
