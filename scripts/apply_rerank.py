"""Create always/adaptive rankings from cached cross-encoder scores."""
import argparse
import json
import math
import time
from pathlib import Path
from rerank_candidates import records, sha

def order(row, rerank):
    ids = row['chunk_ids']
    scores = row['cross_scores']
    if not scores or len(scores) > len(ids) or not all(math.isfinite(x) for x in scores):
        raise ValueError('invalid cross scores')
    prefix = list(range(len(scores)))
    if rerank:
        prefix.sort(key=lambda i: (-scores[i], i, ids[i]))
    return [ids[i] for i in prefix] + ids[len(scores):]

def should_rerank(row, mode, policy):
    return mode == 'always' or row['agreement'] < policy['agreement_threshold'] or row['gap'] < policy['gap_threshold']

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scores', type=Path, required=True)
    p.add_argument('--mode', choices=['always','adaptive'], required=True)
    p.add_argument('--policy', type=Path, help='Frozen development-derived policy JSON; required for adaptive')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists() or a.output.with_suffix('.manifest.json').exists():
        p.error('output already exists')
    source = json.loads(a.scores.with_suffix('.manifest.json').read_text())
    if source['output_sha256'][a.scores.name] != sha(a.scores):
        p.error('score checksum mismatch')
    if a.mode == 'adaptive' and not a.policy:
        p.error('adaptive requires frozen policy')
    policy = json.loads(a.policy.read_text()) if a.policy else None
    if policy and (policy.get('status') != 'frozen' or policy.get('candidate_depth') != source['candidate_depth'] or policy.get('agreement_depth') != source['agreement_depth'] or policy.get('model') != source['model'] or policy.get('model_revision') != source['model_revision']):
        p.error('policy must be frozen with matching depths')
    if policy and policy.get('benchmark', source['dataset']) != source['dataset']:
        p.error('policy was tuned for another benchmark')
    if source['phase'] == 'heldout' and policy and sha(a.policy) not in (source['input_sha256'].get('policy') or []):
        p.error('held-out scores were produced with a different policy')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    decisions = a.output.with_suffix('.decisions.jsonl')
    if decisions.exists():
        p.error('decision output exists')
    query_count = 0
    reranked = 0
    with a.output.open('x') as out, decisions.open('x') as trace:
        for row in records(a.scores):
            start = time.perf_counter()
            run_rerank = should_rerank(row, a.mode, policy)
            ranking = order(row, run_rerank)
            elapsed = (time.perf_counter()-start)*1000
            for rank, cid in enumerate(ranking, 1):
                out.write(json.dumps({'query_id':row['query_id'],'chunk_id':cid,'rank':rank,'score':1/rank,'latency_ms':elapsed})+'\n')
            trace.write(json.dumps({'query_id':row['query_id'],'reranked':run_rerank,'agreement':row['agreement'],'gap':row['gap'],'candidate_count':len(row['cross_scores']),'cached_cross_encoder_ms':row['rerank_ms'],'offline_policy_ms':elapsed})+'\n')
            query_count += 1
            reranked += run_rerank
    manifest = {'retriever':a.mode+'-rerank','dataset':source['dataset'],'split':source['split'],'corpus_sha256':source['input_sha256']['corpus.jsonl'],'input_sha256':{'queries.jsonl':source['input_sha256']['queries.jsonl'],'cached_scores':sha(a.scores),'policy':sha(a.policy) if a.policy else None},'output_sha256':{a.output.name:sha(a.output),decisions.name:sha(decisions)},'model':source['model'],'model_revision':source['model_revision'],'candidate_depth':source['candidate_depth'],'rerank_rate':reranked/query_count,'counts':{'queries':query_count,'reranked':reranked},'score_semantics':'1/rank; raw cross scores in cached score file','latency_scope':'offline policy/sorting only; cross scores precomputed; not online or end-to-end latency'}
    a.output.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))

if __name__ == '__main__':
    main()
