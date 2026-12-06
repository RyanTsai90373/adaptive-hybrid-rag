"""Summarize measured all-query cross-encoder costs and cached-policy estimates."""
import argparse
import json
import math
from pathlib import Path
from rerank_candidates import records, sha

def stats(values):
    if not values: return {'count': 0, 'mean_ms': None, 'p50_ms': None, 'p95_ms': None}
    data = sorted(values)
    return {'count':len(data),'mean_ms':sum(data)/len(data),'p50_ms':data[math.ceil(.5*len(data))-1], 'p95_ms':data[math.ceil(.95*len(data))-1]}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scores', type=Path, required=True)
    p.add_argument('--policy', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists(): p.error('output exists')
    meta = json.loads(a.scores.with_suffix('.manifest.json').read_text())
    policy = json.loads(a.policy.read_text())
    if sha(a.scores) != meta['output_sha256'][a.scores.name] or policy.get('status') != 'frozen' or policy['model'] != meta['model'] or policy['model_revision'] != meta['model_revision'] or policy['candidate_depth'] != meta['candidate_depth'] or policy['agreement_depth'] != meta['agreement_depth']:
        p.error('scores/policy mismatch')
    rows = list(records(a.scores))
    if len(rows) != meta['queries'] or len({r['query_id'] for r in rows}) != len(rows): p.error('missing or duplicate queries')
    times = [r['rerank_ms'] for r in rows]
    if not times or any(not isinstance(t,(int,float)) or not math.isfinite(t) or t < 0 for t in times): p.error('invalid timing')
    selected = [r for r in rows if r['agreement'] < policy['agreement_threshold'] or r['gap'] < policy['gap_threshold']]
    costs = [r['rerank_ms'] if r['agreement'] < policy['agreement_threshold'] or r['gap'] < policy['gap_threshold'] else 0.0 for r in rows]
    result = {'dataset':meta['dataset'],'split':meta['split'],'queries':len(rows),'reranked':len(selected),'rerank_rate':len(selected)/len(rows),'always_measured_cross_encoder':stats(times),'adaptive_estimated_cross_encoder':stats(costs),'scores_sha256':sha(a.scores),'policy_sha256':sha(a.policy),'limitations':['All-query cross-encoder timings were measured offline; adaptive costs use those cached timings, not a live conditional run.','Excludes retrieval, fusion, policy decisions, model loading and end-to-end runtime.','Single run with no explicit model warm-up; shared machine load can vary.']}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f: json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps(result,indent=2))

if __name__ == '__main__': main()
