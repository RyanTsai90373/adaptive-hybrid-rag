"""Independently check always/adaptive reranking runs against RRF and cached scores.

Checks, for every query:
  1. the RRF prefix stored in the score file equals the RRF run (same pool);
  2. always-rerank = RRF pool sorted by cross-encoder score (ties by RRF rank) + RRF tail;
  3. adaptive = always-rerank when the logged decision is True, else exactly RRF;
  4. each logged decision equals the frozen gate applied to the logged signals;
  5. boundary policies: a rerank-all gate reproduces always-rerank and a skip-all
     gate reproduces RRF;
  6. optionally, a live adaptive run has identical rankings and decisions.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from apply_rerank import order, should_rerank
from rerank_candidates import records, sha


def rankings(path):
    out = defaultdict(list)
    for r in records(path):
        out[r['query_id']].append((r['rank'], r['chunk_id']))
    return {q: [c for _, c in sorted(rows)] for q, rows in out.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scores', type=Path, required=True)
    p.add_argument('--rrf', type=Path, required=True)
    p.add_argument('--always', type=Path, required=True)
    p.add_argument('--adaptive', type=Path, required=True)
    p.add_argument('--policy', type=Path, required=True)
    p.add_argument('--live', type=Path, help='Optional live adaptive run')
    a = p.parse_args()
    for run in [a.always, a.adaptive] + ([a.live] if a.live else []):
        meta = json.loads(run.with_suffix('.manifest.json').read_text())
        if meta['output_sha256'][run.name] != sha(run):
            sys.exit(f'checksum mismatch: {run}')
    policy = json.loads(a.policy.read_text())
    rows = {r['query_id']: r for r in records(a.scores)}
    rrf, always, adaptive = rankings(a.rrf), rankings(a.always), rankings(a.adaptive)
    decisions = {r['query_id']: r['reranked'] for r in records(a.adaptive.with_suffix('.decisions.jsonl'))}
    if not (set(rows) == set(rrf) == set(always) == set(adaptive) == set(decisions)):
        sys.exit('query coverage differs')
    rerank_all = {'agreement_threshold': 2.0, 'gap_threshold': 0.0}
    skip_all = {'agreement_threshold': 0.0, 'gap_threshold': 0.0}
    errors = defaultdict(int)
    for q, row in rows.items():
        if row['chunk_ids'] != rrf[q]:
            errors['score file order != RRF run'] += 1
        depth = len(row['cross_scores'])
        pool = sorted(zip(row['cross_scores'], range(depth), row['chunk_ids'][:depth]),
                      key=lambda t: (-t[0], t[1]))
        expected_always = [c for _, _, c in pool] + row['chunk_ids'][depth:]
        if always[q] != expected_always:
            errors['always != sorted pool + RRF tail'] += 1
        if order(row, should_rerank(row, 'adaptive', rerank_all), ) != always[q]:
            errors['rerank-all gate != always'] += 1
        if order(row, should_rerank(row, 'adaptive', skip_all)) != rrf[q]:
            errors['skip-all gate != RRF'] += 1
        if decisions[q] != should_rerank(row, 'adaptive', policy):
            errors['logged decision != frozen gate'] += 1
        if adaptive[q] != (always[q] if decisions[q] else rrf[q]):
            errors['adaptive != always/RRF per decision'] += 1
        if set(always[q][:len(row['cross_scores'])]) != set(rrf[q][:len(row['cross_scores'])]):
            errors['reranked pool differs from RRF pool'] += 1
    report = {'queries': len(rows), 'reranked': sum(decisions.values()),
              'rerank_rate': sum(decisions.values()) / len(rows), 'errors': dict(errors)}
    if a.live:
        live = rankings(a.live)
        live_decisions = {r['query_id']: r['reranked'] for r in records(a.live.with_suffix('.decisions.jsonl'))}
        report['live_ranking_mismatches'] = sum(live.get(q) != adaptive[q] for q in rows)
        report['live_decision_mismatches'] = sum(live_decisions.get(q) != decisions[q] for q in rows)
    print(json.dumps(report, indent=2))
    if errors or report.get('live_ranking_mismatches') or report.get('live_decision_mismatches'):
        sys.exit(1)


if __name__ == '__main__':
    main()
