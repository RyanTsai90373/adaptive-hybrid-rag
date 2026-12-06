"""Summarize end-to-end cited QA for the five systems (QASPER dev workload).

Inputs (per system, in --qa-dir): <system>-answers.jsonl (+ manifest) from
generate_answers.py and <system>-qa-score.json from evaluate_qa.py.
Outputs (in --output):
  qa-summary.json   answer F1, answer statuses, citation/provenance checks,
                    LLM cost, paired bootstrap CIs
  qa-examples.md    representative answers with their cited chunks/documents
  qa-per-query.jsonl.gz  compact per-query records (answer, citations, F1)
Gold paragraphs are used only here, after generation, to check whether the
cited passages contain annotated evidence (a provenance check, not entailment).
"""
import argparse
import gzip
import json
import math
import random
from pathlib import Path

from evaluate_qa import references, token_f1
from evaluate_retrieval import read, sha

SYSTEMS = ['bm25', 'dense', 'rrf', 'always', 'adaptive']
NAMES = {'bm25': 'BM25', 'dense': 'Dense', 'rrf': 'RRF', 'always': 'Always-rerank', 'adaptive': 'Adaptive'}


def stats(values):
    data = sorted(values)
    if not data:
        return None
    rank = lambda f: data[max(math.ceil(f * len(data)) - 1, 0)]
    return {'count': len(data), 'mean': sum(data) / len(data), 'p50': rank(0.5), 'p95': rank(0.95)}


def bootstrap(diffs, draws=10000, seed=0):
    rng, n = random.Random(seed), len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    lo, hi = means[int(0.025 * draws)], means[int(0.975 * draws) - 1]
    return {'mean_diff': sum(diffs) / n, 'ci95': [lo, hi], 'excludes_zero': lo > 0 or hi < 0}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--qa-dir', type=Path, required=True)
    p.add_argument('--processed-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    gold = {r['query_id']: r for r in read(a.processed_dir / 'gold.jsonl')}
    questions = {r['query_id']: r['text'] for r in read(a.processed_dir / 'queries.jsonl')}
    per_system, f1 = {}, {}
    rows_by_system = {}
    for s in SYSTEMS:
        answers_path = a.qa_dir / f'{s}-answers.jsonl'
        meta = json.loads(answers_path.with_suffix('.manifest.json').read_text())
        if meta['output_sha256'][answers_path.name] != sha(answers_path):
            raise ValueError(f'{s}: answer checksum mismatch')
        score = json.loads((a.qa_dir / f'{s}-qa-score.json').read_text())
        if score['answer_file_sha256'] != sha(answers_path):
            raise ValueError(f'{s}: score computed from a different answer file')
        rows = read(answers_path)
        rows_by_system[s] = {r['query_id']: r for r in rows}
        scored = {x['query_id']: x['f1'] for x in score['per_query']}
        f1[s] = {r['query_id']: scored.get(r['query_id'], 0.0) for r in rows
                 if r['query_id'] not in score['excluded_query_ids']}
        ok = [r for r in rows if r['status'] == 'ok']
        gold_paras = lambda q: set(gold[q]['paragraph_ids'])
        in_context = [r for r in rows if gold_paras(r['query_id']) & {c.get('paragraph_id') for c in r['supplied_context']}]
        cited_gold = [r for r in ok if gold_paras(r['query_id']) & {c.get('paragraph_id') for c in r['supplied_context']
                                                                    if c['chunk_id'] in r['supporting_chunk_ids']}]
        in_ids = {r['query_id'] for r in in_context}
        f1_in = [f1[s][q] for q in f1[s] if q in in_ids]
        f1_out = [f1[s][q] for q in f1[s] if q not in in_ids]
        sent = [r for r in rows if r.get('request_sent')]
        metrics = [r.get('server_metrics', {}) for r in sent]
        per_system[s] = {
            'answers_file_sha256': sha(answers_path), 'model_digest': (meta.get('model_identity') or {}).get('digest'),
            'workload_count': score['workload_count'], 'scored_denominator': score['eligible'],
            'answer_f1_failures_as_zero': score['mean_f1_failures_as_zero'],
            'answer_f1_answered_only': score['mean_f1_successes'],
            'status_counts': meta['counts']['status'],
            'gold_evidence_in_supplied_context': len(in_context) / len(rows),
            'f1_by_gold_in_context': {'present': {'n': len(f1_in), 'mean_f1': sum(f1_in) / len(f1_in) if f1_in else None},
                                      'absent': {'n': len(f1_out), 'mean_f1': sum(f1_out) / len(f1_out) if f1_out else None}},
            'abstentions': sum(r['status'] == 'insufficient_evidence' for r in rows),
            'answered_with_citation_to_gold_paragraph': len(cited_gold) / len(ok) if ok else None,
            'mean_citations_per_answer': sum(len(r['citations']) for r in ok) / len(ok) if ok else None,
            'citation_ids_resolve_to_supplied_context': all(r['citation_validation']['valid'] for r in ok),
            'llm_cost': {
                'prompt_tokens': stats([m['prompt_eval_count'] for m in metrics if 'prompt_eval_count' in m]),
                'output_tokens': stats([m['eval_count'] for m in metrics if 'eval_count' in m]),
                'request_latency_ms': stats([r['request_latency_ms'] for r in sent if r['request_latency_ms'] is not None]),
            },
        }
    common = set.intersection(*(set(v) for v in f1.values()))
    comparisons = {}
    for x, y in [('rrf', 'bm25'), ('rrf', 'dense'), ('always', 'rrf'), ('adaptive', 'rrf'), ('adaptive', 'always')]:
        comparisons[f'{x} - {y}'] = bootstrap([f1[x][q] - f1[y][q] for q in sorted(common)])
    a.output.mkdir(parents=True, exist_ok=True)
    summary = {'dataset': 'qasper', 'split': 'dev', 'questions_scored': len(common),
               'metric': 'max token F1 over answerable references; failures and abstentions count 0 (evaluate_qa.py)',
               'model': 'qwen3:8b via Ollama, temperature 0, seed 0, non-thinking, cited_qa_v1 prompt',
               'context': 'top-10 ranked chunks per system, 16,000-character budget',
               'systems': per_system, 'paired_bootstrap_f1': comparisons}
    (a.output / 'qa-summary.json').write_text(json.dumps(summary, indent=2) + '\n')

    with gzip.open(a.output / 'qa-per-query.jsonl.gz', 'wt') as f:
        for q in sorted(common):
            f.write(json.dumps({'query_id': q, **{s: {'f1': f1[s][q], 'status': rows_by_system[s][q]['status'],
                                                      'answer': rows_by_system[s][q]['answer'],
                                                      'supporting_chunk_ids': rows_by_system[s][q]['supporting_chunk_ids'],
                                                      'supporting_doc_ids': rows_by_system[s][q]['supporting_doc_ids']}
                                                  for s in SYSTEMS}}) + '\n')

    # Representative examples: adaptive succeeds where RRF does not; adaptive fails; best agreement.
    def describe(q, s):
        r = rows_by_system[s][q]
        lines = [f"**{NAMES[s]}** (F1 {f1[s][q]:.2f}, status `{r['status']}`): {r['answer']}"]
        for c in r['supplied_context']:
            if c['chunk_id'] in r['supporting_chunk_ids']:
                is_gold = c.get('paragraph_id') in set(gold[q]['paragraph_ids'])
                lines.append(f"  - [{c['citation_id']}] `{c['chunk_id']}` — {c.get('title', '')}, section "
                             f"\"{c.get('section_name', '')}\"{' (gold evidence paragraph)' if is_gold else ''}: "
                             f"\"{c['text'][:220]}…\"")
        return lines
    picks = []
    better = sorted(common, key=lambda q: -(f1['adaptive'][q] - f1['rrf'][q]))
    if better and f1['adaptive'][better[0]] > f1['rrf'][better[0]]:
        picks.append(('Adaptive reranking recovers the answer RRF missed', better[0], ['rrf', 'adaptive']))
    good = [q for q in sorted(common) if f1['adaptive'][q] >= 0.6 and q not in [x[1] for x in picks]]
    if good:
        picks.append(('Correct, cited answer', good[0], ['adaptive']))
    bad = [q for q in sorted(common) if rows_by_system['adaptive'][q]['status'] == 'ok' and f1['adaptive'][q] < 0.2]
    if bad:
        picks.append(('Incorrect answer despite citations', bad[0], ['adaptive']))
    abst = [q for q in sorted(common) if rows_by_system['adaptive'][q]['status'] == 'insufficient_evidence']
    if abst:
        picks.append(('Abstention when evidence was not retrieved', abst[0], ['adaptive']))
    md = ['# Representative cited answers (QASPER dev, qwen3:8b)', '',
          'Generated from `results/member3-qa-v1/qa-per-query.jsonl.gz` and the answer files; '
          'citations resolve to the listed chunks and source papers.', '']
    for title, q, systems in picks:
        md += [f'## {title}', '', f"**Question** (`{q}`): {questions[q]}", '',
               f"**Reference answers:** {' | '.join(references(gold[q]))}", '']
        for s in systems:
            md += describe(q, s) + ['']
    (a.output / 'qa-examples.md').write_text('\n'.join(md) + '\n')
    for s, v in per_system.items():
        print(f"{s:9s} F1 {v['answer_f1_failures_as_zero']:.3f} answered-only {v['answer_f1_answered_only'] or 0:.3f} "
              f"status {v['status_counts']} gold-in-ctx {v['gold_evidence_in_supplied_context']:.2f} "
              f"cites-gold {v['answered_with_citation_to_gold_paragraph'] or 0:.2f}")
    for k, v in comparisons.items():
        print(k, round(v['mean_diff'], 4), [round(x, 4) for x in v['ci95']], '*' if v['excludes_zero'] else '')


if __name__ == '__main__':
    main()
