"""Evaluate QASPER generated answers with token F1; report failures explicitly."""
import argparse
import collections
import json
import re
import string
from pathlib import Path
from evaluate_retrieval import read, sha

def normalize(s):
    s = s.lower()
    s = re.sub(r'\[c\d+\]', ' ', s)
    s = ''.join(c for c in s if c not in string.punctuation)
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    return s.split()

def token_f1(answer, reference):
    a, b = normalize(answer), normalize(reference)
    if not a or not b:
        return float(a == b)
    overlap = sum((collections.Counter(a) & collections.Counter(b)).values())
    return 0.0 if not overlap else 2*overlap/(len(a)+len(b))

def references(record):
    if record['answerability'] != 'answerable':
        return []
    refs = []
    for ann in record['annotations']:
        answer = ann['answer']
        if answer.get('unanswerable'):
            continue
        if answer.get('yes_no') is not None:
            refs.append('yes' if answer['yes_no'] else 'no')
        elif answer.get('extractive_spans'):
            refs.append(' '.join(answer['extractive_spans']))
        elif answer.get('free_form_answer'):
            refs.append(answer['free_form_answer'])
    return [r for r in refs if r.strip()]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--processed-dir',type=Path,required=True)
    p.add_argument('--answers',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    if a.output.exists(): p.error('output exists')
    manifest = json.loads((a.processed_dir/'manifest.json').read_text())
    if manifest['dataset'] != 'qasper': p.error('SciFact qrels do not provide answer texts')
    gold_path = a.processed_dir/'gold.jsonl'
    evidence = json.loads((a.processed_dir/'evidence_manifest.json').read_text())
    if evidence['output_sha256']['gold.jsonl'] != sha(gold_path): p.error('gold checksum mismatch')
    run_meta = json.loads(a.answers.with_suffix('.manifest.json').read_text())
    if run_meta.get('complete') is not True or run_meta.get('dataset') != 'qasper' or run_meta.get('split') != manifest['split'] or run_meta['output_sha256'][a.answers.name] != sha(a.answers): p.error('incomplete, wrong split or answer checksum mismatch')
    if run_meta['source_inputs']['corpus.jsonl'] != sha(a.processed_dir/'corpus.jsonl') or run_meta['source_inputs']['queries.jsonl'] != sha(a.processed_dir/'queries.jsonl'): p.error('answer corpus/query provenance mismatch')
    gold = {r['query_id']:r for r in read(gold_path)}
    answers = read(a.answers)
    ids = [r['query_id'] for r in answers]
    if len(ids) != len(set(ids)) or not set(ids).issubset(gold) or ids != run_meta['query_ids']: p.error('missing, duplicate, unknown or reordered workload IDs')
    scored, failed, excluded = [], [], []
    for row in answers:
        q = row['query_id']; refs = references(gold[q])
        if not refs:
            excluded.append(q); continue
        if row.get('status') != 'ok' or not isinstance(row.get('answer'), str):
            failed.append(q); continue
        value = max(token_f1(row['answer'], ref) for ref in refs)
        scored.append({'query_id':q,'f1':value})
    denominator = len(scored)+len(failed)
    result = {'dataset':'qasper','split':manifest['split'],'answer_file_sha256':sha(a.answers),'gold_sha256':sha(gold_path),'workload_count':len(answers),'eligible':denominator,'successfully_scored':len(scored),'failed_or_abstained':len(failed),'excluded':len(excluded),'mean_f1_successes':sum(r['f1'] for r in scored)/len(scored) if scored else None,'mean_f1_failures_as_zero':sum(r['f1'] for r in scored)/denominator if denominator else None,'failed_query_ids':failed,'excluded_query_ids':excluded,'per_query':scored,'policy':'answerable annotations only; yes/no retained including false; join extractive spans; maximum token F1 across references; failures and abstentions count zero in overall metric; non-answerable/disagreement excluded; citation markers, punctuation and articles normalized'}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f: json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('per_query','failed_query_ids','excluded_query_ids')},indent=2))

if __name__ == '__main__': main()
