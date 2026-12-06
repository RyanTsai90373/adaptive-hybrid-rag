"""Tune a two-signal gate on train only; freeze before held-out evaluation."""
import argparse
import json
from pathlib import Path
from apply_rerank import order
from evaluate_retrieval import read, score
from rerank_candidates import sha

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scores', type=Path, action='append', required=True)
    p.add_argument('--processed-dir', type=Path, action='append', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--max-rerank-rate', type=float, default=0.8)
    a = p.parse_args()
    if len(a.scores) != len(a.processed_dir) or not 0 <= a.max_rerank_rate <= 1 or a.output.exists():
        p.error('need matching inputs, rate in [0,1], and fresh output')
    datasets, gaps, hashes = [], [], {}
    for path, root in zip(a.scores, a.processed_dir):
        meta = json.loads(path.with_suffix('.manifest.json').read_text())
        prepared = json.loads((root/'manifest.json').read_text())
        if meta['split'] != 'train' or prepared['split'] != 'train' or meta['phase'] != 'development' or meta['output_sha256'][path.name] != sha(path) or meta['input_sha256']['corpus.jsonl'] != sha(root/'corpus.jsonl') or meta['input_sha256']['queries.jsonl'] != sha(root/'queries.jsonl'):
            p.error('only matching, checksum-verified train scores allowed')
        from collections import defaultdict
        if prepared['dataset'] == 'qasper':
            evidence = json.loads((root/'evidence_manifest.json').read_text())
            if evidence['output_sha256']['gold.jsonl'] != sha(root/'gold.jsonl'):
                p.error('QASPER gold checksum mismatch')
            gold = {r['query_id']:set(r['paragraph_ids']) for r in read(root/'gold.jsonl') if r['all_evidence_mapped'] and r['paragraph_ids']}
            unit = 'paragraph_id'
        elif prepared['dataset'] == 'scifact':
            if prepared['output_sha256']['qrels.jsonl'] != sha(root/'qrels.jsonl'):
                p.error('SciFact qrels checksum mismatch')
            gold = defaultdict(set)
            for r in read(root/'qrels.jsonl'):
                if r['score'] > 0: gold[r['query_id']].add(r['doc_id'])
            unit = 'doc_id'
        else:
            p.error('unsupported dataset')
        mapping = {r['chunk_id']:r[unit] for r in read(root/'corpus.jsonl')}
        samples = []
        for row in read(path):
            q = row['query_id']
            if q not in gold: continue
            def recall(ids):
                unique = list(dict.fromkeys(mapping[c] for c in ids))
                return score(unique, gold[q], 10)['recall']
            samples.append((row['agreement'], row['gap'], recall(order(row,False)), recall(order(row,True))))
            gaps.append(row['gap'])
        if not samples: p.error('no eligible training questions')
        datasets.append((prepared['dataset'], samples, meta))
        hashes[str(path)] = sha(path)
    if len({(m['candidate_depth'],m['agreement_depth'],m['model'],m['model_revision']) for _,_,m in datasets}) != 1 or not datasets[0][2]['model_revision']:
        p.error('candidate depths and model differ')
    gaps.sort()
    quantiles = sorted(set([0.0]+[gaps[int((len(gaps)-1)*x)] for x in (.1,.25,.5,.75,.9)]))
    options = []
    for agreement in (0.0, .1, .2, .3, .4, .5):
        for gap in quantiles:
            stats = []
            for name, rows, _ in datasets:
                reranked = sum(ag < agreement or g < gap for ag,g,_,_ in rows)
                value = sum(rer if ag < agreement or g < gap else base for ag,g,base,rer in rows)/len(rows)
                stats.append({'dataset':name,'queries':len(rows),'recall_at_10':value,'rerank_rate':reranked/len(rows)})
            if all(s['rerank_rate'] <= a.max_rerank_rate for s in stats):
                options.append((sum(s['recall_at_10'] for s in stats)/len(stats), -sum(s['rerank_rate'] for s in stats)/len(stats), agreement, gap, stats))
    if not options: p.error('no feasible policy')
    best = max(options, key=lambda x:(x[0],x[1],-x[2],-x[3]))
    meta = datasets[0][2]
    result = {'status':'frozen','tuning_split':'train only','objective':'equal benchmark macro-average recall@10 with per-benchmark eligible-query rerank rate cap; evaluated on the tuning data, not cross-validated','agreement_threshold':best[2],'gap_threshold':best[3],'max_rerank_rate':a.max_rerank_rate,'candidate_depth':meta['candidate_depth'],'agreement_depth':meta['agreement_depth'],'model':meta['model'],'model_revision':meta['model_revision'],'training_results':best[4],'input_score_sha256':hashes,'sweep_count':len(options),'limitations':['in-sample threshold selection; no independent validation','cached cross-encoder scores do not measure adaptive online latency','thresholds are selected without held-out labels']}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as f: json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps(result,indent=2))

if __name__ == '__main__': main()
