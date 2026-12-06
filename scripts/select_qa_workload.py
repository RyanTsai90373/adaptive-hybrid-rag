"""Select a reproducible QASPER QA workload without reading retrieval outputs."""
import argparse
import hashlib
import json
from pathlib import Path
from evaluate_qa import references
from evaluate_retrieval import read, sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--processed-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--count',type=int,default=30)
    p.add_argument('--seed',default='cs6400-qa-v1')
    a=p.parse_args()
    meta = a.output.with_suffix('.manifest.json')
    if a.output.exists() or meta.exists() or a.count < 1: p.error('fresh output and positive count required')
    m=json.loads((a.processed_dir/'manifest.json').read_text())
    e=json.loads((a.processed_dir/'evidence_manifest.json').read_text())
    if m['dataset']!='qasper': p.error('QASPER only')
    for name in ('queries.jsonl','gold.jsonl'):
        if sha(a.processed_dir/name) != e['output_sha256'][name]: p.error(f'{name} checksum mismatch')
    queries={r['query_id'] for r in read(a.processed_dir/'queries.jsonl')}
    gold=read(a.processed_dir/'gold.jsonl')
    eligible=[r['query_id'] for r in gold if r['query_id'] in queries and r['all_evidence_mapped'] and references(r)]
    if len(set(eligible)) != len(eligible) or len(eligible) < a.count: p.error('duplicate IDs or insufficient eligible queries')
    eligible.sort(key=lambda q:hashlib.sha256((a.seed+':'+q).encode()).hexdigest())
    chosen=eligible[:a.count]
    payload={'workload_id':f"qasper-{m['split']}-qa-{a.seed}-{a.count}", 'dataset':'qasper','split':m['split'],'query_ids':chosen}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f: json.dump(payload,f,indent=2); f.write('\n')
    info={'selection':'sort SHA-256(seed:query_id), take first count','seed':a.seed,'eligible_rule':'all_evidence_mapped and at least one answerable reference','eligible_count':len(eligible),'selected_count':len(chosen),'dataset':'qasper','split':m['split'],'gold_sha256':sha(a.processed_dir/'gold.jsonl'),'queries_sha256':sha(a.processed_dir/'queries.jsonl'),'output_sha256':{a.output.name:sha(a.output)},'limitations':['small exploratory QA sample; uncertainty may be large','non-answerable and incompletely mapped questions excluded','selection reads annotation eligibility but no retrieval results']}
    with meta.open('x') as f: json.dump(info,f,indent=2); f.write('\n')
    print(json.dumps(info,indent=2))

if __name__=='__main__': main()
