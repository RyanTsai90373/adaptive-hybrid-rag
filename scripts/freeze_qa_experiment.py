"""Bind the five QA input manifests and local Qwen model into one immutable config."""
import argparse
import hashlib
import json
from pathlib import Path
from generate_answers import (load_packets, OllamaClient, inspect_model, MODEL,
                              PROMPT_PATH, PROMPT_VERSION, RAW_TEMPLATE, SCHEMA)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,nargs=5,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--ollama-url',default='http://127.0.0.1:11435')
    p.add_argument('--num-ctx',type=int,default=8192)
    p.add_argument('--num-predict',type=int,default=256)
    p.add_argument('--timeout',type=float,default=180)
    a=p.parse_args()
    if a.output.exists() or not 0<a.num_predict<a.num_ctx or a.timeout<=0: p.error('fresh output and valid context, output reserve, timeout required')
    metas=[load_packets(x)[1] for x in a.inputs]
    expected={'bm25','dense','rrf','always','adaptive'}
    if {m['system_id'] for m in metas}!=expected or any(m['run_provenance']['status']!='verified' for m in metas): p.error('require five distinct verified systems')
    first=metas[0]
    for m in metas:
        for key in ('dataset','split','workload_id','query_ids','settings'):
            if m[key]!=first[key]: p.error(f'inconsistent {key}')
        for key in ('corpus.jsonl','queries.jsonl','workload'):
            if m['input_sha256'][key]!=first['input_sha256'][key]: p.error(f'inconsistent {key}')
    if first['dataset']!='qasper' or first['split']!='dev': p.error('expected QASPER dev')
    model=inspect_model(OllamaClient(a.ollama_url,a.timeout),a.num_ctx)
    settings={'model':MODEL,'temperature':0,'seed':0,'num_ctx':a.num_ctx,'num_predict':a.num_predict,'think':False,'raw':True,'truncate':False,'shift':False,'timeout_seconds':a.timeout,'prompt_version':PROMPT_VERSION,'prompt_sha256':hashlib.sha256(PROMPT_PATH.read_bytes()).hexdigest(),'raw_template_sha256':hashlib.sha256(RAW_TEMPLATE.encode()).hexdigest(),'response_schema':SCHEMA,'request_attempts':1}
    result={'dataset':first['dataset'],'split':first['split'],'workload_id':first['workload_id'],'selection_settings':first['settings'],'generation_settings':settings,'input_sha256':{k:first['input_sha256'][k] for k in ('corpus.jsonl','queries.jsonl','workload')},'run_sha256_by_system':{m['system_id']:m['input_sha256']['ranked_run'] for m in metas},'model_digest':model['digest'],'limitations':['30-question sample; only answerable fully mapped questions','configuration fixed after retrieval rankings were produced; not a prospective team-wide freeze','no held-out QA results consulted']}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f: json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps({'output':str(a.output),'model_digest':model['digest'],'systems':sorted(expected)},indent=2))

if __name__=='__main__': main()
