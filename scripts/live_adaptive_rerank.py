"""Measure conditional reranking on prepared candidates; excludes retrieval/fusion."""
import argparse
import json
import math
import time
from pathlib import Path
from apply_rerank import order, should_rerank
from rerank_candidates import records, sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--processed-dir',type=Path,required=True)
    p.add_argument('--scores',type=Path,required=True)
    p.add_argument('--policy',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='mps')
    p.add_argument('--batch-size',type=int,default=4)
    a=p.parse_args()
    manifest_path=a.output.with_suffix('.manifest.json')
    decision_path=a.output.with_suffix('.decisions.jsonl')
    if any(p.exists() for p in (a.output,manifest_path,decision_path)) or a.batch_size < 1: p.error('fresh outputs and positive batch size required')
    meta=json.loads(a.scores.with_suffix('.manifest.json').read_text())
    policy=json.loads(a.policy.read_text())
    data=json.loads((a.processed_dir/'manifest.json').read_text())
    if meta['phase']!='heldout' or meta['dataset']!=data['dataset'] or meta['split']!=data['split'] or policy.get('status')!='frozen' or sha(a.policy) not in (meta['input_sha256'].get('policy') or []) or policy.get('benchmark',data['dataset'])!=data['dataset'] or meta['output_sha256'][a.scores.name]!=sha(a.scores) or meta['input_sha256']['corpus.jsonl']!=sha(a.processed_dir/'corpus.jsonl') or meta['input_sha256']['queries.jsonl']!=sha(a.processed_dir/'queries.jsonl'):
        p.error('input provenance or held-out policy mismatch')
    corpus={r['chunk_id']:r['text'] for r in records(a.processed_dir/'corpus.jsonl')}
    queries={r['query_id']:r['text'] for r in records(a.processed_dir/'queries.jsonl')}
    scores=list(records(a.scores))
    if {r['query_id'] for r in scores} != set(queries) or len(scores)!=len(queries): p.error('query coverage mismatch')
    from sentence_transformers import CrossEncoder
    model=CrossEncoder(meta['model'],revision=meta['model_revision'],device=a.device,max_length=meta['max_length'])
    model.predict([('warm up','warm up')],batch_size=1,show_progress_bar=False)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    counts={'queries':0,'reranked':0,'model_calls':0,'pairs':0}
    with a.output.open('x') as out, decision_path.open('x') as trace:
        for row in scores:
            start=time.perf_counter()
            selected=should_rerank(row,'adaptive',policy)
            predict_ms=0.0
            if selected:
                pairs=[(queries[row['query_id']],corpus[c]) for c in row['chunk_ids'][:meta['candidate_depth']]]
                tick=time.perf_counter()
                vals=[float(x) for x in model.predict(pairs,batch_size=a.batch_size,show_progress_bar=False,convert_to_numpy=True)]
                predict_ms=(time.perf_counter()-tick)*1000
                if len(vals)!=len(pairs) or not all(math.isfinite(x) for x in vals): raise ValueError('invalid live cross scores')
                ranking=order({**row,'cross_scores':vals},True)
                counts['reranked']+=1; counts['model_calls']+=1; counts['pairs']+=len(pairs)
            else:
                ranking=row['chunk_ids']
            elapsed=(time.perf_counter()-start)*1000
            for rank,cid in enumerate(ranking,1):
                out.write(json.dumps({'query_id':row['query_id'],'chunk_id':cid,'rank':rank,'score':1/rank,'latency_ms':elapsed})+'\n')
            trace.write(json.dumps({'query_id':row['query_id'],'reranked':selected,'agreement':row['agreement'],'gap':row['gap'],'cross_encoder_ms':predict_ms,'stage_latency_ms':elapsed,'candidate_count':min(len(row['chunk_ids']),meta['candidate_depth'])})+'\n')
            counts['queries']+=1
            if counts['queries']%100==0: print(f"live adaptive {counts['queries']}/{len(scores)}",flush=True)
    result={'retriever':'adaptive-live','dataset':data['dataset'],'split':data['split'],'model':meta['model'],'model_revision':meta['model_revision'],'device':a.device,'batch_size':a.batch_size,'corpus_sha256':meta['input_sha256']['corpus.jsonl'],'input_sha256':{'queries.jsonl':meta['input_sha256']['queries.jsonl'],'cached_features':sha(a.scores),'policy':sha(a.policy)},'output_sha256':{a.output.name:sha(a.output),decision_path.name:sha(decision_path)},'counts':counts,'rerank_rate':counts['reranked']/counts['queries'],'score_semantics':'1/rank','latency_scope':'live conditional policy, pair construction, cross-encoder and sorting; excludes retrieval, fusion, model loading, warm-up and output writing','warmup':'one trivial pair; measurements begin afterward'}
    manifest_path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
