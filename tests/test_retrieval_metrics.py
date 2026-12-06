import sys
import unittest
import json
import hashlib
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from evaluate_retrieval import score, evaluate

class RetrievalMetricsTest(unittest.TestCase):
    def test_known_ranking(self):
        result = score(['x', 'a', 'b'], {'a', 'b'}, 2)
        self.assertEqual(result['recall'], .5)
        self.assertEqual(result['hit'], 1)
        self.assertEqual(result['rr'], .5)
        self.assertAlmostEqual(result['ndcg'], (1 / __import__('math').log2(3)) / (1 + 1 / __import__('math').log2(3)))
    def test_no_hits(self):
        self.assertEqual(score(['x'], {'a'}, 10)['recall'], 0)

    def test_scifact_document_deduplication_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def write(name, rows):
                path = root / name
                path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
                return path
            corpus = write('corpus.jsonl', [{'chunk_id':'a1','doc_id':'a'}, {'chunk_id':'a2','doc_id':'a'}, {'chunk_id':'b1','doc_id':'b'}])
            queries = write('queries.jsonl', [{'query_id':'q'}])
            qrels = write('qrels.jsonl', [{'query_id':'q','doc_id':'b','score':1}])
            digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
            (root/'manifest.json').write_text(json.dumps({'dataset':'scifact','split':'train','output_sha256':{p.name:digest(p) for p in (corpus,queries,qrels)}}))
            run = write('run.jsonl', [{'query_id':'q','chunk_id':c,'rank':i,'score':1.0} for i,c in enumerate(('a1','a2','b1'),1)])
            run.with_suffix('.manifest.json').write_text(json.dumps({'corpus_sha256':digest(corpus),'input_sha256':{'queries.jsonl':digest(queries)},'output_sha256':{run.name:digest(run)}}))
            result = evaluate(root,run)
            self.assertEqual(result['metrics']['recall@1'],0)
            self.assertEqual(result['metrics']['mrr@10'],.5)
            qrels.write_text('corrupted\n')
            with self.assertRaisesRegex(ValueError, 'provenance'):
                evaluate(root,run)
