import sys
import unittest
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from evaluate_qa import token_f1, references

class QATest(unittest.TestCase):
    def test_token_overlap(self):
        self.assertAlmostEqual(token_f1('the red car','red bike'), .5)
        self.assertEqual(token_f1('red car [C1]','red car'), 1.0)
    def test_false_is_no(self):
        record = {'answerability':'answerable','annotations':[{'answer':{'unanswerable':False,'yes_no':False}}]}
        self.assertEqual(references(record), ['no'])
    def test_disagreement_excluded(self):
        self.assertEqual(references({'answerability':'disagreement','annotations':[]}), [])
    def test_failures_count_as_zero_and_sources_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def write(name, rows):
                path = root / name
                path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
                return path
            sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
            corpus = write('corpus.jsonl', [{'chunk_id':'c'}])
            queries = write('queries.jsonl', [{'query_id':'a'},{'query_id':'b'}])
            def gold(q):
                return {'query_id':q,'answerability':'answerable','annotations':[{'answer':{'unanswerable':False,'yes_no':False}}]}
            gp = write('gold.jsonl',[gold('a'),gold('b')])
            (root/'manifest.json').write_text(json.dumps({'dataset':'qasper','split':'train'}))
            (root/'evidence_manifest.json').write_text(json.dumps({'output_sha256':{'gold.jsonl':sha(gp)}}))
            ans = write('answers.jsonl',[{'query_id':'a','status':'ok','answer':'No [C1]'}, {'query_id':'b','status':'timeout','answer':None}])
            ans.with_suffix('.manifest.json').write_text(json.dumps({'dataset':'qasper','split':'train','complete':True,'query_ids':['a','b'],'source_inputs':{'corpus.jsonl':sha(corpus),'queries.jsonl':sha(queries)},'output_sha256':{ans.name:sha(ans)}}))
            out = root/'metrics.json'
            script = Path(__file__).resolve().parents[1]/'scripts/evaluate_qa.py'
            subprocess.run([sys.executable,str(script),'--processed-dir',str(root),'--answers',str(ans),'--output',str(out)],check=True,capture_output=True)
            result = json.loads(out.read_text())
            self.assertEqual(result['mean_f1_successes'],1)
            self.assertEqual(result['mean_f1_failures_as_zero'],.5)
            self.assertEqual(result['failed_or_abstained'],1)
