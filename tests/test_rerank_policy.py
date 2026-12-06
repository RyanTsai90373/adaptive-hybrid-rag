import sys
import unittest
import tempfile
import subprocess
import json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from apply_rerank import order, should_rerank
from summarize_rerank_cost import stats

class RerankTest(unittest.TestCase):
    def test_reorders_only_pool_and_stable_ties(self):
        row = {'chunk_ids':['a','b','c','d'], 'cross_scores':[.1,.9,.9]}
        self.assertEqual(order(row, True), ['b','c','a','d'])
        self.assertEqual(order(row, False), ['a','b','c','d'])
    def test_invalid_scores_rejected(self):
        with self.assertRaises(ValueError):
            order({'chunk_ids':['a'], 'cross_scores':[float('nan')]}, True)
    def test_timing_nearest_rank(self):
        result = stats(list(range(1,21)))
        self.assertEqual((result['mean_ms'],result['p50_ms'],result['p95_ms']), (10.5,10,19))
        self.assertIsNone(stats([])['mean_ms'])
    def test_gate_boundaries(self):
        row = {'agreement':.5,'gap':.02}
        self.assertTrue(should_rerank(row,'always',None))
        self.assertFalse(should_rerank(row,'adaptive',{'agreement_threshold':0,'gap_threshold':0}))
        self.assertTrue(should_rerank(row,'adaptive',{'agreement_threshold':1,'gap_threshold':0}))
        self.assertFalse(should_rerank(row,'adaptive',{'agreement_threshold':.5,'gap_threshold':.02}))
    def test_heldout_requires_frozen_policy_before_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'manifest.json').write_text(json.dumps({'dataset':'qasper','split':'dev'}))
            out = root/'scores.jsonl'
            script = Path(__file__).resolve().parents[1]/'scripts/rerank_candidates.py'
            result = subprocess.run([sys.executable,str(script),'--processed-dir',str(root),'--rrf',str(root/'r'),'--bm25',str(root/'b'),'--dense',str(root/'d'),'--output',str(out),'--phase','heldout'],capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('frozen train policy',result.stderr)
            self.assertFalse(out.exists())
