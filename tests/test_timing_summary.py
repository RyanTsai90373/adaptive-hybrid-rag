import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from summarize_local_timing import summarize

class TimingTest(unittest.TestCase):
    def test_nearest_rank_and_one_observation_per_query(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'run.jsonl'
            rows = [{'query_id': f'q{i}', 'latency_ms': i} for i in range(1, 21)]
            path.write_text(''.join(json.dumps(row) + '\n' for row in rows for _ in range(2)))
            result = summarize(path)
            self.assertEqual(result['queries'], 20)
            self.assertEqual(result['p50_ms'], 10)
            self.assertEqual(result['p95_ms'], 19)
            self.assertEqual(result['mean_ms'], 10.5)
