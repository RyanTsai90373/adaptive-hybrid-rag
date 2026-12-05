import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rrf_retrieve import fuse, load_run
import json
import tempfile


class RRFTest(unittest.TestCase):
    def test_fusion_and_padding(self):
        sparse = [{"chunk_id": "a", "rank": 1, "is_padding": False}, {"chunk_id": "b", "rank": 2, "is_padding": True}]
        dense = [{"chunk_id": "b", "rank": 1}, {"chunk_id": "a", "rank": 2}]
        result = fuse(sparse, dense, 60, 2, 2)
        self.assertEqual([x[0] for x in result], ["a", "b"])
        self.assertAlmostEqual(result[0][1], 1/61 + 1/62)
        self.assertAlmostEqual(result[1][1], 1/61)

    def test_duplicate_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "run.jsonl"
            rows = [dict(query_id="q", chunk_id="a", rank=i, score=1) for i in (1, 2)]
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            with self.assertRaises(ValueError):
                load_run(path, {"q"}, {"a"})

    def test_ties_sorted_by_id(self):
        sparse = [{"chunk_id":"b", "rank":1, "is_padding":False}]
        dense = [{"chunk_id":"a", "rank":1}]
        self.assertEqual([x[0] for x in fuse(sparse, dense, 60, 1, 2)], ["a", "b"])
