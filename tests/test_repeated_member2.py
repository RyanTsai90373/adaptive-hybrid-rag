import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize_repeated_member2 import compare


class RepeatedRunComparisonTests(unittest.TestCase):
    def test_latency_is_ignored_but_rank_and_score_changes_are_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            left = Path(folder) / "left.jsonl"
            right = Path(folder) / "right.jsonl"
            row = {"query_id": "q", "rank": 1, "chunk_id": "c", "score": 1,
                   "latency_ms": 10, "is_padding": False}
            left.write_text(json.dumps(row) + "\n")
            row["latency_ms"] = 20
            right.write_text(json.dumps(row) + "\n")
            self.assertEqual(compare(left, right)["identity_mismatches"], 0)
            self.assertEqual(compare(left, right)["score_mismatches"], 0)
            row.update(chunk_id="other", score=2)
            right.write_text(json.dumps(row) + "\n")
            self.assertEqual(compare(left, right)["identity_mismatches"], 1)
            self.assertEqual(compare(left, right)["score_mismatches"], 1)
            right.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
            with self.assertRaises(ValueError):
                compare(left, right)


if __name__ == "__main__":
    unittest.main()
