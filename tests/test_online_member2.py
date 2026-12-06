import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_online_member2 import assert_same_ranking, load_reference, sha256, stats
from verify_online_timing import verify


class OnlineBenchmarkTests(unittest.TestCase):
    def test_rank_validation_and_percentiles(self):
        assert_same_ranking("q", [("a", 0.1)], [("a", 0.1)])
        with self.assertRaisesRegex(ValueError, "Ranking differs"):
            assert_same_ranking("q", [("a", 0.1)], [("b", 0.1)])
        with self.assertRaisesRegex(ValueError, "Ranking length"):
            assert_same_ranking("q", [], [("a", 0.1)])
        self.assertEqual(stats([1, 2, 3, 4])["p50_ms"], 2)
        self.assertEqual(stats([1, 2, 3, 4])["p95_ms"], 4)

    def test_reference_checks_query_coverage_and_ranks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            row = {"query_id": "q", "rank": 1, "chunk_id": "a", "score": 0.1}
            path.write_text(json.dumps(row) + "\n")
            self.assertEqual(load_reference(path, {"q"}), {"q": [("a", 0.1)]})
            with self.assertRaisesRegex(ValueError, "coverage"):
                load_reference(path, {"q", "other"})
            row["rank"] = 2
            path.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "Invalid reference rank"):
                load_reference(path, {"q"})

    def test_timing_verifier_checks_checksum_and_stage_sum(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            queries, timings = root / "queries.jsonl", root / "timings.jsonl"
            queries.write_text(json.dumps({"query_id": "q"}) + "\n")
            row = {"trial": 1, "query_id": "q", "bm25_ms": 1., "dense_ms": 2.,
                   "fusion_ms": 0.5, "retrieval_fusion_ms": 3.5}
            timings.write_text(json.dumps(row) + "\n")
            manifest = {"trials": 1, "queries_sha256": sha256(queries),
                        "output_sha256": sha256(timings), "trial_summaries": [stats([3.5])]}
            timings.with_suffix(".manifest.json").write_text(json.dumps(manifest))
            self.assertEqual(verify(timings, queries)["verified_records"], 1)
            row["fusion_ms"] = 1.5
            timings.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verify(timings, queries)
            manifest["output_sha256"] = sha256(timings)
            timings.with_suffix(".manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Stage times"):
                verify(timings, queries)


if __name__ == "__main__":
    unittest.main()
