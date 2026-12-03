"""Exercise context selection, gold isolation and existing ranked-run compatibility."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_generation_inputs import load_prepared, prepare_inputs, render_context, select_context  # noqa: E402


def write_json(path, value):
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(root, dataset="scifact"):
    processed = root / "processed"
    processed.mkdir()
    texts = ["First retrieved passage.", "First retrieved passage.", "Second retrieved passage.",
             "very long context " * 100, "A short later passage."]
    chunks = [{"chunk_id": f"c{i}", "doc_id": f"d{i}", "paragraph_id": f"p{i}",
               "title": "Title", "text": text, "answer": "GOLD_SENTINEL",
               "source_metadata": {"gold": "GOLD_SENTINEL"}} for i, text in enumerate(texts, 1)]
    queries = [{"query_id": f"q{i}", "text": f"Question {i}?", "doc_id": "not-a-retrieved-doc",
                "answer": "GOLD_SENTINEL"} for i in range(1, 5)]
    write_rows(processed / "corpus.jsonl", chunks)
    write_rows(processed / "queries.jsonl", queries)
    manifest = {"dataset": dataset, "split": "train", "source_sha256": "fixture",
                "output_sha256": {name: checksum(processed / name) for name in ("corpus.jsonl", "queries.jsonl")}}
    write_json(processed / "manifest.json", manifest)
    write_json(processed / "evidence_manifest.json", {"dataset": dataset, "split": "train",
        "source_sha256": "fixture", "input_sha256": {"manifest.json": checksum(processed / "manifest.json")},
        "output_sha256": {"queries.jsonl": checksum(processed / "queries.jsonl")}, "gold": "GOLD_SENTINEL"})
    # These invalid JSON files make accidental gold/qrel reads fail the test.
    (processed / "gold.jsonl").write_text("DO NOT READ GOLD\n")
    (processed / "qrels.jsonl").write_text("DO NOT READ QRELS\n")
    workload = root / "workload.json"
    write_json(workload, {"workload_id": "fixture-v1", "dataset": dataset, "split": "train",
                          "query_ids": ["q1", "q2", "q3", "q4"], "references": "GOLD_SENTINEL"})
    rows = [{"query_id": "q1", "chunk_id": f"c{i}", "rank": i, "score": score}
            for i, score in enumerate((0, 0.1, -2, 3, 0.2), 1)]
    rows += [{"query_id": "q3", "chunk_id": "c5", "rank": 1, "score": 0, "is_padding": True},
             {"query_id": "q4", "chunk_id": "c4", "rank": 1, "score": 1},
             {"query_id": "q4", "chunk_id": "c5", "rank": 2, "score": 0}]
    run = root / "run.jsonl"
    write_rows(run, list(reversed(rows)))  # File order must not determine context order.
    write_json(run.with_suffix(".manifest.json"), {"dataset": dataset, "split": "train",
        "corpus_sha256": checksum(processed / "corpus.jsonl"),
        "input_sha256": {"queries.jsonl": checksum(processed / "queries.jsonl")},
        "output_sha256": {run.name: checksum(run)}})
    return processed, run, workload


class GenerationInputsTest(unittest.TestCase):
    def test_rank_order_deduplication_failures_and_gold_isolation(self):
        for dataset in ("qasper", "scifact"):
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                processed, run, workload = fixture(root, dataset)
                out = root / "inputs.jsonl"
                result = prepare_inputs(processed, run, workload, out, "system", "run-v1", 5, 500)
                packets = [json.loads(line) for line in out.read_text().splitlines()]
                self.assertEqual([p["query_id"] for p in packets], ["q1", "q2", "q3", "q4"])
                self.assertEqual([p["context_status"] for p in packets],
                                 ["ready", "missing_ranking", "empty_context", "context_limit"])
                first = packets[0]
                self.assertEqual([p["chunk_id"] for p in first["supplied_context"]], ["c1", "c3"])
                self.assertEqual([p["citation_id"] for p in first["supplied_context"]], ["C1", "C2"])
                self.assertEqual([p["retrieval_rank"] for p in first["supplied_context"]], [1, 3])
                self.assertEqual([p["reason"] for p in first["selection"]["omitted"]],
                                 ["duplicate_text", "context_budget", "context_budget"])
                self.assertEqual(first["selection"]["unmarked_zero_score_rows"], 1)
                self.assertEqual(first["model_input"]["question"], "Question 1?")
                self.assertEqual(set(first["model_input"]), {"question", "context"})
                self.assertLessEqual(len(first["model_input"]["context"]), 500)
                self.assertNotIn("GOLD_SENTINEL", out.read_text())
                self.assertEqual(result["run_provenance"]["status"], "verified")
                self.assertEqual(result["output_sha256"][out.name], checksum(out))
                other = root / "other.jsonl"
                prepare_inputs(processed, run, workload, other, "other-system", "other-run", 5, 500)
                other_packets = [json.loads(line) for line in other.read_text().splitlines()]
                self.assertEqual([p["model_input"] for p in packets], [p["model_input"] for p in other_packets])

    def test_exact_character_boundary_and_depth_before_deduplication(self):
        with tempfile.TemporaryDirectory() as tmp:
            processed, _, _ = fixture(Path(tmp))
            _, chunks, *_ = load_prepared(processed)
            rows = [{"chunk_id": cid, "rank": i, "score": 1, "is_padding": False,
                     "padding_label_present": False} for i, cid in enumerate(("c1", "c2", "c3"), 1)]
            first = {**chunks["c1"], "citation_id": "C1", "retrieval_rank": 1}
            needed = len(render_context([first]))
            selected, info = select_context(rows, chunks, 2, needed)
            self.assertEqual([p["chunk_id"] for p in selected], ["c1"])
            self.assertEqual(info["outside_depth_rows"], 1)
            self.assertEqual(info["context_characters"], needed)
            self.assertEqual(selected[0]["text"], chunks["c1"]["text"])
            selected, info = select_context(rows, chunks, 3, needed - 1)
            self.assertEqual(selected, [])
            self.assertEqual(info["status"], "context_limit")

    def test_malformed_rankings_fail_before_outputs(self):
        cases = [{"query_id": "unknown"}, {"chunk_id": "unknown"}, {"rank": True},
                 {"rank": 99}, {"score": float("nan")}, {"score": float("inf")}, {"score": 10**400},
                 {"latency_ms": -1}, {"is_padding": "true"}]
        for change in cases:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                processed, run, workload = fixture(root)
                rows = [json.loads(line) for line in run.read_text().splitlines()]
                rows[-1].update(change)  # A bad later record must not leave partial output.
                write_rows(run, rows)
                with self.assertRaises(ValueError):
                    prepare_inputs(processed, run, workload, root / "out.jsonl", "s", "r", 5, 500)
                self.assertFalse((root / "out.jsonl").exists())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed, run, workload = fixture(root)
            rows = [json.loads(line) for line in run.read_text().splitlines()]
            rows.append({"query_id": "q1", "chunk_id": "c1", "rank": 6, "score": 0})
            write_rows(run, rows)
            with self.assertRaisesRegex(ValueError, "duplicate ranked chunk"):
                prepare_inputs(processed, run, workload, root / "out.jsonl", "s", "r", 6, 500)

    def test_workload_identity_population_and_overwrite_guards(self):
        for change in ({"query_ids": ["q1", "q1"]}, {"query_ids": ["unknown"]},
                       {"query_ids": []}, {"split": "dev"}, {"dataset": "qasper"}):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                processed, run, workload = fixture(root)
                value = json.loads(workload.read_text())
                value.update(change)
                write_json(workload, value)
                with self.assertRaises(ValueError):
                    prepare_inputs(processed, run, workload, root / "out.jsonl", "s", "r", 5, 500)
                self.assertFalse((root / "out.jsonl").exists())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed, run, workload = fixture(root)
            out = root / "out.jsonl"
            for depth, budget in ((0, 500), (5, 0)):
                with self.assertRaises(ValueError):
                    prepare_inputs(processed, run, workload, out, "s", "r", depth, budget)
            prepare_inputs(processed, run, workload, out, "s", "r", 5, 500)
            before = out.read_bytes()
            with self.assertRaisesRegex(ValueError, "already exist"):
                prepare_inputs(processed, run, workload, out, "s", "r", 5, 500)
            self.assertEqual(out.read_bytes(), before)

    def test_provenance_mismatch_and_unverified_development_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed, run, workload = fixture(root)
            path = run.with_suffix(".manifest.json")
            original = json.loads(path.read_text())
            for field in ("corpus", "queries", "run"):
                bad = json.loads(json.dumps(original))
                if field == "corpus":
                    bad["corpus_sha256"] = "wrong"
                elif field == "queries":
                    bad["input_sha256"]["queries.jsonl"] = "wrong"
                else:
                    bad["output_sha256"][run.name] = "wrong"
                write_json(path, bad)
                with self.assertRaises(ValueError):
                    prepare_inputs(processed, run, workload, root / "bad.jsonl", "s", "r", 5, 500)
            path.unlink()
            report = prepare_inputs(processed, run, workload, root / "dev.jsonl", "s", "r", 5, 500)
            self.assertEqual(report["run_provenance"]["status"], "unverified")
            self.assertEqual(report["run_provenance"]["missing_build_checks"], ["corpus", "queries"])

    def test_existing_bm25_manifest_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed, _, workload = fixture(root)
            index, run = root / "index", root / "bm25.jsonl"
            subprocess.run([sys.executable, str(ROOT / "scripts/build_bm25_index.py"),
                            "--processed-dir", str(processed), "--output-dir", str(index)],
                           check=True, capture_output=True)
            subprocess.run([sys.executable, str(ROOT / "scripts/bm25_retrieve.py"),
                            "--processed-dir", str(processed), "--index-dir", str(index),
                            "--output", str(run), "--top-k", "3"], check=True, capture_output=True)
            result = prepare_inputs(processed, run, workload, root / "inputs.jsonl", "bm25", "fixture", 3, 500,
                                    index_manifest=index / "bm25_index_manifest.json")
            self.assertEqual(result["run_provenance"]["status"], "verified")
            self.assertEqual(result["counts"]["queries"], 4)


if __name__ == "__main__":
    unittest.main()
