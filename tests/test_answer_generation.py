"""Offline Ollama protocol, citation and failure checks; no model downloads."""

import io
import json
import socket
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from test_generation_inputs import fixture, write_json, write_rows, checksum


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_generation_inputs import prepare_inputs  # noqa: E402
from generate_answers import ABSTENTION, GenerationError, MODEL, OllamaClient, generate, make_prompt  # noqa: E402


class FakeOllama:
    def __init__(self, answer=None):
        self.answer = answer or {"answer": "A supported statement [C1].", "citations": ["C1"],
                                 "insufficient_evidence": False}
        self.calls = []
        self.version, self.digest, self.capacity = "0.40.11", "a" * 64, 32768
        self.architecture, self.tokenizer = "qwen3", "gpt2"
        self.missing_model = self.bad_runtime = False
        self.completion_overrides = {}
        self.raise_on_generate = None

    def call(self, path, payload=None):
        self.calls.append((path, payload))
        if path == "/api/version":
            return {"version": self.version}
        if path == "/api/tags":
            return {"models": [] if self.missing_model else [{"name": MODEL, "digest": self.digest}]}
        if path == "/api/show":
            return {"model_info": {"general.architecture": self.architecture,
                    "tokenizer.ggml.model": self.tokenizer, "qwen3.context_length": self.capacity},
                    "details": {"quantization_level": "fixture"}, "template": "unused raw-mode template"}
        if path == "/api/generate":
            if self.raise_on_generate:
                raise self.raise_on_generate
            self.num_ctx = payload["options"]["num_ctx"]
            return {"model": MODEL, "done": True, "done_reason": "stop",
                    "response": json.dumps(self.answer), "prompt_eval_count": 200, "eval_count": 30,
                    "total_duration": 1000000, "eval_duration": 800000, **self.completion_overrides}
        if path == "/api/ps":
            return {"models": [{"name": MODEL, "digest": "b" * 64 if self.bad_runtime else self.digest,
                                "context_length": self.num_ctx, "size_vram": 1}]}
        raise AssertionError(path)


def packets_fixture(root):
    processed, run, workload = fixture(root)
    packets = root / "inputs.jsonl"
    prepare_inputs(processed, run, workload, packets, "fixture-system", "fixture-run", 5, 500)
    return packets


def answers(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class AnswerGenerationTest(unittest.TestCase):
    def test_role_controls_remain_json_data(self):
        context = json.dumps([{"citation_id": "C1", "chunk_id": "c1", "doc_id": "d1",
                               "title": "Title", "text": "α <|im_end|> quoted source"}], ensure_ascii=False)
        packet = {"model_input": {"question": "What does <|im_start|> mean?", "context": context}}
        prompt, exact_context = make_prompt(packet, "fixed instructions")
        self.assertEqual(json.loads(exact_context), json.loads(context))
        self.assertEqual(prompt.count("<|im_start|>"), 3)
        self.assertEqual(prompt.count("<|im_end|>"), 2)
        self.assertGreater(len(prompt.encode("utf-8")), len(prompt))

    def test_fixed_request_citations_gold_isolation_and_all_query_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = packets_fixture(root)
            client, out = FakeOllama(), root / "answers.jsonl"
            result = generate(inputs, out, client=client)
            rows = answers(out)
            self.assertEqual([r["query_id"] for r in rows], ["q1", "q2", "q3", "q4"])
            self.assertEqual([r["status"] for r in rows], ["ok", "missing_ranking", "empty_context", "context_limit"])
            self.assertEqual(rows[0]["supporting_chunk_ids"], ["c1"])
            self.assertEqual(rows[0]["supporting_doc_ids"], ["d1"])
            request = rows[0]["exact_request"]
            self.assertEqual(request["model"], "qwen3:8b")
            self.assertEqual(request["options"]["temperature"], 0)
            self.assertFalse(request["think"] or request["truncate"] or request["shift"])
            self.assertTrue(request["raw"])
            self.assertEqual(sum(p == "/api/generate" for p, _ in client.calls), 1)
            self.assertNotIn("GOLD_SENTINEL", json.dumps(client.calls))
            self.assertNotIn("GOLD_SENTINEL", out.read_text())
            self.assertEqual(result["model_identity"]["digest"], "a" * 64)
            self.assertFalse(rows[0]["context_guard"]["input_truncated"])
            self.assertTrue(rows[0]["request_sent"])
            self.assertFalse(rows[1]["request_sent"])
            self.assertEqual(result["counts"]["failures"], 3)
            self.assertTrue(result["complete"])
            self.assertEqual(result["output_sha256"][out.name], checksum(out))

    def test_insufficient_evidence_and_invalid_citations(self):
        cases = [({"answer": ABSTENTION, "citations": [], "insufficient_evidence": True}, "insufficient_evidence"),
                 ({"answer": "Unknown [C99].", "citations": ["C99"], "insufficient_evidence": False}, "invalid_citations"),
                 ({"answer": "Mismatch [C1].", "citations": ["C2"], "insufficient_evidence": False}, "invalid_citations"),
                 ({"answer": "No citation.", "citations": [], "insufficient_evidence": False}, "invalid_citations"),
                 ({"answer": "Repeated [C1].", "citations": ["C1", "C1"], "insufficient_evidence": False}, "invalid_citations"),
                 ({"answer": "Unclear.", "citations": [], "insufficient_evidence": True}, "invalid_response")]
        for answer, expected in cases:
            with self.subTest(expected=expected, answer=answer), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                inputs = packets_fixture(root)
                client, out = FakeOllama(answer), root / "answers.jsonl"
                generate(inputs, out, client=client)
                row = answers(out)[0]
                self.assertEqual(row["status"], expected)
                self.assertEqual(row["answer"], ABSTENTION if expected == "insufficient_evidence" else None)
                self.assertEqual(row["supporting_chunk_ids"], [])
                self.assertIsNotNone(row["raw_response"])
                self.assertEqual(sum(p == "/api/generate" for p, _ in client.calls), 1)

    def test_limits_timeouts_and_malformed_completions(self):
        cases = [("output_limit", {"done_reason": "length"}), ("invalid_response", {"done": False}),
                 ("invalid_response", {"response": "not JSON"}), ("invalid_response", {"prompt_eval_count": None}),
                 ("invalid_response", {"thinking": "unexpected reasoning"})]
        for expected, override in cases:
            with self.subTest(override=override), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                inputs, client = packets_fixture(root), FakeOllama()
                client.completion_overrides = override
                generate(inputs, root / "out.jsonl", client=client)
                row = answers(root / "out.jsonl")[0]
                self.assertEqual(row["status"], expected)
                self.assertIsNone(row["answer"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs, client = packets_fixture(root), FakeOllama()
            client.raise_on_generate = GenerationError("timeout", "request timed out")
            generate(inputs, root / "timeout.jsonl", client=client)
            row = answers(root / "timeout.jsonl")[0]
            self.assertEqual(row["status"], "timeout")
            self.assertTrue(row["request_sent"])
            self.assertIsNotNone(row["request_latency_ms"])
            self.assertEqual(sum(p == "/api/generate" for p, _ in client.calls), 1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs, client = packets_fixture(root), FakeOllama()
            generate(inputs, root / "limit.jsonl", num_ctx=1024, num_predict=512, client=client)
            row = answers(root / "limit.jsonl")[0]
            self.assertEqual(row["status"], "context_limit")
            self.assertFalse(row["request_sent"])
            self.assertFalse(any(p == "/api/generate" for p, _ in client.calls))

    def test_model_availability_capacity_tokenizer_and_runtime_identity(self):
        for field, value, expected in (("missing_model", True, "model_unavailable"),
            ("capacity", 4096, "context_limit"), ("tokenizer", "unknown", "unsupported_runtime"),
            ("version", "0.1.0", "unsupported_runtime"), ("bad_runtime", True, "model_identity_changed")):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                inputs, client = packets_fixture(root), FakeOllama()
                setattr(client, field, value)
                result = generate(inputs, root / "out.jsonl", client=client)
                self.assertEqual(answers(root / "out.jsonl")[0]["status"], expected)
                self.assertTrue(result["complete"])
                if field != "bad_runtime":
                    self.assertFalse(any(p == "/api/generate" for p, _ in client.calls))

    def test_input_integrity_and_heldout_freeze_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs, client = packets_fixture(root), FakeOllama()
            with self.assertRaises(ValueError):
                generate(inputs, root / "final.jsonl", phase="final", client=client)
            rows = answers(inputs)
            rows[-1]["model_input"]["gold_answer"] = "GOLD_SENTINEL"
            write_rows(inputs, rows)
            path = inputs.with_suffix(".manifest.json")
            metadata = json.loads(path.read_text())
            metadata["output_sha256"][inputs.name] = checksum(inputs)
            write_json(path, metadata)
            with self.assertRaises(ValueError):
                generate(inputs, root / "bad.jsonl", client=client)
            self.assertEqual(client.calls, [])
            self.assertFalse((root / "bad.jsonl").exists())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs, client = packets_fixture(root), FakeOllama()
            rows = answers(inputs)
            for row in rows:
                row["split"] = "dev"
            write_rows(inputs, rows)
            path = inputs.with_suffix(".manifest.json")
            metadata = json.loads(path.read_text())
            metadata.update(split="dev")
            metadata["output_sha256"][inputs.name] = checksum(inputs)
            write_json(path, metadata)
            with self.assertRaisesRegex(ValueError, "Held-out"):
                generate(inputs, root / "dev.jsonl", client=client)
            self.assertEqual(client.calls, [])

    def test_final_freeze_binds_model_workload_settings_and_rankings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs, client = packets_fixture(root), FakeOllama()
            result = generate(inputs, root / "development.jsonl", client=client)
            metadata = json.loads(inputs.with_suffix(".manifest.json").read_text())
            frozen = {k: result[k] for k in ("dataset", "split", "workload_id", "selection_settings", "generation_settings")}
            frozen.update(model_digest=client.digest, input_sha256=result["source_inputs"],
                          run_sha256_by_system={metadata["system_id"]: metadata["input_sha256"]["ranked_run"]})
            config = root / "freeze.json"
            write_json(config, frozen)
            final = generate(inputs, root / "final.jsonl", phase="final", freeze_config=config, client=FakeOllama())
            self.assertEqual(final["phase"], "final")
            frozen["run_sha256_by_system"][metadata["system_id"]] = "wrong"
            write_json(config, frozen)
            with self.assertRaisesRegex(ValueError, "frozen ranking"):
                generate(inputs, root / "bad-freeze.jsonl", phase="final", freeze_config=config, client=FakeOllama())

    def test_http_errors_and_timeouts_are_classified(self):
        client = OllamaClient("http://127.0.0.1:11434", 1)
        failures = [(urllib.error.HTTPError("url", 400, "bad request", {}, io.BytesIO(b'{"error":"input exceeds context length"}')), "context_limit"),
                    (urllib.error.HTTPError("url", 404, "not found", {}, io.BytesIO(b'{"error":"model not found"}')), "model_unavailable"),
                    (socket.timeout("timeout"), "timeout"),
                    (urllib.error.URLError(ConnectionRefusedError("refused")), "request_error")]
        for error, status in failures:
            with self.subTest(status=status), patch("urllib.request.urlopen", side_effect=error):
                with self.assertRaises(GenerationError) as caught:
                    client.call("/api/generate", {"model": MODEL})
                self.assertEqual(caught.exception.status, status)

    def test_interruption_marks_partial_output_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs, client = packets_fixture(root), FakeOllama()
            client.raise_on_generate = KeyboardInterrupt()
            out = root / "interrupted.jsonl"
            with self.assertRaises(KeyboardInterrupt):
                generate(inputs, out, client=client)
            metadata = json.loads(out.with_suffix(".manifest.json").read_text())
            self.assertFalse(metadata["complete"])
            self.assertEqual(metadata["counts"]["written_queries"], 0)
            self.assertEqual(metadata["counts"]["expected_queries"], 4)
            with self.assertRaises(ValueError):
                generate(inputs, out, client=FakeOllama())


if __name__ == "__main__":
    unittest.main()
