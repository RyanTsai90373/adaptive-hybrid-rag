"""Generate cited Qwen3:8b answers from prepared packets; no gold/scoring access."""

import argparse
import hashlib
import http.client
import json
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

from prepare_generation_inputs import render_context
from validate_prepared_data import equal, keyed, read_json, read_jsonl, require, sha256


MODEL = "qwen3:8b"
PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts/cited_qa_v1.txt"
PROMPT_VERSION = "cited-qa-v1"
MIN_OLLAMA = (0, 40, 11)  # Verified truncate=false / shift=false API baseline.
ABSTENTION = "Insufficient evidence in the supplied context."
RAW_TEMPLATE = ("<|im_start|>system\n{system}<|im_end|>\n"
                "<|im_start|>user\nQUESTION_JSON:\n{question}\nCONTEXT_JSON:\n{context}"
                "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"},
    "citations": {"type": "array", "items": {"type": "string", "pattern": "^C[1-9][0-9]*$"}},
    "insufficient_evidence": {"type": "boolean"}},
    "required": ["answer", "citations", "insufficient_evidence"], "additionalProperties": False}
METRICS = ("total_duration", "load_duration", "prompt_eval_count", "prompt_eval_cached_count",
           "prompt_eval_duration", "eval_count", "eval_duration")
IDENTITY_FIELDS = ("dataset", "split", "workload_id", "query_id", "system_id", "run_id")


class GenerationError(Exception):
    def __init__(self, status, message, details=None):
        super().__init__(message)
        self.status, self.details = status, details or {}

    def record(self):
        return {"status": self.status, "message": str(self), **self.details}


class OllamaClient:
    def __init__(self, base_url, timeout):
        parsed = urllib.parse.urlsplit(base_url)
        require(parsed.scheme in {"http", "https"} and bool(parsed.hostname), "Invalid Ollama URL")
        require(not parsed.username and not parsed.password and not parsed.query and not parsed.fragment,
                "Ollama URL must not contain credentials, query or fragment")
        self.base_url, self.timeout = base_url.rstrip("/"), timeout

    def call(self, path, payload=None):
        data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(self.base_url + path, data=data,
                                        headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            status = ("context_limit" if re.search(r"context|input.*(?:length|long)", body, re.I)
                      else "model_unavailable" if error.code == 404 else "request_error")
            raise GenerationError(status, body, {"http_status": error.code}) from error
        except (TimeoutError, socket.timeout) as error:
            raise GenerationError("timeout", str(error)) from error
        except urllib.error.URLError as error:
            status = "timeout" if isinstance(error.reason, (TimeoutError, socket.timeout)) else "request_error"
            raise GenerationError(status, str(error.reason)) from error
        except (OSError, http.client.HTTPException) as error:
            raise GenerationError("request_error", str(error)) from error
        try:
            result = json.loads(raw)
        except (ValueError, UnicodeError) as error:
            raise GenerationError("invalid_response", "Ollama returned non-JSON HTTP content") from error
        if not isinstance(result, dict):
            raise GenerationError("invalid_response", "Ollama response must be an object")
        if "error" in result:
            message = str(result["error"])
            status = "context_limit" if re.search(r"context|input.*(?:length|long)", message, re.I) else "request_error"
            raise GenerationError(status, message)
        return result


def inspect_model(client, num_ctx):
    version = client.call("/api/version").get("version", "")
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:[+-].*)?", version) if isinstance(version, str) else None
    if not match or tuple(map(int, match.groups())) < MIN_OLLAMA:
        raise GenerationError("unsupported_runtime", "Require Ollama >=0.40.11 for the verified no-truncation API")
    tags = client.call("/api/tags").get("models", [])
    if not isinstance(tags, list) or not all(isinstance(m, dict) for m in tags):
        raise GenerationError("invalid_response", "Invalid model list")
    candidates = [m for m in tags if m.get("name") == MODEL or m.get("model") == MODEL]
    if len(candidates) != 1:
        raise GenerationError("model_unavailable", f"Install the local {MODEL} model with ollama pull {MODEL}")
    tag = candidates[0]
    digest = tag.get("digest", "")
    if not isinstance(digest, str) or not re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", digest):
        raise GenerationError("invalid_response", "Model digest missing or invalid")
    show = client.call("/api/show", {"model": MODEL})
    info = show.get("model_info", {})
    if not isinstance(info, dict) or not isinstance(show.get("template", ""), str):
        raise GenerationError("invalid_response", "Invalid model metadata")
    if show.get("remote_host") or show.get("remote_model"):
        raise GenerationError("unsupported_runtime", "Expected a locally installed model")
    if info.get("general.architecture") != "qwen3" or info.get("tokenizer.ggml.model") != "gpt2":
        raise GenerationError("unsupported_runtime", "Raw prompt/byte token guard requires Qwen3 with GPT-2 byte BPE")
    capacity = info.get("qwen3.context_length")
    if type(capacity) is not int or capacity <= 0:
        raise GenerationError("invalid_response", "Actual model context capacity unavailable")
    if num_ctx > capacity:
        raise GenerationError("context_limit", f"Requested num_ctx={num_ctx} exceeds model capacity {capacity}")
    return {"requested_model": MODEL, "digest": digest, "ollama_version": version,
            "model_context_length": capacity, "tokenizer": info["tokenizer.ggml.model"],
            "architecture": info["general.architecture"], "details": show.get("details", {}),
            "show_sha256": hashlib.sha256(json.dumps(show, sort_keys=True).encode()).hexdigest(),
            "template_sha256": hashlib.sha256(show.get("template", "").encode()).hexdigest()}


def load_packets(path):
    manifest_path = path.with_suffix(".manifest.json")
    metadata = read_json(manifest_path)
    equal(metadata["artifact"], "generation_inputs", "input artifact")
    equal(metadata["output_sha256"][path.name], sha256(path), "generation packets checksum")
    packets = read_jsonl(path)
    keyed(packets, "query_id", "generation packets")
    equal([p["query_id"] for p in packets], metadata["query_ids"], "complete workload/order")
    equal(len(packets), metadata["counts"]["queries"], "workload count")
    for packet in packets:
        for field in IDENTITY_FIELDS:
            require(isinstance(packet[field], str) and bool(packet[field]), f"Invalid packet {field}")
            if field != "query_id":
                equal(packet[field], metadata[field], f"packet {field}")
        equal(packet["run_provenance"], metadata["run_provenance"]["status"], "packet provenance")
        equal(set(packet["model_input"]), {"question", "context"}, "model input fields")
        require(isinstance(packet["model_input"]["question"], str) and bool(packet["model_input"]["question"].strip()),
                "Empty or invalid question")
        passages = packet["supplied_context"]
        equal([p["citation_id"] for p in passages], [f"C{i}" for i in range(1, len(passages) + 1)], "citation aliases")
        for field in ("chunk_id", "doc_id", "text"):
            require(all(isinstance(p.get(field), str) and bool(p[field]) for p in passages), f"Invalid context {field}")
        require(len({p["chunk_id"] for p in passages}) == len(passages), "Duplicate supplied chunk IDs")
        equal(packet["model_input"]["context"], render_context(passages), "exact supplied context rendering")
        require(len(packet["model_input"]["context"]) <= metadata["settings"]["context_char_budget"], "Context budget mismatch")
        require(packet["context_status"] in {"ready", "missing_ranking", "empty_context", "context_limit"}, "Unknown context status")
        equal(packet["context_status"] == "ready", bool(passages), "context status/contents")
    return packets, metadata, manifest_path


def make_prompt(packet, system_prompt):
    # Escaping role-control spellings inside JSON data preserves decoded source
    # values while preventing those strings from becoming ChatML delimiters.
    question = json.dumps(packet["model_input"]["question"], ensure_ascii=False).replace("<|", "\\u003c|")
    context = packet["model_input"]["context"].replace("<|", "\\u003c|")
    return RAW_TEMPLATE.format(system=system_prompt, question=question, context=context), context


def validate_answer(content, passages):
    try:
        parsed = json.loads(content)
    except (ValueError, TypeError) as error:
        raise GenerationError("invalid_response", "Model answer is not a JSON object") from error
    if not isinstance(parsed, dict) or set(parsed) != {"answer", "citations", "insufficient_evidence"}:
        raise GenerationError("invalid_response", "Wrong answer fields")
    answer, citations, insufficient = (parsed[k] for k in ("answer", "citations", "insufficient_evidence"))
    if not isinstance(answer, str) or not answer.strip() or type(insufficient) is not bool:
        raise GenerationError("invalid_response", "Invalid answer text/insufficient_evidence flag")
    if not isinstance(citations, list) or not all(isinstance(c, str) for c in citations):
        raise GenerationError("invalid_citations", "citations must be a string list")
    inline = re.findall(r"\[([^\[\]\n]+)\]", answer)
    known = {p["citation_id"]: p for p in passages}
    invalid = sorted((set(citations) | set(inline)) - set(known))
    if invalid or set(citations) != set(inline) or len(citations) != len(set(citations)):
        raise GenerationError("invalid_citations", "Unknown, duplicate or inconsistent citation labels",
                              {"invalid_citation_ids": invalid, "emitted_citations": citations, "inline_citations": inline})
    if insufficient:
        if answer != ABSTENTION or citations:
            raise GenerationError("invalid_response", "Insufficient evidence must use the fixed uncited abstention")
    elif not citations:
        raise GenerationError("invalid_citations", "An answered question requires at least one supplied citation")
    return {"status": "insufficient_evidence" if insufficient else "ok", "answer": answer,
            "citations": citations, "insufficient_evidence": insufficient,
            "supporting_chunk_ids": list(dict.fromkeys(known[c]["chunk_id"] for c in citations)),
            "supporting_doc_ids": list(dict.fromkeys(known[c]["doc_id"] for c in citations)),
            "citation_validation": {"valid": True, "scope": "IDs resolve to supplied context; not entailment/answer correctness"}}


def runtime_state(client, identity, num_ctx):
    models = client.call("/api/ps").get("models", [])
    if not isinstance(models, list) or not all(isinstance(m, dict) for m in models):
        raise GenerationError("invalid_response", "Invalid running-model list")
    matches = [m for m in models if (m.get("name") == MODEL or m.get("model") == MODEL)
               and m.get("digest") == identity["digest"]]
    if len(matches) != 1 or matches[0].get("context_length") != num_ctx:
        raise GenerationError("model_identity_changed", "Running model digest/context does not match the recorded request")
    return {k: matches[0].get(k) for k in ("digest", "context_length", "size", "size_vram")}


def generate_one(packet, client, identity, settings, system_prompt, setup_error=None):
    started = time.perf_counter()
    prompt, context = make_prompt(packet, system_prompt)
    request = {"model": MODEL, "prompt": prompt, "raw": True, "stream": False, "think": False,
               "truncate": False, "shift": False, "format": SCHEMA, "keep_alive": "5m",
               "options": {k: settings[k] for k in ("temperature", "seed", "num_ctx", "num_predict")}}
    # Qwen's byte BPE can start with at most one token per UTF-8 byte. Raw mode
    # removes hidden template overhead; allow one extra BOS plus the full output.
    upper_bound = len(prompt.encode("utf-8")) + 1
    row = {**{k: packet[k] for k in IDENTITY_FIELDS}, "schema_version": 1,
           "status": None, "answer": None, "citations": [], "supporting_chunk_ids": [], "supporting_doc_ids": [],
           "model_identity": identity, "generation_settings": settings,
           "exact_request": request, "exact_context": context, "supplied_context": packet["supplied_context"],
           "selection": packet["selection"], "run_provenance": packet["run_provenance"],
           "context_guard": {"method": "UTF-8 byte upper bound + BOS + output reserve; raw Qwen3 byte BPE",
                             "prompt_token_upper_bound": upper_bound, "output_reserve": settings["num_predict"],
                             "truncation_requested": False, "context_shift_requested": False,
                             "input_truncated": None},
           "raw_response": None, "error": None, "request_latency_ms": None,
           "request_sent": False, "output_truncated": None,
           "citation_validation": {"valid": False, "scope": "not validated"}}
    try:
        if packet["context_status"] != "ready":
            raise GenerationError(packet["context_status"], "No usable context; no model request sent")
        if setup_error:
            raise setup_error
        if upper_bound + settings["num_predict"] > settings["num_ctx"]:
            raise GenerationError("context_limit", "Conservative prompt bound plus output reserve exceeds num_ctx; no request sent")
        request_start = time.perf_counter()
        row["request_sent"] = True
        try:
            response = client.call("/api/generate", request)
        finally:
            row["request_latency_ms"] = round((time.perf_counter() - request_start) * 1000, 3)
        row["raw_response"] = response
        if response.get("done") is not True or not isinstance(response.get("response"), str):
            raise GenerationError("invalid_response", "Incomplete or malformed Ollama response")
        if response.get("done_reason") == "length":
            row["output_truncated"] = True
            raise GenerationError("output_limit", "Output token limit reached; answer not accepted")
        if response.get("done_reason") != "stop" or response.get("model") != MODEL or response.get("thinking"):
            raise GenerationError("invalid_response", "Unexpected completion/model/thinking state")
        token_count, eval_count = response.get("prompt_eval_count"), response.get("eval_count")
        if (type(token_count) is not int or not 0 < token_count <= upper_bound or
                type(eval_count) is not int or not 0 <= eval_count <= settings["num_predict"]):
            raise GenerationError("invalid_response", "Missing/inconsistent token usage")
        if token_count + settings["num_predict"] > settings["num_ctx"]:
            raise GenerationError("context_limit", "Reported prompt tokens leave insufficient output reserve")
        row["server_metrics"] = {k: response[k] for k in METRICS if k in response}
        row["runtime_model"] = runtime_state(client, identity, settings["num_ctx"])
        row["context_guard"]["input_truncated"] = False
        row["output_truncated"] = False
        row.update(validate_answer(response["response"], packet["supplied_context"]))
    except GenerationError as error:
        row["status"], row["error"] = error.status, error.record()
        if error.status == "invalid_citations":
            row["citation_validation"] = {"valid": False, **error.details}
    row["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return row


def check_freeze(path, metadata, settings, phase):
    if phase == "development":
        require(metadata["split"] == "train", "Held-out generation requires --phase final and a matching freeze config")
        require(path is None, "Use --phase final with a freeze config")
        return None
    require(phase == "final" and path is not None, "Final generation requires a freeze config")
    equal(metadata["run_provenance"]["status"], "verified", "final run provenance")
    frozen = read_json(path)
    for field in ("dataset", "split", "workload_id"):
        equal(frozen[field], metadata[field], f"frozen {field}")
    equal(frozen["selection_settings"], metadata["settings"], "frozen context selection")
    equal(frozen["generation_settings"], settings, "frozen generation settings")
    for field in ("corpus.jsonl", "queries.jsonl", "workload"):
        equal(frozen["input_sha256"][field], metadata["input_sha256"][field], f"frozen {field}")
    equal(frozen["run_sha256_by_system"][metadata["system_id"]], metadata["input_sha256"]["ranked_run"], "frozen ranking")
    require(isinstance(frozen["model_digest"], str) and bool(frozen["model_digest"]), "Frozen model digest missing")
    return frozen


def generate(inputs, output, base_url="http://127.0.0.1:11434", num_ctx=8192, num_predict=512,
             timeout=120, phase="development", freeze_config=None, client=None):
    require(type(num_ctx) is int and num_ctx > 0 and type(num_predict) is int and 0 < num_predict < num_ctx,
            "Require 0 < num_predict < num_ctx")
    require(type(timeout) in (int, float) and 0 < timeout < float("inf"), "timeout must be finite and positive")
    manifest_path = output.with_suffix(".manifest.json")
    require(output.suffix == ".jsonl" and not output.exists() and not manifest_path.exists(), "Choose a new .jsonl output path")
    packets, metadata, input_manifest = load_packets(inputs)
    system_prompt = PROMPT_PATH.read_text(encoding="utf-8").strip()
    settings = {"model": MODEL, "temperature": 0, "seed": 0, "num_ctx": num_ctx, "num_predict": num_predict,
                "think": False, "raw": True, "truncate": False, "shift": False, "timeout_seconds": timeout,
                "prompt_version": PROMPT_VERSION, "prompt_sha256": sha256(PROMPT_PATH),
                "raw_template_sha256": hashlib.sha256(RAW_TEMPLATE.encode()).hexdigest(),
                "response_schema": SCHEMA, "request_attempts": 1}
    frozen = check_freeze(freeze_config, metadata, settings, phase)
    client = client or OllamaClient(base_url, timeout)
    identity, setup_error = None, None
    setup_started = time.perf_counter()
    if any(p["context_status"] == "ready" for p in packets):
        try:
            identity = inspect_model(client, num_ctx)
            if frozen and frozen["model_digest"] != identity["digest"]:
                raise GenerationError("model_identity_changed", "Model digest differs from frozen settings")
        except GenerationError as error:
            setup_error = error
    result = {"schema_version": 1, "artifact": "generated_answers", "phase": phase,
        **{k: metadata[k] for k in ("dataset", "split", "workload_id", "system_id", "run_id", "query_ids")},
        "input_sha256": {"packets": sha256(inputs), "packet_manifest": sha256(input_manifest)},
        "source_inputs": metadata["input_sha256"], "selection_settings": metadata["settings"],
        "model_identity": identity, "generation_settings": settings, "system_prompt": system_prompt,
        "base_url": base_url, "setup_latency_ms": round((time.perf_counter() - setup_started) * 1000, 3),
        "setup_error": setup_error.record() if setup_error else None,
        "freeze_config_sha256": sha256(freeze_config) if freeze_config else None, "complete": False}
    rows = []
    output.parent.mkdir(parents=True, exist_ok=True)
    file = output.open("x", encoding="utf-8")
    try:
        with file:
            for packet in packets:
                row = generate_one(packet, client, identity, settings, system_prompt, setup_error)
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
                file.flush()
                rows.append(row)
        result["complete"] = True
    finally:
        result["counts"] = {"expected_queries": len(packets), "written_queries": len(rows),
            "status": dict(Counter(r["status"] for r in rows)),
            "failures": sum(r["status"] not in {"ok", "insufficient_evidence"} for r in rows)}
        result["output_sha256"] = {output.name: sha256(output)}
        with manifest_path.open("x", encoding="utf-8") as file:
            file.write(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--num-predict", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--phase", choices=["development", "final"], default="development")
    parser.add_argument("--freeze-config", type=Path)
    args = parser.parse_args()
    try:
        result = generate(args.inputs, args.output, args.ollama_url, args.num_ctx, args.num_predict,
                          args.timeout, args.phase, args.freeze_config)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(result["counts"], indent=2))
    return 1 if result["counts"]["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
