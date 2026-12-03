"""Resolve ranked runs into gold-free question/context packets (no model calls)."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from validate_prepared_data import equal, keyed, read_json, read_jsonl, require, sha256


CONTEXT_FIELDS = ("citation_id", "chunk_id", "doc_id", "title", "text")
SOURCE_FIELDS = ("chunk_id", "doc_id", "paragraph_id", "title", "section_name",
                 "source_id", "source_type", "char_start", "char_end", "word_start", "word_end", "text")


def finite_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def load_prepared(root):
    manifest = read_json(root / "manifest.json")
    corpus_hash, queries_hash = sha256(root / "corpus.jsonl"), sha256(root / "queries.jsonl")
    equal(corpus_hash, manifest["output_sha256"]["corpus.jsonl"], "prepared corpus checksum")
    query_manifest = manifest
    metadata_hashes = {"manifest.json": sha256(root / "manifest.json")}
    if manifest["dataset"] == "qasper":
        query_manifest = read_json(root / "evidence_manifest.json")
        for field in ("dataset", "split", "source_sha256"):
            equal(query_manifest[field], manifest[field], f"query manifest {field}")
        equal(query_manifest["input_sha256"]["manifest.json"], metadata_hashes["manifest.json"],
              "query manifest build checksum")
        metadata_hashes["evidence_manifest.json"] = sha256(root / "evidence_manifest.json")
    equal(queries_hash, query_manifest["output_sha256"]["queries.jsonl"], "prepared queries checksum")
    # Deliberately whitelist fields. Do not copy question metadata, arbitrary
    # source metadata, answers, qrels or evidence annotations into model inputs.
    raw_chunks = keyed(read_jsonl(root / "corpus.jsonl"), "chunk_id", "corpus")
    chunks = {}
    for cid, row in raw_chunks.items():
        for field in ("doc_id", "paragraph_id", "text"):
            require(isinstance(row.get(field), str) and bool(row[field].strip()), f"{cid}: invalid {field}")
        require(isinstance(row.get("title", ""), str), f"{cid}: invalid title")
        chunks[cid] = {field: row[field] for field in SOURCE_FIELDS if field in row}
        chunks[cid].setdefault("title", "")
    raw_queries = keyed(read_jsonl(root / "queries.jsonl"), "query_id", "queries")
    queries = {}
    for qid, row in raw_queries.items():
        require(isinstance(row.get("text"), str) and bool(row["text"].strip()), f"{qid}: invalid question")
        queries[qid] = row["text"]
    return manifest, chunks, queries, corpus_hash, queries_hash, metadata_hashes


def load_workload(path, manifest, queries):
    workload = read_json(path)
    for field in ("dataset", "split"):
        equal(workload[field], manifest[field], f"workload {field}")
    require(isinstance(workload.get("workload_id"), str) and bool(workload["workload_id"].strip()),
            "workload_id must be a nonempty string")
    ids = workload.get("query_ids")
    require(isinstance(ids, list) and bool(ids), "workload query_ids must be a nonempty list")
    require(all(isinstance(qid, str) and qid in queries for qid in ids), "Workload contains unknown query IDs")
    require(len(ids) == len(set(ids)), "Workload contains duplicate query IDs")
    # Return only the agreed identity/IDs, never arbitrary workload annotations.
    return {k: workload[k] for k in ("workload_id", "dataset", "split", "query_ids")}


def load_run(path, chunks, queries):
    by_query = defaultdict(list)
    for line_number, row in enumerate(read_jsonl(path), 1):
        require(isinstance(row, dict), f"run:{line_number}: expected a JSON object")
        qid, cid, rank, score = (row.get(k) for k in ("query_id", "chunk_id", "rank", "score"))
        require(isinstance(qid, str) and qid in queries, f"run:{line_number}: unknown query ID")
        require(isinstance(cid, str) and cid in chunks, f"run:{line_number}: unknown chunk ID")
        require(type(rank) is int and rank > 0, f"run:{line_number}: rank must be a positive integer")
        require(finite_number(score), f"run:{line_number}: invalid score")
        if "latency_ms" in row:
            value = row["latency_ms"]
            require(finite_number(value) and value >= 0,
                    f"run:{line_number}: invalid latency")
        require(type(row.get("is_padding", False)) is bool, f"run:{line_number}: is_padding must be boolean")
        by_query[qid].append({"chunk_id": cid, "rank": rank, "score": score,
                              "is_padding": row.get("is_padding", False),
                              "padding_label_present": "is_padding" in row})
    for qid, rows in by_query.items():
        rows.sort(key=lambda r: r["rank"])
        equal([r["rank"] for r in rows], list(range(1, len(rows) + 1)), f"{qid} contiguous unique ranks")
        require(len({r["chunk_id"] for r in rows}) == len(rows), f"{qid}: duplicate ranked chunk IDs")
    return by_query


def verify_run_provenance(run, manifest, corpus_hash, queries_hash, run_manifest=None, index_manifest=None):
    run_hash = sha256(run)
    default_path = run.with_suffix(".manifest.json")
    path = run_manifest or (default_path if default_path.exists() else None)
    hashes, confirmed = {}, set()
    if path:
        metadata = read_json(path)
        hashes["run_manifest"] = sha256(path)
        equal(metadata["output_sha256"][run.name], run_hash, "ranked run checksum")
        for field in ("dataset", "split"):
            if field in metadata:
                equal(metadata[field], manifest[field], f"ranked run {field}")
        query_digest = metadata.get("input_sha256", {}).get("queries.jsonl")
        if query_digest is not None:
            equal(query_digest, queries_hash, "run queries checksum")
            confirmed.add("queries")
        if "corpus_sha256" in metadata:
            equal(metadata["corpus_sha256"], corpus_hash, "run corpus checksum")
            confirmed.add("corpus")
        if index_manifest:
            equal(metadata["input_sha256"][index_manifest.name], sha256(index_manifest),
                  "run/index manifest checksum chain")
            index = read_json(index_manifest)
            equal(index["corpus_sha256"], corpus_hash, "index corpus checksum")
            confirmed.add("corpus")
            hashes["index_manifest"] = sha256(index_manifest)
    else:
        require(index_manifest is None, "An index manifest must be linked from a run manifest")
    missing = sorted({"corpus", "queries"} - confirmed)
    return {"status": "verified" if not missing else "unverified",
            "missing_build_checks": missing, "run_sha256": run_hash, "metadata_sha256": hashes}


def render_context(passages):
    if not passages:
        return ""
    return json.dumps([{k: p[k] for k in CONTEXT_FIELDS} for p in passages], ensure_ascii=False, indent=2)


def select_context(rows, chunks, depth, budget):
    passages, omitted, seen_text = [], [], {}
    blocked = False
    for hit in rows[:depth]:
        cid = hit["chunk_id"]
        source = chunks[cid]
        reason = None
        if hit["is_padding"]:
            reason = "explicit_padding"
        elif source["text"] in seen_text:
            reason = "duplicate_text"
        elif blocked:
            reason = "context_budget"
        else:
            passage = {**source, "citation_id": f"C{len(passages) + 1}", "retrieval_rank": hit["rank"]}
            if len(render_context([*passages, passage])) > budget:
                blocked, reason = True, "context_budget"
            else:
                passages.append(passage)
                seen_text[source["text"]] = cid
        if reason:
            omitted.append({"chunk_id": cid, "rank": hit["rank"], "reason": reason})
    status = ("ready" if passages else "missing_ranking" if not rows
              else "context_limit" if blocked else "empty_context")
    return passages, {"status": status, "retrieved_rows": len(rows),
        "within_depth_rows": min(len(rows), depth), "short_run": len(rows) < depth,
        "outside_depth_rows": max(0, len(rows) - depth), "omitted": omitted,
        "unmarked_zero_score_rows": sum(r["score"] == 0 and not r["padding_label_present"] for r in rows[:depth]),
        "context_characters": len(render_context(passages))}


def prepare_inputs(root, run, workload_path, output, system_id, run_id, depth, budget,
                   run_manifest=None, index_manifest=None):
    require(type(depth) is int and depth > 0, "retrieval-depth must be positive")
    require(type(budget) is int and budget > 0, "context-chars must be positive")
    require(isinstance(system_id, str) and bool(system_id.strip()), "system-id must be nonempty")
    require(isinstance(run_id, str) and bool(run_id.strip()), "run-id must be nonempty")
    manifest_path = output.with_suffix(".manifest.json")
    require(output.suffix == ".jsonl", "Output must end in .jsonl")
    require(not output.exists() and not manifest_path.exists(), "Outputs already exist; choose a new path")
    manifest, chunks, queries, corpus_hash, query_hash, metadata_hashes = load_prepared(root)
    workload = load_workload(workload_path, manifest, queries)
    rankings = load_run(run, chunks, queries)
    provenance = verify_run_provenance(run, manifest, corpus_hash, query_hash, run_manifest, index_manifest)
    settings = {"retrieval_depth": depth, "retrieval_depth_unit": "original ranked chunks before filtering",
                "context_char_budget": budget, "budget_unit": "Unicode characters in exact rendered context",
                "ordering": "ascending original rank", "deduplication": "exact text; first rank wins",
                "budget_policy": "whole-chunk prefix after padding/deduplication; stop at first overflow",
                "padding_policy": "drop only rows explicitly marked is_padding=true",
                "citation_labels": "C1, C2, ... in supplied context order"}
    packets = []
    for qid in workload["query_ids"]:
        passages, selection = select_context(rankings.get(qid, []), chunks, depth, budget)
        packets.append({"schema_version": 1, "dataset": manifest["dataset"], "split": manifest["split"],
            "workload_id": workload["workload_id"], "query_id": qid, "system_id": system_id, "run_id": run_id,
            "context_status": selection["status"], "run_provenance": provenance["status"],
            "model_input": {"question": queries[qid], "context": render_context(passages)},
            "supplied_context": passages, "selection": selection})
    result = {"schema_version": 1, "artifact": "generation_inputs", "dataset": manifest["dataset"],
        "split": manifest["split"], "workload_id": workload["workload_id"], "query_ids": workload["query_ids"],
        "system_id": system_id, "run_id": run_id, "settings": settings, "run_provenance": provenance,
        "input_sha256": {"corpus.jsonl": corpus_hash, "queries.jsonl": query_hash,
                          "ranked_run": provenance["run_sha256"], "workload": sha256(workload_path), **metadata_hashes},
        "counts": {"queries": len(packets), "context_status": dict(Counter(p["context_status"] for p in packets)),
                   "queries_with_unmarked_zero_scores": sum(p["selection"]["unmarked_zero_score_rows"] > 0 for p in packets)},
        "stage": "development; QA workload/settings/scoring contract not frozen"}
    # Validate every input and assemble every packet before creating output files.
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        for packet in packets:
            file.write(json.dumps(packet, ensure_ascii=False) + "\n")
    result["output_sha256"] = {output.name: sha256(output)}
    with manifest_path.open("x", encoding="utf-8") as file:
        file.write(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True, help="JSON workload_id/dataset/split/query_ids")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--system-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--retrieval-depth", type=int, required=True)
    parser.add_argument("--context-chars", type=int, required=True)
    parser.add_argument("--run-manifest", type=Path, help="Defaults to the run's sibling .manifest.json when present")
    parser.add_argument("--index-manifest", type=Path, help="Complete the corpus checksum chain for existing retrievers")
    args = parser.parse_args()
    try:
        result = prepare_inputs(args.processed_dir, args.run, args.workload, args.output, args.system_id,
                                args.run_id, args.retrieval_depth, args.context_chars,
                                args.run_manifest, args.index_manifest)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(result["counts"], indent=2))


if __name__ == "__main__":
    main()
