"""Fuse verified BM25 and dense run files using reciprocal rank fusion."""
import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_run(path, expected_queries, chunks, sparse=False):
    rankings = defaultdict(list)
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            query, chunk, rank, score = (row.get(k) for k in ("query_id", "chunk_id", "rank", "score"))
            if query not in expected_queries or chunk not in chunks:
                raise ValueError("unknown query or chunk in " + str(path))
            if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1 or isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
                raise ValueError("invalid rank or score in " + str(path))
            rankings[query].append(row)
    if set(rankings) != expected_queries:
        raise ValueError("run query set does not match prepared queries")
    for rows in rankings.values():
        rows.sort(key=lambda row: row["rank"])
        if [r["rank"] for r in rows] != list(range(1, len(rows) + 1)) or len({r["chunk_id"] for r in rows}) != len(rows):
            raise ValueError("duplicate chunks or non-contiguous ranks")
        if sparse:
            for row in rows:
                if "is_padding" not in row:
                    raise ValueError("BM25 run lacks explicit is_padding; regenerate it")
                if not isinstance(row["is_padding"], bool):
                    raise ValueError("invalid padding flag")
    return rankings


def fuse(sparse, dense, k, depth, output_depth):
    scores = defaultdict(float)
    for rows, skip_padding in ((sparse, True), (dense, False)):
        for row in rows[:depth]:
            if skip_padding and row["is_padding"]:
                continue
            scores[row["chunk_id"]] += 1.0 / (k + row["rank"])
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:output_depth]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("processed-dir", "bm25-run", "dense-run", "bm25-index-manifest", "dense-index-manifest", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--k", type=int, default=60)
    p.add_argument("--input-depth", type=int, default=100)
    p.add_argument("--output-depth", type=int, default=100)
    a = p.parse_args()
    if a.k < 0 or a.input_depth < 1 or a.output_depth < 1:
        p.error("k must be nonnegative and depths positive")
    out_manifest = a.output.with_suffix(".manifest.json")
    if a.output.exists() or out_manifest.exists():
        p.error("output already exists")
    try:
        corpus = a.processed_dir / "corpus.jsonl"
        query_path = a.processed_dir / "queries.jsonl"
        def read(path):
            return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        chunk_rows, query_rows = read(corpus), read(query_path)
        chunks = {r["chunk_id"] for r in chunk_rows}
        queries = {r["query_id"] for r in query_rows}
        if not chunks or not queries or len(chunks) != len(chunk_rows) or len(queries) != len(query_rows):
            raise ValueError("empty or duplicate prepared IDs")
        corpus_hash, query_hash = digest(corpus), digest(query_path)
        for run, index_path in ((a.bm25_run, a.bm25_index_manifest), (a.dense_run, a.dense_index_manifest)):
            manifest = json.loads(run.with_suffix(".manifest.json").read_text())
            index = json.loads(index_path.read_text())
            if index["corpus_sha256"] != corpus_hash or manifest["input_sha256"]["queries.jsonl"] != query_hash or manifest["output_sha256"][run.name] != digest(run):
                raise ValueError("run or corpus checksum mismatch")
            if manifest["input_sha256"].get(index_path.name) != digest(index_path):
                raise ValueError("index manifest checksum mismatch")
        sparse = load_run(a.bm25_run, queries, chunks, True)
        dense = load_run(a.dense_run, queries, chunks)
        if any(len(rows) < a.input_depth for runs in (sparse, dense) for rows in runs.values()):
            raise ValueError("input depth exceeds a query's run depth")
    except (ValueError, KeyError, OSError, json.JSONDecodeError) as exc:
        p.error(str(exc))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    timings = []
    with a.output.open("x", encoding="utf-8") as out:
        for query in sorted(queries):
            start = time.perf_counter()
            ranked = fuse(sparse[query], dense[query], a.k, a.input_depth, a.output_depth)
            elapsed = (time.perf_counter() - start) * 1000
            timings.append(elapsed)
            for rank, (chunk, score) in enumerate(ranked, 1):
                out.write(json.dumps(dict(query_id=query, chunk_id=chunk, rank=rank, score=score, latency_ms=elapsed)) + "\n")
    manifest = {"retriever": "rrf", "corpus_sha256": corpus_hash, "input_sha256": {"queries.jsonl": query_hash, "bm25_run": digest(a.bm25_run), "dense_run": digest(a.dense_run)}, "output_sha256": {a.output.name: digest(a.output)}, "k": a.k, "input_depth": a.input_depth, "output_depth": a.output_depth, "padding_policy": "exclude marked BM25 padding", "latency_scope": "offline fusion only; excludes retrieval and file loading", "mean_fusion_ms": sum(timings) / len(timings)}
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
