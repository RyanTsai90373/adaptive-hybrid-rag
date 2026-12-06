"""Retrieve top-K chunks per query from a normalized BGE-M3 FAISS index.

All inputs are validated before any output is written (audit items A1/A3/A6):
positive depth no larger than the index, matching index/ID counts, unique IDs,
nonempty query text, no silently truncated queries, embedding dimension equal to
the index dimension, and valid unique FAISS neighbors. A failed run removes its
partial output so the path can be reused.
"""
import argparse
import hashlib
import json
import math
import platform
import statistics
import time
from pathlib import Path


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def nearest_rank(sorted_values, fraction):
    """Nearest-rank percentile, the estimator shared with the other timing scripts."""
    return sorted_values[max(math.ceil(fraction * len(sorted_values)) - 1, 0)]


def validate_index(chunk_ids, ntotal, top_k):
    if not isinstance(chunk_ids, list) or not chunk_ids:
        raise ValueError("chunk_ids.json must be a nonempty list")
    if len(chunk_ids) != ntotal:
        raise ValueError(f"index has {ntotal} vectors but chunk_ids.json has {len(chunk_ids)} IDs")
    if len(set(chunk_ids)) != len(chunk_ids) or not all(isinstance(c, str) and c for c in chunk_ids):
        raise ValueError("chunk IDs must be unique nonempty strings")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top-k must be a positive integer")
    if top_k > ntotal:
        raise ValueError(f"top-k {top_k} exceeds the {ntotal} indexed chunks")


def validate_queries(queries):
    if not queries:
        raise ValueError("queries.jsonl has no queries")
    seen = set()
    for query in queries:
        query_id, text = query.get("query_id"), query.get("text")
        if not isinstance(query_id, str) or not query_id:
            raise ValueError("every query needs a nonempty string query_id")
        if query_id in seen:
            raise ValueError(f"duplicate query_id {query_id}")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"query {query_id} has empty text")
        seen.add(query_id)


def check_query_lengths(queries, tokenizer, max_tokens):
    """Refuse to run when any query would be truncated by the encoder."""
    longest = 0
    for query in queries:
        count = len(tokenizer(query["text"], truncation=False)["input_ids"])
        if count > max_tokens:
            raise ValueError(f"query {query['query_id']} has {count} tokens, exceeds {max_tokens}")
        longest = max(longest, count)
    return longest


def validate_neighbors(scores, rows, top_k, count):
    """Return (score, row) pairs, rejecting FAISS sentinels, duplicates and non-finite scores."""
    rows, scores = [int(r) for r in rows], [float(s) for s in scores]
    if len(rows) != top_k or len(scores) != top_k:
        raise ValueError("FAISS returned the wrong number of neighbors")
    if any(r < 0 or r >= count for r in rows):
        raise ValueError("FAISS returned an invalid neighbor (e.g. -1 sentinel)")
    if len(set(rows)) != len(rows):
        raise ValueError("FAISS returned duplicate neighbors")
    if not all(math.isfinite(s) for s in scores):
        raise ValueError("FAISS returned a non-finite score")
    return list(zip(scores, rows))


def model_revision(model):
    """Resolved Hugging Face commit of the loaded weights, if the libraries expose it."""
    try:
        commit = getattr(model[0].auto_model.config, "_commit_hash", None)
    except (AttributeError, IndexError, TypeError):
        commit = None
    if not commit:  # transformers 5 no longer sets _commit_hash; sentence-transformers keeps it here
        commit = getattr(getattr(model, "model_card_data", None), "base_model_revision", None)
    return commit


def main():
    parser = argparse.ArgumentParser(description="Retrieve top-K chunks for each query from a dense index.")
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--processed-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Run file (.jsonl)")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--device", help="Default: sentence-transformers' automatic choice")
    parser.add_argument("--revision", help="Pin the Hugging Face model revision (commit hash)")
    args = parser.parse_args()

    manifest_path = args.output.with_suffix(".manifest.json")
    if args.output.exists() or manifest_path.exists():
        parser.error("Run outputs already exist; choose a new output path")

    # Import torch (via sentence-transformers) before FAISS: the reverse order can segfault
    # on macOS when both bundle their own OpenMP runtime.
    from sentence_transformers import SentenceTransformer
    import faiss

    index_manifest_path = args.index_dir / "dense_index_manifest.json"
    index_manifest = json.loads(index_manifest_path.read_text(encoding="utf-8"))
    if sha256(args.processed_dir / "corpus.jsonl") != index_manifest["corpus_sha256"]:
        parser.error("The index was built from a different corpus.jsonl")
    for name, digest in index_manifest["output_sha256"].items():
        if sha256(args.index_dir / name) != digest:
            parser.error(f"{name} differs from the index manifest")
    index = faiss.read_index(str(args.index_dir / "index.faiss"))
    chunk_ids = json.loads((args.index_dir / "chunk_ids.json").read_text(encoding="utf-8"))
    queries = list(read_jsonl(args.processed_dir / "queries.jsonl"))
    try:
        validate_index(chunk_ids, index.ntotal, args.top_k)
        validate_queries(queries)
    except ValueError as error:
        parser.error(str(error))

    dtype = index_manifest.get("model_dtype", "float32")
    model = SentenceTransformer(index_manifest["model"], device=args.device, revision=args.revision,
                                model_kwargs={"dtype": dtype})
    dimension = model.get_embedding_dimension() if hasattr(model, "get_embedding_dimension") else model.get_sentence_embedding_dimension()
    if dimension != index.d:
        parser.error(f"model embedding dimension {dimension} != index dimension {index.d}")
    try:
        longest_query = check_query_lengths(queries, model.tokenizer, model.max_seq_length)
    except ValueError as error:
        parser.error(str(error))
    # Warm up so model loading and kernel compilation are not charged to the first query.
    model.encode(["warm-up query"], normalize_embeddings=True)

    latencies = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with args.output.open("x", encoding="utf-8") as file:
            for query in queries:
                # Latency covers query encoding and index search, one query at a time.
                start = time.perf_counter()
                vector = model.encode([query["text"]], normalize_embeddings=True, convert_to_numpy=True)
                scores, rows = index.search(vector.astype("float32"), args.top_k)
                latency_ms = (time.perf_counter() - start) * 1000
                neighbors = validate_neighbors(scores[0], rows[0], args.top_k, len(chunk_ids))
                latencies.append(latency_ms)
                for rank, (score, row) in enumerate(neighbors, start=1):
                    file.write(json.dumps({"query_id": query["query_id"], "chunk_id": chunk_ids[row],
                                           "rank": rank, "score": round(score, 6),
                                           "latency_ms": round(latency_ms, 3)}) + "\n")
    except BaseException:
        args.output.unlink(missing_ok=True)
        raise

    import sentence_transformers
    import torch
    latencies.sort()
    result = {
        "schema_version": 2, "retriever": "dense", "model": index_manifest["model"],
        "model_revision": model_revision(model), "requested_revision": args.revision,
        "index_build_revision": index_manifest.get("model_revision", "not recorded"),
        "model_dtype": dtype, "device": str(model.device), "query_batch_size": 1,
        "max_query_tokens": longest_query, "max_seq_length": model.max_seq_length,
        "split": index_manifest["split"], "top_k": args.top_k,
        "counts": {"queries": len(queries), "indexed_chunks": index.ntotal},
        "latency_ms": {"estimator": "nearest-rank, one observation per query",
                       "mean": round(statistics.mean(latencies), 3),
                       "p50": round(nearest_rank(latencies, 0.50), 3),
                       "p95": round(nearest_rank(latencies, 0.95), 3)},
        "environment": {"python": platform.python_version(), "machine": platform.machine(),
                        "torch": torch.__version__, "sentence_transformers": sentence_transformers.__version__,
                        "faiss": faiss.__version__},
        "input_sha256": {"queries.jsonl": sha256(args.processed_dir / "queries.jsonl"),
                         "dense_index_manifest.json": sha256(index_manifest_path)},
        "output_sha256": {args.output.name: sha256(args.output)},
    }
    manifest_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
