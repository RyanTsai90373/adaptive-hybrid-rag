"""Measure warm in-process BM25 + dense + RRF latency over every query.

This is retrieval through fusion, not generation or service/network latency.
The existing baseline RRF ranks and scores are checked for every query.
"""
import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

from bm25_retrieve import tokenize, top_ranked_documents
from rrf_retrieve import fuse


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def load_reference(path, query_ids):
    rankings = {}
    for row in read_jsonl(path):
        query_id = row["query_id"]
        if query_id not in query_ids:
            raise ValueError(f"Unknown query in reference: {query_id}")
        ranking = rankings.setdefault(query_id, [])
        if row["rank"] != len(ranking) + 1:
            raise ValueError(f"Invalid reference rank for {query_id}")
        ranking.append((row["chunk_id"], row["score"]))
    if set(rankings) != query_ids:
        raise ValueError("Reference query coverage differs")
    return rankings


def assert_same_ranking(query_id, actual, expected):
    if len(actual) != len(expected):
        raise ValueError(f"Ranking length differs for {query_id}")
    for (a_id, a_score), (e_id, e_score) in zip(actual, expected):
        if a_id != e_id or not math.isclose(a_score, e_score, rel_tol=1e-12):
            raise ValueError(f"Ranking differs for {query_id}")


def stats(values):
    values = sorted(values)
    return {"queries": len(values), "mean_ms": statistics.mean(values),
            "p50_ms": values[math.ceil(.50 * len(values)) - 1],
            "p95_ms": values[math.ceil(.95 * len(values)) - 1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("processed-dir", "bm25-index", "dense-index", "reference", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--revision", required=True, help="Pinned cached BGE-M3 revision")
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("trials must be positive")
    manifest_path = args.output.with_suffix(".manifest.json")
    if args.output.exists() or manifest_path.exists():
        parser.error("Choose a new output path")

    import faiss
    from sentence_transformers import SentenceTransformer

    corpus, query_file = args.processed_dir / "corpus.jsonl", args.processed_dir / "queries.jsonl"
    sparse_manifest_path = args.bm25_index / "bm25_index_manifest.json"
    dense_manifest_path = args.dense_index / "dense_index_manifest.json"
    sparse_meta = json.loads(sparse_manifest_path.read_text())
    dense_meta = json.loads(dense_manifest_path.read_text())
    reference_meta = json.loads(args.reference.with_suffix(".manifest.json").read_text())
    corpus_hash, query_hash = sha256(corpus), sha256(query_file)
    if (sparse_meta["corpus_sha256"] != corpus_hash or dense_meta["corpus_sha256"] != corpus_hash
            or reference_meta["corpus_sha256"] != corpus_hash
            or reference_meta["input_sha256"]["queries.jsonl"] != query_hash
            or reference_meta["output_sha256"][args.reference.name] != sha256(args.reference)):
        raise ValueError("Corpus, queries, index or reference checksum mismatch")
    for directory, meta in ((args.bm25_index, sparse_meta), (args.dense_index, dense_meta)):
        for name, expected in meta["output_sha256"].items():
            if sha256(directory / name) != expected:
                raise ValueError(f"Index checksum mismatch: {directory / name}")
    sparse_index = json.loads((args.bm25_index / "bm25_index.json").read_text())
    sparse_ids = json.loads((args.bm25_index / "chunk_ids.json").read_text())
    dense_ids = json.loads((args.dense_index / "chunk_ids.json").read_text())
    dense_index = faiss.read_index(str(args.dense_index / "index.faiss"))
    if len(sparse_ids) != len(sparse_index["document_lengths"]) or dense_index.ntotal != len(dense_ids):
        raise ValueError("Index and ID counts differ")
    queries = list(read_jsonl(query_file))
    query_ids = {q["query_id"] for q in queries}
    if not queries or len(query_ids) != len(queries) or any(not q["text"].strip() for q in queries):
        raise ValueError("Empty or duplicate query")
    reference = load_reference(args.reference, query_ids)
    zero_order = sorted(range(len(sparse_ids)), key=lambda i: sparse_ids[i])
    model = SentenceTransformer(dense_meta["model"], revision=args.revision, device="mps",
                                model_kwargs={"dtype": dense_meta.get("model_dtype", "float32")})
    model.encode(["warm-up query"], normalize_embeddings=True)
    # Warm BM25 and the shared fusion code outside measured queries.
    top_ranked_documents(tokenize("warm-up query"), sparse_index, sparse_ids, 100, zero_order)
    fuse([], [], 60, 100, 100)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    trial_summaries = []
    with args.output.open("x", encoding="utf-8") as output:
        for trial in range(1, args.trials + 1):
            times = []
            for number, query in enumerate(queries, 1):
                start = time.perf_counter_ns()
                sparse = top_ranked_documents(tokenize(query["text"]), sparse_index, sparse_ids, 100, zero_order)
                sparse_rows = [{"chunk_id": sparse_ids[i], "rank": rank, "is_padding": score == 0.0}
                               for rank, (i, score) in enumerate(sparse, 1)]
                after_sparse = time.perf_counter_ns()
                vector = model.encode([query["text"]], normalize_embeddings=True, convert_to_numpy=True)
                _, neighbors = dense_index.search(vector, 100)
                if any(i < 0 or i >= len(dense_ids) for i in neighbors[0]):
                    raise ValueError("Invalid FAISS neighbor")
                dense_rows = [{"chunk_id": dense_ids[i], "rank": rank}
                              for rank, i in enumerate(neighbors[0], 1)]
                after_dense = time.perf_counter_ns()
                actual = fuse(sparse_rows, dense_rows, 60, 100, 100)
                end = time.perf_counter_ns()
                assert_same_ranking(query["query_id"], actual, reference[query["query_id"]])
                ms = (end - start) / 1e6
                times.append(ms)
                output.write(json.dumps({"trial": trial, "query_id": query["query_id"],
                                         "bm25_ms": (after_sparse - start) / 1e6,
                                         "dense_ms": (after_dense - after_sparse) / 1e6,
                                         "fusion_ms": (end - after_dense) / 1e6,
                                         "retrieval_fusion_ms": ms}) + "\n")
                if number % 100 == 0 or number == len(queries):
                    print(f"trial {trial}: {number}/{len(queries)} verified", flush=True)
            trial_summaries.append(stats(times))
    manifest = {"scope": "warm in-process BM25 + dense query encoding and FAISS + RRF; excludes initialization, writing, generation, and network",
                "dataset": dense_meta["dataset"], "split": dense_meta["split"], "trials": args.trials,
                "query_model": dense_meta["model"], "query_model_revision": args.revision,
                "index_model_revision": "not recorded at index creation", "device": str(model.device),
                "dtype": dense_meta.get("model_dtype", "float32"), "batch_size": 1,
                "input_depth": 100, "output_depth": 100, "rrf_k": 60,
                "corpus_sha256": corpus_hash, "queries_sha256": query_hash,
                "bm25_index_manifest_sha256": sha256(sparse_manifest_path),
                "dense_index_manifest_sha256": sha256(dense_manifest_path),
                "reference_rrf_sha256": sha256(args.reference), "output_sha256": sha256(args.output),
                "rank_validation": "every query and trial matched reference chunk IDs, ranks, and RRF scores",
                "trial_summaries": trial_summaries,
                "median_trial_mean_ms": statistics.median(t["mean_ms"] for t in trial_summaries),
                "median_trial_p50_ms": statistics.median(t["p50_ms"] for t in trial_summaries),
                "median_trial_p95_ms": statistics.median(t["p95_ms"] for t in trial_summaries)}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
