"""Verify online timing checksum, query coverage, stage sums and statistics."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from benchmark_online_member2 import read_jsonl, sha256, stats


def verify(timings, queries):
    manifest = json.loads(timings.with_suffix(".manifest.json").read_text())
    if manifest["output_sha256"] != sha256(timings) or manifest["queries_sha256"] != sha256(queries):
        raise ValueError("Timing or query checksum mismatch")
    query_rows = list(read_jsonl(queries))
    query_ids = {row["query_id"] for row in query_rows}
    if not query_ids or len(query_ids) != len(query_rows):
        raise ValueError("Empty or duplicate query IDs")
    values = defaultdict(dict)
    stages = ("bm25_ms", "dense_ms", "fusion_ms", "retrieval_fusion_ms")
    for row in read_jsonl(timings):
        trial, query = row["trial"], row["query_id"]
        if isinstance(trial, bool) or not isinstance(trial, int) or trial not in range(1, manifest["trials"] + 1):
            raise ValueError("Invalid trial")
        if query not in query_ids or query in values[trial]:
            raise ValueError("Unknown or duplicate query")
        for name in stages:
            value = row[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError("Invalid latency")
        if not math.isclose(sum(row[name] for name in stages[:3]), row[stages[3]], rel_tol=1e-12, abs_tol=1e-9):
            raise ValueError("Stage times do not sum to retrieval/fusion time")
        values[trial][query] = row[stages[3]]
    if set(values) != set(range(1, manifest["trials"] + 1)):
        raise ValueError("Missing trials")
    for trial, rows in values.items():
        if set(rows) != query_ids:
            raise ValueError("Missing queries")
        recomputed = stats(rows.values())
        expected = manifest["trial_summaries"][trial - 1]
        for key, value in recomputed.items():
            if not math.isclose(value, expected[key], rel_tol=1e-12, abs_tol=1e-9):
                raise ValueError(f"Summary mismatch for trial {trial}: {key}")
    return {"trials": len(values), "queries_per_trial": len(query_ids),
            "verified_records": sum(map(len, values.values()))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timings", type=Path)
    parser.add_argument("queries", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.timings, args.queries), indent=2))
