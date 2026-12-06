"""Summarize repeated stage timings and compare ranked outputs, excluding latency."""
import argparse
import itertools
import json
import statistics
from pathlib import Path


def rows(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            yield (row["query_id"], row["rank"], row["chunk_id"], row["score"],
                   row.get("is_padding"))


def compare(left, right):
    counts = {"rows": 0, "identity_mismatches": 0, "score_mismatches": 0}
    for first, second in itertools.zip_longest(rows(left), rows(right)):
        if first is None or second is None:
            raise ValueError(f"Unequal row counts: {left}, {right}")
        counts["rows"] += 1
        if (first[0], first[1], first[2], first[4]) != (second[0], second[1], second[2], second[4]):
            counts["identity_mismatches"] += 1
        if first[3] != second[3]:
            counts["score_mismatches"] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    output = {"estimator": "per-trial nearest-rank percentiles; median across trials",
              "datasets": {}}
    for dataset in ("scifact-test", "qasper-dev"):
        trials = sorted((args.root / dataset).glob("trial-*"))
        if not trials:
            parser.error(f"No trials found for {dataset}")
        data = {}
        for name in ("bm25", "dense-bge-m3", "rrf"):
            measurements = []
            for trial in trials:
                summaries = json.loads((trial / "timing-summary.json").read_text())
                target = str(trial / (name + ".jsonl"))
                measurements.append(summaries[target])
            if len({m["queries"] for m in measurements}) != 1:
                raise ValueError(f"Unequal query counts for {dataset}/{name}")
            data[name] = {"queries": measurements[0]["queries"], "trials": measurements,
                          "median_of_trial_mean_ms": statistics.median(m["mean_ms"] for m in measurements),
                          "median_of_trial_p50_ms": statistics.median(m["p50_ms"] for m in measurements),
                          "median_of_trial_p95_ms": statistics.median(m["p95_ms"] for m in measurements),
                          "comparisons_to_trial_1": [compare(trials[0] / (name + ".jsonl"),
                                                              trial / (name + ".jsonl"))
                                                     for trial in trials[1:]]}
        output["datasets"][dataset] = data
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
