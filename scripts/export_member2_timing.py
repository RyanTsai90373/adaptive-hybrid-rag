"""Export compact per-query stage timings and checksummed run provenance."""
import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path, help="new directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    provenance = []
    count = 0
    with (args.output / "per-query.jsonl.gz").open("xb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as compressed:
            for dataset in ("scifact-test", "qasper-dev"):
                trials = sorted((args.root / dataset).glob("trial-*"))
                if not trials:
                    raise ValueError(f"Missing trials for {dataset}")
                for trial in trials:
                    for system in ("bm25", "dense-bge-m3", "rrf"):
                        path = trial / (system + ".jsonl")
                        manifest = json.loads(path.with_suffix(".manifest.json").read_text())
                        actual_hash = digest(path)
                        if manifest["output_sha256"][path.name] != actual_hash:
                            raise ValueError(f"Run checksum mismatch: {path}")
                        seen = {}
                        with path.open() as handle:
                            for line in handle:
                                row = json.loads(line)
                                query_id, latency = row["query_id"], row["latency_ms"]
                                if query_id in seen:
                                    if seen[query_id] != latency:
                                        raise ValueError(f"Inconsistent latency for {query_id}")
                                    continue
                                seen[query_id] = latency
                                record = {"dataset_split": dataset, "trial": trial.name,
                                          "system": system, "query_id": query_id,
                                          "latency_ms": latency}
                                compressed.write((json.dumps(record, separators=(",", ":")) + "\n").encode())
                                count += 1
                        provenance.append({"dataset_split": dataset, "trial": trial.name,
                                           "system": system, "queries": len(seen),
                                           "run_sha256": actual_hash, "run_manifest": manifest})
    for name in ("environment-start.txt", "environment-addendum.txt", "environment-end.txt", "summary.json"):
        path = args.root / name
        if path.exists():
            shutil.copyfile(path, args.output / name)
    metadata = {"schema_version": 1, "records": count, "run_provenance": provenance,
                "per_query_sha256": digest(args.output / "per-query.jsonl.gz")}
    (args.output / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"records": count, "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
