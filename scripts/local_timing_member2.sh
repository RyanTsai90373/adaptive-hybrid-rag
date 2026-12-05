#!/bin/bash
# Development-only, sequential same-Mac runs; no ground truth is read.
set -euo pipefail
cd "$(dirname "$0")/.."
output_root="runs/local-timing-member2-v1"
if [ -e "$output_root" ]; then
  echo "Output exists; choose a new output_root in this script before rerunning." >&2
  exit 1
fi
mkdir -p "$output_root"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for dataset in scifact qasper; do
  processed="data/processed/$dataset/train"
  bm25_index="data/indexes/$dataset-train-bm25"
  dense_index="data/indexes/$dataset-train-bge-m3-fp16-mps"
  run="$output_root/$dataset-train"
  mkdir -p "$run"
  .venv/bin/python scripts/bm25_retrieve.py --processed-dir "$processed" --index-dir "$bm25_index" --output "$run/bm25.jsonl" --top-k 100
  .venv/bin/python scripts/dense_retrieve.py --processed-dir "$processed" --index-dir "$dense_index" --output "$run/dense-bge-m3.jsonl" --device mps --top-k 100
  python3 scripts/rrf_retrieve.py --processed-dir "$processed" --bm25-run "$run/bm25.jsonl" --dense-run "$run/dense-bge-m3.jsonl" --bm25-index-manifest "$bm25_index/bm25_index_manifest.json" --dense-index-manifest "$dense_index/dense_index_manifest.json" --output "$run/rrf.jsonl" --k 60 --input-depth 100 --output-depth 100
  python3 scripts/verify_rrf_run.py --processed-dir "$processed" --run-dir "$run"
done
