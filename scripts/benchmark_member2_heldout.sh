#!/bin/bash
# Sequential, full held-out runs on the local Mac. Never overwrite existing output.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "$#" -ne 2 ] || ! [[ "$2" =~ ^[1-9][0-9]*$ ]]; then
  echo "Usage: $0 NEW_OUTPUT_DIRECTORY REPEATS" >&2
  exit 2
fi
output_root="$1"
repeats="$2"
if [ -e "$output_root" ]; then
  echo "Output already exists: $output_root" >&2
  exit 1
fi
mkdir -p "$output_root"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
{
  date -u '+start_utc=%Y-%m-%dT%H:%M:%SZ'
  printf 'repeats=%s\n' "$repeats"
  git rev-parse HEAD
  git status --short
  sw_vers
  sysctl machdep.cpu.brand_string hw.memsize vm.swapusage
  .venv/bin/python --version
  .venv/bin/python -m pip freeze
  shasum -a 256 scripts/bm25_retrieve.py scripts/dense_retrieve.py scripts/rrf_retrieve.py scripts/verify_rrf_run.py scripts/summarize_local_timing.py
  if [ -f "$HOME/.cache/huggingface/hub/models--BAAI--bge-m3/refs/main" ]; then
    printf 'cached_bge_m3_main_revision='
    cat "$HOME/.cache/huggingface/hub/models--BAAI--bge-m3/refs/main"
    printf '\n'
  fi
  printf '%s\n' 'thread settings: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1'
  printf '%s\n' 'offline model: HF_HUB_OFFLINE=1; tokenizers parallelism disabled'
} > "$output_root/environment-start.txt" 2>&1

for dataset in scifact qasper; do
  if [ "$dataset" = scifact ]; then split=test; else split=dev; fi
  processed="data/processed/$dataset/$split"
  bm25_index="data/indexes/$dataset-$split-bm25"
  dense_index="data/indexes/$dataset-$split-bge-m3-fp16-mps"
  for ((trial=1; trial<=repeats; trial++)); do
    run="$output_root/$dataset-$split/trial-$trial"
    mkdir -p "$run"
    echo "$(date -u '+%Y-%m-%dT%H:%M:%SZ') $dataset $split trial $trial starting"
    .venv/bin/python scripts/bm25_retrieve.py --processed-dir "$processed" --index-dir "$bm25_index" --output "$run/bm25.jsonl" --top-k 100 > "$run/bm25.log" 2>&1
    .venv/bin/python scripts/dense_retrieve.py --processed-dir "$processed" --index-dir "$dense_index" --output "$run/dense-bge-m3.jsonl" --device mps --top-k 100 > "$run/dense.log" 2>&1
    .venv/bin/python scripts/rrf_retrieve.py --processed-dir "$processed" --bm25-run "$run/bm25.jsonl" --dense-run "$run/dense-bge-m3.jsonl" --bm25-index-manifest "$bm25_index/bm25_index_manifest.json" --dense-index-manifest "$dense_index/dense_index_manifest.json" --output "$run/rrf.jsonl" --k 60 --input-depth 100 --output-depth 100 > "$run/rrf.log" 2>&1
    .venv/bin/python scripts/verify_rrf_run.py --processed-dir "$processed" --run-dir "$run" > "$run/verification.log" 2>&1
    .venv/bin/python scripts/summarize_local_timing.py "$run/bm25.jsonl" "$run/dense-bge-m3.jsonl" "$run/rrf.jsonl" > "$run/timing-summary.json"
    echo "$(date -u '+%Y-%m-%dT%H:%M:%SZ') $dataset $split trial $trial verified"
  done
done
{
  date -u '+end_utc=%Y-%m-%dT%H:%M:%SZ'
  sysctl vm.swapusage
} > "$output_root/environment-end.txt" 2>&1
