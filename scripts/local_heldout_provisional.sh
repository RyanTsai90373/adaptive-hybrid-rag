#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

python3 scripts/build_bm25_index.py --processed-dir data/processed/scifact/test --output-dir data/indexes/scifact-test-bm25
python3 scripts/reuse_dense_index.py --source-index data/indexes/scifact-train-bge-m3-fp16-mps --processed-dir data/processed/scifact/test --output-dir data/indexes/scifact-test-bge-m3-fp16-mps
.venv/bin/python scripts/bm25_retrieve.py --processed-dir data/processed/scifact/test --index-dir data/indexes/scifact-test-bm25 --output runs/scifact-test-provisional/bm25.jsonl
.venv/bin/python scripts/dense_retrieve.py --processed-dir data/processed/scifact/test --index-dir data/indexes/scifact-test-bge-m3-fp16-mps --output runs/scifact-test-provisional/dense-bge-m3.jsonl --device mps
python3 scripts/rrf_retrieve.py --processed-dir data/processed/scifact/test --bm25-run runs/scifact-test-provisional/bm25.jsonl --dense-run runs/scifact-test-provisional/dense-bge-m3.jsonl --bm25-index-manifest data/indexes/scifact-test-bm25/bm25_index_manifest.json --dense-index-manifest data/indexes/scifact-test-bge-m3-fp16-mps/dense_index_manifest.json --output runs/scifact-test-provisional/rrf.jsonl --k 60 --input-depth 100 --output-depth 100
python3 scripts/verify_rrf_run.py --processed-dir data/processed/scifact/test --run-dir runs/scifact-test-provisional

python3 scripts/build_bm25_index.py --processed-dir data/processed/qasper/dev --output-dir data/indexes/qasper-dev-bm25
.venv/bin/python scripts/build_dense_index.py --processed-dir data/processed/qasper/dev --output-dir data/indexes/qasper-dev-bge-m3-fp16-mps --device mps --batch-size 1 --model-dtype float16
.venv/bin/python scripts/bm25_retrieve.py --processed-dir data/processed/qasper/dev --index-dir data/indexes/qasper-dev-bm25 --output runs/qasper-dev-provisional/bm25.jsonl
.venv/bin/python scripts/dense_retrieve.py --processed-dir data/processed/qasper/dev --index-dir data/indexes/qasper-dev-bge-m3-fp16-mps --output runs/qasper-dev-provisional/dense-bge-m3.jsonl --device mps
python3 scripts/rrf_retrieve.py --processed-dir data/processed/qasper/dev --bm25-run runs/qasper-dev-provisional/bm25.jsonl --dense-run runs/qasper-dev-provisional/dense-bge-m3.jsonl --bm25-index-manifest data/indexes/qasper-dev-bm25/bm25_index_manifest.json --dense-index-manifest data/indexes/qasper-dev-bge-m3-fp16-mps/dense_index_manifest.json --output runs/qasper-dev-provisional/rrf.jsonl --k 60 --input-depth 100 --output-depth 100
python3 scripts/verify_rrf_run.py --processed-dir data/processed/qasper/dev --run-dir runs/qasper-dev-provisional
