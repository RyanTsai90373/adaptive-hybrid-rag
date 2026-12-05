#!/bin/bash
#SBATCH --job-name=cs6400-member2
#SBATCH --account=ece
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=nvidia-gpu&cuda13
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=pace-member2-%j.log
set -euo pipefail
module load python/3.11.9
test -d .pace-venv || python -m venv .pace-venv
source .pace-venv/bin/activate
python -c 'import faiss, sentence_transformers' || python -m pip install 'numpy==2.4.6' 'faiss-cpu==1.15.1' 'sentence-transformers==6.2.0'
export HF_HOME="$PWD/.hf-cache"
for dataset in scifact qasper; do
  processed="data/processed/${dataset}/train"
  dense_index="data/indexes/${dataset}-train-bge-m3"
  bm25_index="data/indexes/${dataset}-train-bm25"
  run="runs/${dataset}-train"
  python scripts/build_dense_index.py --processed-dir "$processed" --output-dir "$dense_index" --batch-size 8 --device cuda
  python scripts/dense_retrieve.py --processed-dir "$processed" --index-dir "$dense_index" --output "$run/dense-bge-m3.jsonl" --device cuda
  python scripts/rrf_retrieve.py --processed-dir "$processed" --bm25-run "$run/bm25.jsonl" --dense-run "$run/dense-bge-m3.jsonl" --bm25-index-manifest "$bm25_index/bm25_index_manifest.json" --dense-index-manifest "$dense_index/dense_index_manifest.json" --output "$run/rrf.jsonl" --k 60 --input-depth 100 --output-depth 100
done
