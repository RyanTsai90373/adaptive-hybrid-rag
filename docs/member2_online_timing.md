# Member 2: retrieval through fusion timing

The full held-out wrapper has now completed cleanly: `scripts/benchmark_member2_heldout.sh runs/member2-heldout-wrapper-validated-v2 1` ran all 300 SciFact test and 1,005 QASPER dev queries through BM25, dense, and RRF, and independently verified both RRF runs. Their ranking identities and saved scores match the original provisional runs. Verification and manifests are in `results/member2-wrapper-validation-v2/`; full run files and logs remain under the Git-ignored `runs/` directory. This successful run is additional to the three previous stage-timing trials.

## Measured retrieval-plus-fusion latency

`scripts/benchmark_online_member2.py` executes BM25, dense query encoding plus FAISS search, and RRF **together for each query**, using the same local indexes and fusion settings. A monotonic timer runs from immediately before tokenization through the end of fusion. The measurement includes constructing the intermediate in-memory rankings, but excludes loading models/indexes, warm-up, output writing, rank verification, generation, network/service overhead, and reranking. It is an in-process retrieval-plus-fusion measurement, not full question-answering latency.

Each dataset was run sequentially three times, with the model loaded once per dataset, query batch size 1, float16 on Apple M1 MPS, BM25 top 100, dense top 100, RRF k=60/output 100. Both retrieval paths were warmed before measurement. Query model revision was pinned to `5617a9f61b028005a4858fdac845db406aefb181`. The original index manifest does not record its build-time model revision; the exact model weights used when building the index cannot be independently established from that manifest.

| Split | Queries per trial | Median trial mean | Median trial p50 | Median trial p95 |
|---|---:|---:|---:|---:|
| SciFact test | 300 | 53.505 ms | 49.875 ms | 70.407 ms |
| QASPER dev | 1,005 | 50.801 ms | 47.739 ms | 64.034 ms |

The table reports the median of each trial's statistic; trial percentiles use the nearest-rank estimator over queries. Every one of the 3,915 outputs was compared against the corresponding previous RRF result: chunk IDs, ranks, and RRF scores matched. The individual measured timings, per-trial summaries, checksums, commands' source hashes, and load snapshots are under `results/member2-online-timing-v1/`. `scripts/verify_online_timing.py` independently checks the raw file and query hashes, query coverage, stage sum and summary statistics; it does not repeat model inference or independently prove the rank comparisons recorded during execution.

The process ran sequentially on a shared personal computer with other applications active, not under fully controlled load. During measurement, swap in use was approximately 12.5 GiB. The load and memory snapshots are in the results directory. These are measured local observations, not hardware-independent or controlled performance claims. Do not sum percentiles from separate stages to estimate a percentile for the complete pipeline.

## Reproduction commands

Prepare the same data and indexes described in `member2_pipeline_benchmark.md`, install the recorded local environment, and cache the pinned BGE-M3 revision. The following full runs write to new filenames and check every ranking against the existing verified RRF reference:

```bash
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p runs/online-reproduction
for dataset in scifact qasper; do
  if [ "$dataset" = scifact ]; then split=test; else split=dev; fi
  .venv/bin/python scripts/benchmark_online_member2.py \
    --processed-dir "data/processed/$dataset/$split" \
    --bm25-index "data/indexes/$dataset-$split-bm25" \
    --dense-index "data/indexes/$dataset-$split-bge-m3-fp16-mps" \
    --reference "runs/$dataset-$split-provisional/rrf.jsonl" \
    --output "runs/online-reproduction/$dataset-$split.jsonl" \
    --revision 5617a9f61b028005a4858fdac845db406aefb181 --trials 3
  .venv/bin/python scripts/verify_online_timing.py \
    "runs/online-reproduction/$dataset-$split.jsonl" \
    "data/processed/$dataset/$split/queries.jsonl"
done
```

Use a fresh output directory on each run. The program requires MPS and the specified local model cache; it processes one dataset at a time to limit memory use. Other hardware requires a separately validated adaptation and must be reported separately.
