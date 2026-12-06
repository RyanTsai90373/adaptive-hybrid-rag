# Member 2: pipeline and repeated held-out timing

**Later update:** The corrected wrapper subsequently completed cleanly on both full held-out splits. Three full trials of measured in-process retrieval through fusion were also completed and rank-checked. See [online timing](member2_online_timing.md) for the results, commands and remaining load limitations. The operational note below describes the earlier failed attempt, not the later successful validation.

This describes BM25, dense retrieval, and offline RRF on QASPER dev and SciFact test. The selected settings and decision timing are in `member2_final_settings.json`: they were confirmed after the held-out runs were produced, not through a prospective team-wide freeze. The filenames use `provisional`; do not tune on held-out quality outcomes.

## Data and settings

| Dataset | Held-out split | Queries | Prepared inputs | Indexes |
|---|---|---:|---|---|
| QASPER | dev | 1,005 | `data/processed/qasper/dev/` | `data/indexes/qasper-dev-bm25/`, `data/indexes/qasper-dev-bge-m3-fp16-mps/` |
| SciFact | test | 300 | `data/processed/scifact/test/` | `data/indexes/scifact-test-bm25/`, `data/indexes/scifact-test-bge-m3-fp16-mps/` |

Each index and run manifest records the checksums of its inputs and outputs. SciFact test reuses a train index only after matching the corpus hash; provenance is recorded in its index manifest. Across the upstream splits, 58 QASPER and 2 SciFact question texts occur in both train and held-out despite distinct query IDs; this limits interpretation of held-out independence. The final report and README retain this limitation.

BM25 uses `k1=1.5`, `b=0.75`, lowercase Unicode-word tokenization, top 100, and explicit zero-score padding. Dense uses normalized `BAAI/bge-m3` embeddings, float16 on MPS, FAISS IndexFlatIP, query batch size 1 and top 100. RRF uses `k=60`, up to 100 results per input, output depth 100, excludes BM25 padding, rejects within-run duplicates and orders ties by chunk ID. The first 50 fused chunks are the reranking handoff pool. Index manifests do not pin the model revision used at build time; do not claim exact model-weight reproducibility based only on the model name.

## Commands

Use the prepared inputs and indexes listed above, a compatible local `.venv`, and a cached `BAAI/bge-m3` model. `README.md` documents data and index creation; `scripts/local_heldout_provisional.sh` records the original held-out commands and builds indexes. It writes fixed paths, so use a fresh output directory when reproducing. `requirements.txt` does not fully pin the environment used for this experiment: preserve the `environment-start.txt` package list from the measured run.

From the repository root, this runs every held-out query three times per dataset, sequentially, with an exclusive new output directory:

```bash
caffeinate -i bash scripts/benchmark_member2_heldout.sh runs/member2-heldout-timing-new 3
.venv/bin/python scripts/summarize_repeated_member2.py runs/member2-heldout-timing-new > runs/member2-heldout-timing-new/summary.json
```

The wrapper executes BM25, dense, RRF, independent RRF verification, and per-query timing summaries for each trial. It uses one model process at a time, `HF_HUB_OFFLINE=1`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and disabled tokenizer parallelism. Each trial saves run JSONL, manifests with checksums, program logs, verification logs and `timing-summary.json`; environment and software are recorded at the root. The original benchmark is under `runs/member2-heldout-timing-v1/`, which is Git-ignored and must be transferred separately with its matching data/indexes, or regenerated. The compact `results/member2-heldout-timing-v1/` is versioned: it contains 11,745 per-query stage timings, source run manifests and checksums, summary and environment records, but not the ranking files or indexes. `scripts/export_member2_timing.py` verifies each run's output checksum before exporting it.

To inspect a single trial:

```bash
cat runs/member2-heldout-timing-v1/qasper-dev/trial-1/timing-summary.json
cat runs/member2-heldout-timing-v1/qasper-dev/trial-1/verification.log
```

## Timing interpretation

BM25 measures tokenization and search. Dense measures query encoding and FAISS search after a single model warm-up. Offline RRF measures fusion of already-loaded rankings, excluding retrieval and input-file loading. All are per-query stage times, excluding index creation, startup, output writes and orchestration; they are **not** end-to-end measurements. The scripts use nearest-rank p50/p95 over one latency per query; the repeated summary reports the median of each statistic over the three trials rather than pooling queries or inventing confidence intervals.

The trials run sequentially on a personal computer with other processes active. They are repeated same-device measurements, not a controlled-load experiment. BM25 and dense use different warm-up behavior, and full pipeline concurrency is not measured. For a fair final system comparison, report the actual workload, stage boundaries, device, software, repetitions and these limitations.

## Results: three full runs per split

The following values are the median across the three individual trial statistics, in milliseconds per query. They were measured on an Apple M1 Mac with 8 GB unified memory, macOS 27.0.1, Python 3.12.0, PyTorch 2.15.0, FAISS 1.15.1, NumPy 2.5.5, sentence-transformers 6.2.0 and transformers 5.26.0. The cached BGE-M3 `main` reference during these timing runs was `5617a9f61b028005a4858fdac845db406aefb181`; this is not proof that the earlier indexes were built with that revision.

| Dataset | Stage | Queries per trial | Median mean | Median p50 | Median p95 |
|---|---|---:|---:|---:|---:|
| SciFact test | BM25 | 300 | 5.323 | 5.105 | 9.448 |
| SciFact test | Dense | 300 | 45.233 | 41.704 | 63.834 |
| SciFact test | RRF offline fusion | 300 | 0.066 | 0.065 | 0.071 |
| QASPER dev | BM25 | 1,005 | 5.400 | 5.253 | 9.801 |
| QASPER dev | Dense | 1,005 | 41.150 | 39.352 | 51.010 |
| QASPER dev | RRF offline fusion | 1,005 | 0.064 | 0.063 | 0.072 |

Each of the six RRF runs was independently checked for coverage, checksums, ranks and scores. Within each dataset, all three BM25, dense and RRF runs have identical query/rank/chunk identities and saved scores; trial 1 also matches the earlier provisional output when latency fields are excluded. Raw result-file hashes differ because per-query latencies differ. This check does not independently validate retrieval quality.

Operational note on the earlier attempt: the wrapper was accidentally edited while running and exited with a syntax error during final cleanup, after all six run files and trial summaries had been produced. Its subsequent `trial 4 verified` console line was spurious. All six RRF runs were independently rechecked afterward, the end environment record was collected after rechecking, and checksums were checked again by the export. That original wrapper execution did not complete cleanly. A subsequent full-data wrapper validation was stopped during its first SciFact dense run when swap use rose to about 15 GB; its partial outputs under `runs/member2-heldout-wrapper-validation-v1/` are not part of the results. A later validation completed successfully, as recorded in [online timing](member2_online_timing.md).
