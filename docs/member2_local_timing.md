# Member 2 local development timing — 2026-12-05

For later three-trial **held-out** stage timings, commands, compact shareable records and their limitations, see [pipeline benchmark](member2_pipeline_benchmark.md). The figures below remain the earlier train-only development measurements.

**Scope:** one sequential run per configuration on this Mac, train splits only. These are development measurements, not final benchmark results or retrieval-quality metrics. The raw runs and manifests are in `runs/local-timing-member2-v1/` and are Git-ignored. They must be transferred separately.

| Dataset | System | Queries | Mean (ms) | p50 (ms) | p95 (ms) |
|---|---|---:|---:|---:|---:|
| SciFact train | BM25 | 809 | 5.460 | 5.232 | 9.450 |
| SciFact train | Dense BGE-M3 float16 | 809 | 61.865 | 53.410 | 107.988 |
| SciFact train | RRF offline fusion | 809 | 0.086 | 0.085 | 0.095 |
| QASPER train | BM25 | 2,593 | 26.246 | 24.552 | 52.168 |
| QASPER train | Dense BGE-M3 float16 | 2,593 | 46.122 | 43.022 | 63.167 |
| QASPER train | RRF offline fusion | 2,593 | 0.069 | 0.067 | 0.080 |

`scripts/summarize_local_timing.py` takes one latency per query and calculates percentiles by nearest rank. It checks repeated latency values agree; `tests/test_timing_summary.py` checks this estimator. `scripts/verify_rrf_run.py` independently verified query coverage, hashes, ranks and RRF scores for both runs. For a reproduction, use `scripts/local_timing_member2.sh` with a fresh output directory and the matching prepared data and indexes, then run `scripts/summarize_local_timing.py` on the six run files.

Environment: Apple M1, 8 GB unified memory; macOS 27.0.1; Python 3.12; PyTorch 2.15.0, FAISS 1.15.1, NumPy 2.5.5, sentence-transformers 6.2.0 and transformers 5.26.0. Dense model `BAAI/bge-m3`, float16, MPS; BM25 k1=1.5 and b=0.75; RRF k=60, input/output depth 100. Member 2 later confirmed these settings; see `docs/member2_final_settings.json` for decision timing. Local package versions differ from the repository's pinned `requirements.txt`; preserve the environment record when interpreting results.

BM25 latency includes tokenization and search. Dense latency includes query encoding and FAISS search after one warm-up query. RRF latency is offline fusion of already loaded rankings and excludes BM25, dense retrieval, file loading and reranking. **Do not add or describe it as measured end-to-end latency.** The runs are sequential, have different warm-up behavior, and share a machine with other activity. No repeated trials, controlled load, confidence intervals, or final held-out measurements are available. Do not compare them as if conditions were fully controlled. Raw retrieved rankings and RRF manifests include input and output checksums.
