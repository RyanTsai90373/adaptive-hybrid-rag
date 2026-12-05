# Member 2 progress handoff — December 5, 2026

**From:** Wei-Po Lin (Member 2)

**To:** Member 3 (dense retrieval and reranking) and Member 4 (evaluation)

## Current status

BM25 and RRF are implemented. Development runs for BM25, dense retrieval and RRF have been produced for both QASPER train and SciFact train. Local Mac float16 RRF runs and PACE GPU float32 RRF runs passed independent checks of input/output hashes, query coverage, ranks and recomputed RRF scores. These checks establish run consistency, **not retrieval quality**.

All runs described here are **development results**. QASPER dev and SciFact test have not been run as final held-out evaluations in this workflow. RRF settings are provisional until the team agrees and freezes them.

## Implementations

| Component | Files | Status |
|---|---|---|
| BM25 index and retrieval | `scripts/build_bm25_index.py`, `scripts/bm25_retrieve.py` | Added finite-parameter checks, upfront query validation, deterministic query-term accumulation, and explicit `is_padding` output. |
| RRF | `scripts/rrf_retrieve.py` | Combines chunk-ranked BM25 and dense runs. Validates hashes, IDs, contiguous ranks and duplicate chunks; excludes explicitly marked BM25 padding; breaks ties by chunk ID. |
| Independent RRF validation | `scripts/verify_rrf_run.py` | Recomputes fused scores and order and checks run checksums and coverage. |
| Low-memory dense indexing | `scripts/build_dense_index.py`, `scripts/dense_retrieve.py` | Indexing tokenizes one chunk and embeds one batch at a time. Local runs used batch 1, MPS and float16; query encoder follows the index's recorded dtype. FAISS still holds the full index in memory. |
| Architecture | `docs/architecture.pdf`, `docs/architecture.png`, `scripts/draw_architecture.py` | Diagram shows the planned complete system; team should check it against final implementations. |

The full test suite was rerun on December 5 after the float16 changes: 32 tests ran, 31 passed and one optional real-model smoke test was skipped. The optional BGE-M3 smoke test was run separately and passed using CPU float32 and MPS float16. The full QASPER and SciFact local float16 runs were also executed and their RRF outputs verified, as detailed below.

## Development runs

| Dataset / split | Queries | BM25 / dense / RRF depth | RRF rows | Local RRF verification |
|---|---:|---:|---:|---|
| QASPER train | 2,593 | 100 | 259,300 | Passed |
| SciFact train | 809 | 100 | 80,900 | Passed |

**Provisional RRF configuration:** `k=60`, input depth 100 per retriever, output depth 100, marked BM25 padding excluded. These values are not yet a team-frozen final configuration.

Local float16/MPS files, relative to the repository root:

- `runs/qasper-train/bm25.jsonl`, `dense-fp16-mps.jsonl`, `rrf-fp16-mps.jsonl`, and sibling `.manifest.json` files.
- `runs/scifact-train/bm25.jsonl`, `dense-fp16-mps.jsonl`, `rrf-fp16-mps.jsonl`, and sibling manifests.
- Prepared inputs are under `data/processed/{qasper,scifact}/train/`; BM25 indexes and local dense indexes are under `data/indexes/`.
- PACE job 7572726's development runs and log are copied under `runs/pace-7572726/`. They use dense float32 on an NVIDIA H100 and also passed independent RRF validation.

Recheck either local fused run:

```bash
python3 scripts/verify_rrf_run.py \
  --processed-dir data/processed/qasper/train \
  --run-dir runs/qasper-train \
  --dense-name dense-fp16-mps --rrf-name rrf-fp16-mps
```

Replace `qasper` with `scifact` for SciFact. The RRF run rows contain `query_id`, `chunk_id`, `rank`, `score`, and `latency_ms`; resolve chunk text and source metadata using the matching `corpus.jsonl`. The RRF manifest links the corpus, query and input-run hashes to the output hash. Older BM25 runs without `is_padding` are rejected and must be regenerated.

## Interpretation and timing limitations

- Local float16 versus PACE float32 dense top-1 agrees on 2,586/2,593 QASPER queries and 807/809 SciFact queries. Mean top-10 set overlap is 99.5141% and 99.7157%, respectively. Hardware and precision both differ, so these comparisons do not isolate the effect of precision or establish retrieval accuracy.
- RRF `latency_ms` measures **offline fusion only** and excludes retrieval and file loading. It is not end-to-end pipeline latency. The existing BM25 runs were timed on the Mac and PACE dense runs on H100; those measurements are not a fair same-hardware latency comparison. Use one observation per query and a shared estimator when aggregating.
- Raw datasets, processed files, indexes and runs are Git-ignored. **They are not included automatically in a commit or GitHub push.** Transfer the required run files, matching manifests and prepared inputs separately, or reproduce them from documented sources.
- Identify the handoff version with `git rev-parse HEAD` in the checkout or the commit shown on the shared repository. A local commit does **not** automatically appear on GitHub; verify that the intended version has been pushed and is accessible before sharing the repository link.

## Handoff requests

**Member 3**

- Check that the chunk IDs, ordering and metadata in each RRF run match the reranker interface and the same prepared corpus.
- Agree on the RRF input/output depths, the reranking candidate pool, padding handling and treatment of a query with no eligible candidates. Always-rerank and adaptive-rerank should use the same pool and cross-encoder.
- Treat the current runs and settings as development inputs until the team freezes the final configuration. Record which dense model, precision and run are used.

**Member 4**

- Use the matching query IDs, corpus and qrels/gold files for each run. Check evaluator compatibility, query coverage, paragraph/document deduplication, evidence eligibility and exclusions before scoring.
- Compute retrieval metrics separately from QA, and record the exact run, manifest, settings, timing method and result file behind every reported number. No retrieval quality numbers are claimed in this handoff.
- Coordinate consistent timing and final held-out evaluation after configuration freeze.

## Remaining Member 2 work

1. Agree and freeze the final RRF and candidate-pool settings; produce held-out QASPER dev and SciFact test BM25/dense/RRF runs under the agreed protocol.
2. Obtain comparable timing measurements and complete the report-to-code/results index; ensure the correct files are included in the shared package.
3. Check the final architecture diagram against the implemented system; prepare Member 2's own report material, citations, lessons learned and truthful AI disclosure.
4. Review the final paper and submit the individual team dynamics form.

Substantial AI assistance was used for BM25 validation changes, RRF, tests and documentation. The team must review the code and accurately disclose actual AI use and verification in the report and README.
