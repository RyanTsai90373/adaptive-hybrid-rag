# Member 3: dense retrieval, cross-encoder reranking, adaptive policy

Owner: Siang-Yu Cheng. Status and numbers in this file are generated from the
result files listed below; see `results/member3-rerank-v1/`.

## What the components do

**Dense retrieval** (`scripts/build_dense_index.py`, `scripts/dense_retrieve.py`).
`BAAI/bge-m3` (1024-d, 8192-token limit) embeds every chunk; vectors are
L2-normalized and stored in a FAISS `IndexFlatIP` (exact cosine search).
Queries are encoded one at a time after a warm-up. The final runs use float16 on
Apple MPS (Member 2 built the held-out indexes; settings in
`docs/member2_final_settings.json`).

Validation added for the final submission is summarized below. The audit IDs
identify result validity (A1), input validity (A3), timing (A4), and model/index
compatibility (A6):

| Audit item | Fix | Regression test |
|---|---|---|
| A1 result validity | `validate_index` rejects depth < 1 or > index size and index/ID count mismatch; `validate_neighbors` rejects FAISS `-1` sentinels, duplicate and non-finite neighbors | `tests/test_dense_retrieve.py` (two chunks at depth 3; real FAISS sentinel) |
| A3 input validity | `validate_queries` checks nonempty unique IDs and nonempty text **before** any output; a failed run deletes its partial file | same file |
| A6 model/index compatibility | refuses queries that would be truncated; checks model dimension = index dimension; records resolved model revision, dtype, device, software; `--revision` pins the model; builder rejects empty chunk text and records the revision | same file |
| A4 timing | manifest percentiles use the shared nearest-rank estimator | same file |

**Cross-encoder reranking** (`scripts/rerank_candidates.py`, `scripts/apply_rerank.py`).
`cross-encoder/ms-marco-MiniLM-L6-v2` at pinned revision
`233902d25c440f23af6f7d6e94d2946bac0bee0a`, max 512 tokens per (query, chunk)
pair, batch 16, fp32 on MPS. It scores the **first 50 RRF chunks**
(the handoff pool); those 50 are re-sorted by cross-encoder score (ties keep RRF
order) and RRF ranks 51-100 follow unchanged. Always-rerank and adaptive-rerank
use the same pool, model and scores.

**Adaptive policy.** Two confidence signals are computed from the retrieval
outputs, at no model cost:

- *agreement* = |BM25 top-10 (non-padding) ∩ dense top-10| / 10 — whether the
  sparse and dense retrievers point at the same chunks;
- *gap* = RRF score at rank 1 − RRF score at rank 2 — how clearly fusion
  separates its top result.

```
signals = (agreement(bm25[:10], dense[:10]), rrf[0].score - rrf[1].score)
if agreement < A or gap < G:      # low confidence
    return cross_encoder_sort(rrf[:50]) + rrf[50:]
return rrf                         # high confidence: skip the cross-encoder
```

**Threshold selection** (`scripts/tune_rerank_policy.py`), train split only.
The rule was fixed before looking at the sweep: on *each* benchmark the gate
must keep ≥ 90 % of always-rerank's nDCG@10 gain over RRF (or be no worse than
always-rerank where reranking does not help); among those gates choose the
lowest mean rerank rate. One shared (A, G) for both benchmarks. The frozen
policy file is hashed into every held-out score file, and held-out scoring
refuses to start without it.

## Frozen policies (train only, committed before any held-out scoring)

| Policy file | Gate | Train rerank rate | Train nDCG@10 (RRF → always → gate) |
|---|---|---|---|
| `adaptive-policy.json` (primary, shared) | agreement < 0.1 **or** gap < 0.002335 | SciFact 0.868, QASPER 0.838 | SciFact .7057 → .7075 → .7103; QASPER .1295 → .1509 → .1490 |
| `adaptive-policy-per-benchmark-scifact.json` | agreement < 0.1 | 0.070 | .7057 → .7075 → .7086 |
| `adaptive-policy-per-benchmark-qasper.json` | gap < 0.003150 | 0.800 | .1295 → .1509 → .1501 |

The per-benchmark variant was added after inspecting the train sweep, still before
any held-out cross-encoder scores existed (commit `9c7f132`).

## Held-out results (QASPER dev 646 eligible / 1,005; SciFact test 300)

nDCG@10 (R@10, MRR@10 in `heldout-summary.json`). Rate = fraction of queries
sent to the cross-encoder.

| System | SciFact rate | SciFact nDCG@10 | QASPER rate | QASPER nDCG@10 |
|---|---:|---:|---:|---:|
| BM25 | – | 0.6411 | – | 0.1234 |
| Dense (BGE-M3) | – | 0.6373 | – | 0.1507 |
| RRF | 0 | 0.6744 | 0 | 0.1768 |
| Always-rerank | 1 | 0.6898 | 1 | 0.1997 |
| Adaptive (shared, primary) | 0.833 | **0.6984** | 0.830 | 0.1971 |
| Adaptive (per-benchmark) | 0.067 | 0.6816 | 0.833 | **0.2008** |

Paired bootstrap (10,000 draws, `heldout-bootstrap.json`), nDCG@10 difference
with 95 % CI:

- QASPER: always − RRF +0.023 [0.009, 0.037]; adaptive − RRF +0.020 [0.007, 0.034];
  adaptive − always −0.003 [−0.007, 0.002] (not significant).
- SciFact: always − RRF +0.016 [−0.010, 0.042] (not significant);
  adaptive − always **+0.009 [0.001, 0.017]**; per-benchmark − RRF +0.007 [0.0002, 0.017].

Verification (`verify_rerank_runs.py`): for both benchmarks and both gates there
are 0 errors: rerank-all = always, skip-all = RRF, decisions match the frozen
gate, adaptive = always/RRF per decision, the pool equals the RRF pool, and the
live run matches the cached simulation (0 ranking and 0 decision mismatches).

## Analysis highlights

- Signals behave oppositely on the two benchmarks. SciFact train: agreement < 0.1
  gains +0.042 nDCG@10 from reranking, agreement ≥ 0.7 loses 0.034. QASPER:
  agreement-only gates are below a random gate.
- Pool coverage explains it: 325/646 QASPER held-out questions (50 %) have no gold
  paragraph in the 50-chunk pool (SciFact 25/300). With agreement < 0.1 only 24 %
  have gold in the pool, vs 92 % at agreement ≥ 0.5. The shared gate still spends
  264 of its 834 QASPER calls on no-gold questions.
- SciFact: of the 50 queries the shared gate skipped, reranking would have helped
  3 and hurt 9 — why adaptive beats always-rerank there.
- The per-benchmark SciFact gate kept 90 % of the gain on train but only 47 % on
  test: thresholds selected from a 7 % tail overfit.

## Latency (same machine, `end-to-end-*.json`)

Apple M5 (MPS, one FAISS thread), every stage of every system timed per query in
one warm process, 3 full trials (median of per-trial statistics; nearest-rank).
Indexes were rebuilt on this machine (`*-m5`): BM25 is byte-identical to Member 2's;
fp16 dense vectors differ slightly by device (50-chunk pool identical for 261/300
SciFact and 886/1,005 QASPER queries), so quality numbers come from the evaluated runs.

| System (mean / p95 ms) | SciFact test | QASPER dev |
|---|---:|---:|
| BM25 | 2.6 / 4.8 | 2.7 / 4.8 |
| Dense | 16.5 / 17.6 | 14.8 / 16.5 |
| RRF | 19.1 / 22.1 | 17.5 / 21.1 |
| Always-rerank | 188.5 / 217.7 | 112.2 / 137.1 |
| Adaptive (shared) | 161.7 / 216.4 | 96.2 / 135.8 |
| Adaptive (per-benchmark) | 30.4 / 175.0 | 97.0 / 135.8 |

Cross-encoder stage: 169 ms (SciFact) / 95 ms (QASPER) per reranked query; gate < 0.01 ms.
Member 2's retrieval timings were measured on an M1 and are not comparable to these.

## Dense validation

The hardened `dense_retrieve.py` was run with the real model on the milestone
QASPER train fp32 index (`dense-validation.json`): all 2,593 rankings and scores
are identical to the original milestone run. Rebuilding indexes on the M5 also
surfaced a crash: importing FAISS before torch segfaults on macOS (duplicate
OpenMP runtimes); both dense scripts now import sentence-transformers first.

## Reproducing

1. Extract `handoff/member2-retrieval-v1.zip` (SHA-256 `b71bb488…aeb`) and copy
   its `data/processed/`, `data/indexes/` and `runs/` into the repository
   (all Git-ignored).
2. `bash scripts/run_member3_rerank.sh` — train scoring, analysis, frozen
   policy, held-out scoring, always/adaptive runs, live adaptive timing,
   verification, evaluation, figure. Steps whose outputs exist are skipped.

## Report-to-code map

| Report content | Code | Evidence |
|---|---|---|
| Dense retrieval + validation | `scripts/dense_retrieve.py`, `scripts/build_dense_index.py` | `tests/test_dense_retrieve.py`, `results/member3-rerank-v1/dense-validation.json` |
| Cross-encoder pool scoring | `scripts/rerank_candidates.py::main` | `runs/rerank-*/…scores.manifest.json` (summarized in `heldout-summary.json`) |
| Always / adaptive ranking | `scripts/apply_rerank.py::order`, `should_rerank` | `heldout-summary.json` |
| Live adaptive timing | `scripts/live_adaptive_rerank.py` | `heldout-summary.json` → `cost_ms_per_query` |
| Signal analysis, sweep, ablations | `scripts/analyze_rerank_dev.py`, `scripts/rerank_analysis.py` | `dev-analysis.json` |
| Threshold selection | `scripts/tune_rerank_policy.py` | `adaptive-policy.json` |
| Trade-off figure | `scripts/plot_rerank_tradeoff.py` | `train-tradeoff.pdf` |
| Correctness checks | `scripts/verify_rerank_runs.py`, `tests/test_member3_rerank.py` | `heldout-summary.json` → `verification` |
| Five-system held-out table | `scripts/summarize_member3_heldout.py` | `heldout-summary.json`, `heldout-per-query.jsonl.gz` |
| Significance of differences | `scripts/bootstrap_rerank.py` | `heldout-bootstrap.json` |
| End-to-end cited QA (5 systems, 100 QASPER dev questions) | `scripts/run_member3_qa.sh` (uses Member 1's `prepare_generation_inputs.py` / `generate_answers.py` and the shared `evaluate_qa.py`), `scripts/summarize_member3_qa.py` | `results/member3-qa-v1/qa-summary.json`, `qa-examples.md`, `answers/` |
| Same-machine latency, all systems | `scripts/benchmark_end_to_end.py` | `end-to-end-scifact-test.json`, `end-to-end-qasper-dev.json` |

## Attribution

- Initial versions of `rerank_candidates.py`, `apply_rerank.py`,
  `tune_rerank_policy.py`, `live_adaptive_rerank.py` and
  `summarize_rerank_cost.py` were written by Member 2 (Wei-Po Lin) on
  2026-12-05. Member 3 reviewed them, added warm-up/environment logging to
  `rerank_candidates.py`, replaced the selection rule in
  `tune_rerank_policy.py`, and produced all runs reported here.
- New files by Member 3: `rerank_analysis.py`, `analyze_rerank_dev.py`,
  `verify_rerank_runs.py`, `summarize_member3_heldout.py`,
  `plot_rerank_tradeoff.py`, `bootstrap_rerank.py`, `benchmark_end_to_end.py`,
  `run_member3_rerank.sh`, `run_member3_qa.sh`, `summarize_member3_qa.py`,
  `tests/test_dense_retrieve.py`, `tests/test_member3_rerank.py`.
- Reused libraries/models: sentence-transformers (`CrossEncoder`,
  `SentenceTransformer`), FAISS, `BAAI/bge-m3`,
  `cross-encoder/ms-marco-MiniLM-L6-v2`.
- AI assistance: Claude Code (Anthropic) was used substantially to write and
  revise the Member 3 scripts and tests listed above and to draft this document;
  Member 3 reviewed the code, ran the tests and experiments, and checked every
  reported number against the result files.
