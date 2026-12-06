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

Validation added for the final submission (audit items A1/A3/A6 in
`docs/final_submission_plan.md`):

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

## Attribution

- Initial versions of `rerank_candidates.py`, `apply_rerank.py`,
  `tune_rerank_policy.py`, `live_adaptive_rerank.py` and
  `summarize_rerank_cost.py` were written by Member 2 (Wei-Po Lin) on
  2026-12-05. Member 3 reviewed them, added warm-up/environment logging to
  `rerank_candidates.py`, replaced the selection rule in
  `tune_rerank_policy.py`, and produced all runs reported here.
- New files by Member 3: `rerank_analysis.py`, `analyze_rerank_dev.py`,
  `verify_rerank_runs.py`, `summarize_member3_heldout.py`,
  `plot_rerank_tradeoff.py`, `run_member3_rerank.sh`,
  `tests/test_dense_retrieve.py`, `tests/test_member3_rerank.py`.
- Reused libraries/models: sentence-transformers (`CrossEncoder`,
  `SentenceTransformer`), FAISS, `BAAI/bge-m3`,
  `cross-encoder/ms-marco-MiniLM-L6-v2`.
- AI assistance: Claude Code (Anthropic) was used substantially to write and
  revise the Member 3 scripts and tests listed above and to draft this document;
  Member 3 reviewed the code, ran the tests and experiments, and checked every
  reported number against the result files.
