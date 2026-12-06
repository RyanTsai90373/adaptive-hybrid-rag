# Member 3 handoff — December 6, 2026

From Siang-Yu Cheng (Member 3). Branch `member3-final`. Details, numbers and the
report-to-code map: [member3_reranking.md](member3_reranking.md).

## Delivered

- Dense validation fixes (audit A1/A3/A4/A6) with tests; real-model check: the
  hardened retriever reproduces the milestone QASPER train run exactly.
- Always-rerank and adaptive-rerank on SciFact test and QASPER dev, using Member 2's
  RRF runs and the agreed 50-chunk pool. Two gates frozen on train only before any
  held-out scoring: shared (primary) and per-benchmark (secondary, disclosed).
- All checks pass: rerank-all = always, skip-all = RRF, decisions match the frozen
  gate, live conditional run = cached simulation.
- Five-system retrieval metrics, paired bootstrap CIs, same-machine latency for all
  systems, train trade-off figure, LaTeX for my report sections
  (`docs/report/member3_sections.tex`, figure in `docs/report/figures/`).

## For Member 1 (generation)

Final rankings are in `results/member3-rerank-v1/rankings/<dataset>-<split>/`
(`always`, `adaptive`, `adaptive-pb`; `gunzip -k` restores the checksummed files).
Same schema as the RRF runs; resolve `chunk_id` in the matching `corpus.jsonl`.

## For Member 4 (evaluation / report)

- `results/member3-rerank-v1/heldout-summary.json` has all five systems scored with
  `scripts/evaluate_retrieval.py` (Member 2's evaluator). Please cross-check against
  your evaluator; it is still only on `origin/BM25`, not on `main`.
- `heldout-per-query.jsonl.gz` has per-query metrics, signals and decisions for
  error analysis; `heldout-bootstrap.json` has CIs.
- Latency: `end-to-end-*.json` (Apple M5, all stages, same process). Member 2's
  timings were on an M1; do not add stages across the two machines.
- LaTeX needs `\usepackage{multirow}`.

## For Member 2

- `scripts/benchmark_online_member2.py` imports FAISS before sentence-transformers;
  on my machine that order segfaults (duplicate OpenMP), and multithreaded FAISS
  next to PyTorch also crashed on the QASPER index. Both dense scripts now import
  sentence-transformers first; the timing script pins FAISS to one thread.
- Your initial rerank scripts were the base for this work; changes are listed under
  Attribution in `member3_reranking.md`.
