# Handoff to Member 4 — status and remaining work (December 6, 2026)

From Siang-Yu Cheng (Member 3). Branch `member3-final` (based on `main` at `c6ed76f`).
Deadline: **Monday, December 7, 11:59 p.m.** This is an internal coordination note;
remove it from the final code submission.

## 1. What is done

### Member 3 (dense, cross-encoder, adaptive policy) — complete
| Item | Where |
|---|---|
| Dense validation fixes (audit A1/A3/A4/A6) + regression tests; real-model check reproduces the milestone run exactly | `scripts/dense_retrieve.py`, `tests/test_dense_retrieve.py`, `results/member3-rerank-v1/dense-validation.json` |
| Always-rerank + adaptive-rerank on SciFact test and QASPER dev (RRF top-50 pool, MiniLM cross-encoder) | `scripts/rerank_candidates.py`, `apply_rerank.py`, `live_adaptive_rerank.py` |
| Thresholds frozen on train only, committed before any held-out scoring (`9c7f132`) | `results/member3-rerank-v1/adaptive-policy*.json` |
| All five systems scored on both benchmarks; paired bootstrap CIs | `heldout-summary.json`, `heldout-bootstrap.json` |
| QASPER dev metrics cross-checked with **your** evaluator: exact match (≤5e-7) | `qasper-dev-crosscheck-member4-evaluator.json` |
| Same-machine latency, every stage of every system (3 trials) | `end-to-end-{scifact-test,qasper-dev}.json` |
| Signal analysis, ablations, train trade-off figure | `dev-analysis.json`, `train-tradeoff.pdf` |
| Rankings for generation/evaluation (gzip, checksums verified) | `results/member3-rerank-v1/rankings/` |
| Docs and report-to-code map | `docs/member3_reranking.md` |

### End-to-end cited QA (Member 1/4's area, run by Member 3 because no answers existed yet)
- 100 fixed QASPER dev questions × 5 systems, `qwen3:8b` via Ollama, Member 1's
  `generate_answers.py` and prompt, `evaluate_qa.py` scoring. Settings frozen before generation
  (`qa-freeze.json`); `num_ctx` 16384 because 8192 rejected 25/26 packets before any request.
- Results, all answers (gzip), examples with cited chunks/papers: `results/member3-qa-v1/`.
- Scope: QASPER only. BEIR-SciFact has no reference answers (as planned in the proposal).
- Please tell Member 1 so the QA is not run twice with different settings.

### Members 1 and 2 (from the repository)
- M1: QASPER + SciFact preprocessing, validation, generation packets and cited generator.
- M2: BM25 fixes, RRF, held-out BM25/dense/RRF runs, M1-Mac timing, architecture diagram.
- **No final report text from M1, M2 or you is in the repository** (only M2's fact list
  `docs/member2_report_evidence.md` and your milestone `.tex` on `origin/BM25`).

## 2. Numbers ready for the report

Retrieval, held-out, nDCG@10 (R@10, MRR@10 and all others in `heldout-summary.json`):

| System | SciFact test (n=300) | QASPER dev (n=646 eligible) |
|---|---:|---:|
| BM25 | 0.641 | 0.123 |
| Dense | 0.637 | 0.151 |
| RRF | 0.674 | 0.177 |
| Always-rerank | 0.690 | 0.200 |
| Adaptive (shared gate; 83% reranked) | **0.698** | 0.197 |

QA (100 QASPER dev questions): F1 BM25 .118, Dense .117, RRF .130, Always .141,
Adaptive .140; gold evidence in context 21% → 34%. Latency (M5): RRF 17–19 ms,
always-rerank 112–189 ms, generation ~8 s per answer.

LaTeX for these is in `docs/report/member3_sections.tex` (Tables: rerank quality,
latency, QA; Figure: `docs/report/figures/train-tradeoff.pdf`). Needs
`\usepackage{multirow}`. Not compiled (no LaTeX on my machine) — please compile.

## 3. Remaining work (by requirement)

| Requirement | Status | Suggested owner |
|---|---|---|
| Report sections from M1 (datasets, preprocessing, generation, provenance) | missing | M1 |
| Report sections from M2 (BM25, RRF, architecture diagram) | missing | M2 |
| Introduction, metrics/evaluation methodology, overall results, assembly | missing | M4 |
| Architecture diagram: matches the system; optionally show the 50-chunk rerank pool and the gate signals | check | M2 |
| 6-page limit: my sections are ~2,200 words + 4 tables + 1 figure (~3 pages) | **trim** | M4 (priorities below) |
| Bibliography: BGE-M3, FAISS, RRF (Cormack 2009), MS MARCO MiniLM cross-encoder, Qwen3, QASPER, SciFact, BEIR | missing | M4 |
| AI usage statement (all members; mine is drafted in `docs/member3_reranking.md` → Attribution) | partial | all |
| README: one report-to-code map for the whole team; contribution table | partial | M4 |
| Code cleanup (below) and staff access to the repo or zip | missing | M4 |
| Merge your evaluator (`origin/BM25`) into `main` so the README can point to it | missing | M4 |
| Team dynamics form | each member | all |

**Trimming priorities for my sections:** keep the rerank-quality table, the
signal/pool-coverage analysis and the QA table + example; shorten the dense
hardening paragraph and the validation paragraph to 1–2 sentences each; the
latency table can merge into one sentence plus the cross-encoder share if space is tight.

## 4. Code cleanup suggestions for the final submission

1. Remove internal files: `docs/member2_*.md`, `docs/member3_handoff.md` (this file),
   `docs/expanded_local_work_log.md`, `docs/final_submission_plan.md`,
   `docs/Project Final _ CS6400.pdf`, `handoff/member2-retrieval-v1.zip` (77 MB of data;
   document regeneration in the README instead).
2. Name files by component, not member (e.g. `run_member3_rerank.sh` →
   `run_rerank_experiments.sh`, `results/member3-rerank-v1/` → `results/rerank/`); update
   references in scripts, README and LaTeX comments.
3. Put authorship in the README contribution table instead of file names.
4. A GitHub link exposes deleted files in history; submit a cleaned zip if that matters.

## 5. Caveats to keep visible in the report
- Retrieval searches the whole split (no paper filter), so absolute QASPER scores are low and
  the generator often cites other papers.
- M2 confirmed retrieval settings after producing held-out runs (see `member2_final_settings.json`);
  held-out data was never used for tuning. 58 QASPER and 2 SciFact question texts repeat across
  train/held-out with different IDs.
- The per-benchmark gate was added after inspecting train results (before any held-out scoring).
- M2's timings are from an M1 Mac; mine from an M5. Do not add stages across machines.
- `scripts/benchmark_online_member2.py` imports FAISS before torch, which segfaults on my machine.
