# Adaptive Hybrid RAG: Final Submission Plan

Audited December 2, 2026, against the final instructions and actual source/data/tests at `449a3f1`. This audit updates only this plan; no code fixes are applied.

**Due Monday, December 7, 2026, at 11:59 p.m.** The proposal/milestone's December 15 schedule is outdated.

**Labels:** **R** = course requirement; **P** = our proposal/milestone commitment; **E** = recommended engineering or validation work. Start with the blockers, then complete each owner's checklist. Check boxes mean the deliverable exists and has been verified.

Sources: [final instructions](<Final Report and Code _ CS6400.pdf>), [original project requirements](<Project Proposal _ CS6400.pdf>), [our proposal](cs6400.pdf), and [our milestone](milestone.pdf). Implementation status below comes from inspecting/running the code, not documentation claims.

**Coverage check:** the final report/code requirements have assigned owners in Sections 2, 3, and 5: architecture/implementation, both-benchmark retrieval and baselines, separate QA/provenance, efficiency/analysis, lessons learned, report format, attribution/AI disclosure, README/code access, and submission/forms. This is a complete work plan, not a claim that those deliverables are already complete. The five-system comparison and chosen model/metric settings are our commitments rather than additional course-prescribed configurations.

## 1. What is already done, and what needs verification

| Area | Verified status / remaining action |
|---|---|
| QASPER data and EDA | [Preparation](../scripts/prepare_qasper.py), [evidence mapping](../scripts/map_qasper_evidence.py), manifests, and [notebook](../notebooks/qasper_eda.ipynb) are present. Both train/dev builds were reproduced exactly; stored chunk slices, sizes, gold joins, and output checksums pass inspection. Reuse the 180-word / 30-word-overlap build. |
| BM25 | [Builder](../scripts/build_bm25_index.py) and [retriever](../scripts/bm25_retrieve.py) work on all 50,189 train chunks and all 2,593 questions: 259,300 rows with unique chunks, contiguous ranks, and finite descending scores. This verifies structure, not retrieval accuracy. Open edge-case issues appear below. |
| Dense retrieval | [Builder](../scripts/build_dense_index.py) and [retriever](../scripts/dense_retrieve.py) implement BGE-M3 and normalized FAISS exact search, with a document-token-limit check. Full model execution was not verified here: FAISS and sentence-transformers are absent from the local environment. Open guards/validation issues appear below. |
| Evaluator and baseline results | The milestone reports a shared evaluator, three regression tests, per-query outputs, and quality results. **The checkout contains only one BM25 pipeline test, no retrieval/QA evaluator, and no index/run/result artifacts. Member 4 must supply the reported evaluator/tests/results before their behavior or numbers can be independently verified.** |
| RRF, reranking, SciFact, generation | Not implemented in this checkout and listed as not started in the milestone. Complete and integrate them. |
| Final evidence and report | Expand the milestone into held-out, two-benchmark results and the final report/code submission. |

Milestone Table 1 reports the following on **1,836 eligible QASPER train questions**. These are development results, not final held-out results; their underlying files still need to be reconciled with the repository.

| Metric | BM25 | Dense |
|---|---:|---:|
| Recall@10 | 0.1419 | 0.1915 |
| MRR@10 | 0.0742 | 0.1165 |
| Latency p50, ms | 9.36 | 23.67 |

The milestone already settles several choices. Preserve them unless experiments justify a documented change:

- **QASPER protocol:** develop on train; hold out all 1,005 dev questions until settings are frozen. Score fully and unambiguously mapped evidence: 1,836 eligible train questions and 646 eligible dev questions, with mutually exclusive exclusion reasons.
- **Retrieval/scoring:** search the entire split; no parent-paper filter. Fold chunks into distinct paragraphs, preserving first occurrence order; `k` counts paragraphs. Report chunk-depth scores separately as a cross-check.
- **Metrics:** Recall@1/5/10/20/100, MRR@10, hit rate, and one shared nearest-rank latency estimator.
- **Reranking:** `cross-encoder/ms-marco-MiniLM-L6-v2`, initially the top 50 fused chunks.
- **Generation:** `qwen3:8b` through Ollama, temperature 0, one fixed prompt across configurations.
- **Five systems:** BM25, dense, hybrid RRF, always-rerank, adaptive-rerank.
- **Second benchmark:** BEIR-SciFact, with Recall@10, MRR@10, and nDCG@10.

These choices are documented commitments; the PDF alone does not independently verify the missing code or measurements.

### Code audit: corrections to assign, not fixes already made

**BM25 length clarification:** no length-normalization defect was found. The builder counts regex-token occurrences per chunk and averages those lengths; retrieval uses those same lengths in the BM25 formula. The full train average is **71.90095439239674 tokens**, not 180: 180 is a whitespace-word chunk maximum, not a BM25 token count or average. A hand-calculated fixture with lengths `[3, 10, 2, 0]` and average 3.75 matches the current scores. BM25 also already rejects `top_k` greater than the corpus size. The earlier result-count defect is in **dense retrieval**.

| ID / priority | Finding and evidence | Owner / completion criterion |
|---|---|---|
| **A1 — High** | [Dense retrieval](../scripts/dense_retrieve.py), `main`: no positive/top-k-size guard, index-count/ID-count check, or returned-row validation. With a mocked backend returning row `-1` for an oversized request, the actual output loop writes the last chunk again. | **Member 3:** validate depth/counts and returned indices before writing; reject invalid/duplicate neighbors. Regression: two indexed chunks requested at depth three fail clearly and never produce fake neighbors. |
| **A2 — Medium** | [BM25 builder](../scripts/build_bm25_index.py), parameter checks: `--k1=nan` is accepted, and the scorer produces NaN scores. Positive infinity is also not excluded by the current range check. | **Member 2:** require finite valid parameters and finite output scores. Regression: NaN/infinity fail before index output is created. |
| **A3 — Medium** | [BM25 retriever](../scripts/bm25_retrieve.py) validates text inside the output loop: an invalid second query leaves the first query's rows without a manifest, blocking reuse of the output path. Dense lacks equivalent up-front empty/duplicate-ID/text checks; duplicate IDs were accepted in a mocked-backend run. | **Members 2/3**, each for their retriever: validate all records before output; reject empty/duplicate/invalid inputs and define incomplete-run recovery. Add invalid-later-query and duplicate-ID checks. |
| **A4 — High for reported timing** | Both retrievers use different percentile expressions. For timings 1..20 ms, BM25 reports p50/p95 = 10.5/19; dense reports 11/20. Manifest percentiles are not directly comparable. | **Member 4 leads; Members 2/3 support:** recover/verify the milestone's common nearest-rank evaluator, use one observation per query, and standardize or explicitly override run summaries. Test percentile boundaries. |
| **A5 — Low / reproducibility risk** | BM25 accumulates terms through `set(tokens)`. Although ties use chunk IDs, unordered floating-point addition can introduce tiny cross-process score differences. This is an inspection finding, not evidence of materially wrong default rankings. | **Member 2:** use stable term order if strict reproducibility is claimed; add a score/length-normalization regression alongside the existing pipeline test. |
| **A6 — Medium / missing validation** | Dense builder lacks explicit nonempty/unique-ID/text/batch-size checks. Its document-length check already exists, but retrieval does not check query truncation or record/pin model revision; loading by model name alone does not prove the original encoder build was reused. | **Member 3:** validate inputs, check query token lengths and model/index dimensions/configuration, record compatible model identity/revision, and run a real small-model/index check on the execution machine. These are source-inspection gaps, not a failed full-model test. |
| **A7 — Integration risk** | BM25 intentionally fills short result lists with zero-score rows. The missing evaluator reportedly excludes those rows from credit. Naively including them in RRF/agreement can turn padding into positive fusion contributions and distort the adaptive signal. | **Members 2/4:** identify and consistently exclude/document padding in fusion, agreement, and scoring; do not treat all dense/cross-encoder zero or negative scores as padding. Verify a no-term-match query. |

**Audit limits:** the existing one-test suite passes; all Python sources parse; both preprocessing builds reproduce; the complete BM25 train run passes structural checks. Dense edge cases above were reproduced with mocked dependencies, not a real FAISS/model execution. Checks ran in temporary directories; no source/data/test files were modified. All A1–A7 repair tasks remain open.

## 2. Ownership and immediate blockers

| Owner | Remaining implementation / experiments | Report contribution |
|---|---|---|
| **Member 1 — Yu-An Chen** | SciFact preparation; shared data/provenance; cited generation from final rankings | Datasets, preprocessing, generation, cited examples |
| **Member 2 — Wei-Po Lin** | BM25 maintenance; lead RRF/integration; baseline and hybrid runs on both benchmarks | Baselines, RRF, architecture diagram |
| **Member 3 — Siang-Yu Cheng** | Dense maintenance; support RRF; cross-encoder and adaptive policy; tuning and reranked runs | Dense implementation, reranking, policy, tuning |
| **Member 4 — You-Hsiang Tsai** | Recover evaluator/results; extend evaluation to SciFact and QA; aggregate metrics, timing, and analysis | Setup, metrics, results, analysis; assemble supplied sections |

Member 2 leads RRF, with Member 3 reviewing the interface, preserving the milestone's shared ownership. Generation moves to Member 1 so Member 4 can retain evaluation ownership. **Everyone writes and documents their component; Member 4 does not run every component or write everyone's sections.**

Complete these first:

- [ ] **E — Member 4:** bring in the existing evaluator, its three tests, experiment configurations, per-query outputs, manifests, and baseline result files. Reconcile them with milestone Tables 1–2; retain or explain any differences.
- [ ] **E — Members 2/3/4:** resolve the audit findings above before the affected final experiments, prioritizing A1 (dense result validity), A3 (input/run validity), and A4 (comparable timing). Record fixes and their verification; BM25's existing length formula needs no correction.
- [ ] **P — Members 1/4:** retain the milestone's QASPER protocol and recover its eligibility/exclusion implementation. Fix SciFact's corpus, annotation mapping, development/final split, and workload size before tuning.
- [ ] **P — Members 2/3/4:** freeze input retrieval depth, RRF constant, reranking pool, final retrieval depth, and generation context budget. Distinguish chunk depth from paragraph depth.
- [ ] **P — Members 3/4:** define acceptable quality loss relative to always-rerank and the efficiency target before threshold selection. Preserve separation between tuning and final evaluation.
- [ ] **E — All:** identify compatible existing artifacts and the execution machine. Use comparable hardware, warm-up, batching, and timing conditions.

## 3. Work by owner

### Member 1: data, generation, and provenance

- [ ] **R/P — SciFact:** provide download instructions/script; prepare corpus, queries, relevance judgments, source IDs, and deterministic chunk IDs. Document counts, split/subset selection, annotation granularity, and how relevance maps to chunks/documents. Give Member 4 the mappings and manifests; keep gold labels outside indexes.
- [ ] **E — Data validation:** inspect example mappings and check IDs/checksums. Preserve QASPER's existing build. If changing preprocessing, rebuild every compared system affected by the change.
- [ ] **R/P — Generation:** implement the milestone's fixed Qwen/Ollama setup using each system's retrieved passages. Save model identity, prompt, context ordering/budget, settings, latency, and failures. Confirm the model's actual context limits and record truncation.
- [ ] **R — Provenance:** every generated answer identifies supporting source documents and specific supplied text chunks. Save exact context and IDs; check that citations resolve to supplied passages. Include representative correct and incorrect answers with supporting evidence in the report.
- [ ] **R/P — QA workload:** with Member 4, select and document a fixed workload and reference-answer policy. Use identical questions and generation settings across compared systems; a justified subset is acceptable. Target all five configurations where feasible.
- [ ] **E — QA scope:** use QASPER's answer annotations for the main QA experiment. Assess appropriate QA coverage for the second benchmark; relevance judgments alone are not reference answers. State the actual scope rather than implying unperformed QA evaluation.

**Done when:** SciFact is consumable by retrieval/evaluation, and saved generated answers with valid provenance can be scored and reproduced from documented commands.

### Member 2: sparse retrieval, RRF, and integration

- [ ] **R — Baselines:** coordinate BM25/dense runs on both benchmarks with Member 3. Use identical within-benchmark corpus/chunking and questions. Keep dense as the unenhanced pretrained embedding-similarity baseline.
- [ ] **P — RRF:** implement `sum(1 / (c + rank))` over the two ranked lists, joining by chunk ID. Record `c` and input depths; merge duplicates, use deterministic ties, and preserve score precision for confidence signals.
- [ ] **E — RRF checks:** verify a hand-calculated example, missing-list candidates, duplicates, query/build compatibility, and a no-term-match query. Resolve BM25 padding through fusion/agreement/scoring with Member 4 (A7).
- [ ] **P — Integration:** produce baseline and RRF runs on both benchmarks; hand fused candidates to Member 3 and final rankings to Member 1. Supply runnable commands/configurations for all five systems and the architecture diagram.
- [ ] **R/E — Performance:** record sparse, dense encoding/search, fusion, and overall query timings. Separate offline index building and cached-run fusion from live query latency. Claim parallel execution gains only when actually measured.
- [ ] **E — BM25 corrections:** reject non-finite parameters (A2), validate all query text before writing (A3), and use stable term accumulation if strict reproducibility is claimed (A5). Retain existing ID/checksum/top-k guards and add a regression for the already-correct length formula.

**Done when:** both benchmarks have traceable BM25/dense/RRF runs, tested fusion, documented execution, and comparable timing records.

### Member 3: dense retrieval, cross-encoder, and adaptive policy

- [ ] **E — Dense fixes:** resolve A1/A3/A6: positive depths/batch sizes, nonempty/unique/valid records, index size versus ID count, and valid unique FAISS neighbors. Fail clearly instead of writing sentinel/duplicate results or accepting duplicate query IDs.
- [ ] **E — Dense validation:** run a real small index/search on the execution machine; preserve existing document-length checks, prevent silent query truncation, check encoder/index compatibility, and record model revision, tokenizer, device, and library versions (A6).
- [ ] **P — Always-rerank:** implement the selected cross-encoder on the agreed RRF pool, initially 50 chunks. Record batch size, device, input truncation, candidate depth, and deterministic output ordering.
- [ ] **P — Adaptive policy:** define agreement and score-separation signals precisely, including their depths and score normalization. Log per-query signals and trigger/skip decisions; on a trigger use the same pool/reranker as always-rerank, otherwise return RRF.
- [ ] **P — Tuning:** use Member 4's evaluator on development data; save threshold sweeps and the selection rule, then freeze settings before held-out evaluation. Disclose any per-benchmark thresholds and tuning sets.
- [ ] **E — Validation:** confirm rerank-all reproduces always-rerank and skip-all reproduces RRF. Inspect whether confidence signals actually identify queries that benefit from reranking.
- [ ] **P — Evidence:** produce both reranked runs on both benchmarks. Save reranking rate, candidate/pair counts, defined model/batch invocation counts, stage timings, and frozen configurations.
- [ ] **E — Pool coverage:** measure recall/hit rate at the actual fused reranking budget. The milestone identifies pool size as a likely bottleneck; add one modest alternative budget if feasible, tune only on development data, and explain the choice.

**Done when:** both modes work, boundary checks pass, thresholds are frozen, and final runs plus decision/timing records are available.

### Member 4: evaluator, QA scoring, and analysis

- [ ] **R/E — Recover and verify:** import the existing evaluator/tests rather than starting over. Confirm its checksum chain, shared query set, paragraph deduplication, eligibility/exclusions, and treatment of missing/failed queries.
- [ ] **P — Preserve QASPER scoring:** use strict fully mapped eligibility, distinct-paragraph Recall@1/5/10/20/100, MRR@10, and hit rate; retain chunk-depth cross-checks. Report denominators and exclusions on each split. Do not generalize the milestone's equal scores at depth 100 into a guaranteed equality at every depth.
- [ ] **R/P — Extend to SciFact:** evaluate all five configurations with the selected relevance labels and documented unit. If labels are document-level, collapse chunk hits consistently before document-level Recall@10/MRR@10/nDCG@10.
- [ ] **E — Scorer checks:** retain/extend hand-computable tests for overlapping chunks, known ranks, no hits, missing queries, and BM25 padding. Explain padding treatment; do not apply a generic positive-score-only rule to dense or cross-encoder scores.
- [ ] **R/P — QA scoring:** evaluate generated answers separately from retrieval using answer F1 with explicit normalization and multi-reference aggregation. Define handling of yes/no (including valid `false`), extractive/free-form answers, unanswerable/disagreement cases, exclusions, and generation failures.
- [ ] **R/P — Performance:** resolve A4 using one observation per query and a common latency estimator; current rows repeat latency and manifest percentile conventions differ. Report mean latency and relevant breakdowns; add p50/p95, reranking rate/calls, and generation cost/usage where useful. Label cached or estimated timing accurately.
- [ ] **R/P — Final analysis:** provide retrieval tables for both benchmarks, separate QA results, and quality-versus-latency/reranking-rate comparisons. Compare adaptive against both RRF and always-rerank; explain improvements, regressions, and limits.
- [ ] **E — Focused diagnostics:** inspect useful/harmful reranks and skips; compare agreement-only versus gap-only or use another small supporting analysis. Candidate-pool coverage and MRR matter alongside Recall; avoid inferring quality from skipped calls alone.
- [ ] **R/E — Saved evidence:** save numerical table/plot inputs, configurations, query IDs, and example records. Keep compact evidence in a tracked location such as `results/`; local `runs/` is ignored. Match every report number to its source.

**Done when:** the verified evaluator supports both benchmarks, all five systems have final retrieval results, QA is separately scored, and report tables/analysis have identifiable supporting files.

## 4. Shared interfaces and experiment rules

Use the existing retrieval JSONL schema:

```json
{"query_id":"...","chunk_id":"...","rank":1,"score":0.71,"latency_ms":18.4}
```

- IDs resolve to the same prepared build; ranks are contiguous from 1, with no duplicate chunks or invalid/non-finite scores.
- Manifests identify benchmark/split, system/settings, corpus/query checksums, and model/run identity. Store confidence decisions and stage timing separately per query.
- **Member 1 -> all:** data, labels, IDs, provenance mappings. **Member 2 -> Member 3:** fused rankings. **Members 2/3 -> Member 1:** final rankings. **All -> Member 4:** runs, timing, configurations, and report text.
- Generation records contain query/system identity, answer, exact supplied context, supporting chunk/document IDs, model/prompt settings, timing, and failures. Reference answers never enter the retrieval index or generation prompt.
- Retain the milestone's fixed protocol unless changing it explicitly. Any changed metric/filter/pool definition requires an updated explanation and comparable results.
- Reranking cannot recover evidence outside its input pool. Measure the actual fused pool's coverage, not only either retriever's depth-100 coverage.
- A threshold sweep using cached scores is useful for development; final latency claims need measured execution or an explicitly labeled estimate.

## 5. Final report, README, and submission

**Everyone writes their own assigned sections of one shared, self-contained report.** Each owner supplies finished text/LaTeX, figures or examples, verified numbers, code/result pointers, references, lessons learned, and their AI usage disclosure. Member 4 combines and edits these contributions; they are not responsible for writing everyone's sections. All four review the complete report before submission.

| Writer | Sections/material they must supply |
|---|---|
| **Member 1 — Yu-An Chen** | Datasets/splits/counts, preprocessing and evidence mapping, generation setup, provenance, cited answer examples |
| **Member 2 — Wei-Po Lin** | BM25 and baseline execution/setup with Member 3, RRF, integration, architecture diagram, retrieval/fusion timing details |
| **Member 3 — Siang-Yu Cheng** | Dense model/index details, cross-encoder, adaptive signals/policy, threshold tuning, reranking measurements and limitations |
| **Member 4 — You-Hsiang Tsai** | Evaluation methodology, metrics, results/plots, experimental analysis; assemble introduction/key findings and the final paper from everyone's contributions |

Each owner prepares and uploads their own code/README package, including implementation files/functions, commands/configurations, our work versus reused code, result files supporting report claims, and AI disclosure. Everyone sends Member 4 their final package/link and version. Member 4 maintains the shared report-to-code/result index and handles report assembly, report upload, and shared submission checks.

| Required report content | Lead / contributors |
|---|---|
| Introduction: problem, retrieval motivation, solution overview of at most 1-2 paragraphs, actual contributions and findings | 4 assembles; all |
| Architecture diagram; processing/chunking, indexing, retrieval, adaptive logic, generation, provenance | 2; 1/3 |
| Algorithms, implementation choices, original versus reused components | Each owner |
| Both benchmarks, workloads/splits/counts, matching rules, baselines, metrics, hardware/software/model settings | 1/4; 2/3 |
| Retrieval results on both benchmarks, separate QA results, cited answer examples | 4; 1/2/3 |
| Efficiency, trade-offs, supporting analyses, limitations, design evolution/failed attempts, lessons learned | All |

### Submission ownership

These are operational assignments for this plan, not additional course requirements. They preserve the current implementation split.

| Deliverable/action | Primary owner | Verification / handoff |
|---|---|---|
| Write assigned report sections and verify component-specific claims | **Each member** | Send finished text, figures, references, lessons learned, and AI disclosure to Member 4 |
| Prepare and upload code/README package or push component files to the shared repository | **Each member individually** | Verify own files/results/access; send final link/version and upload confirmation to Member 4 |
| Maintain the shared index linking report sections to all code packages and results | **Member 4** | Each owner supplies exact implementation/configuration/result pointers |
| Collect report sections, assemble disclosures, compile/check the final PDF | **Member 4** | Everyone reviews their claims; Member 4 checks overall consistency, formatting, and page limit |
| **Upload the final report PDF to Canvas and verify shared submission completeness** | **Member 4** | Check uploaded PDF, all code-package links/confirmations, staff access, and submission receipts |
| Submit the team dynamics assessment | **Each member individually** | All four confirm completion; nobody submits another person's assessment |

Individual code/README uploads are the team's planned workflow; the assignment permits a code ZIP or repository link but does not explicitly specify separate per-member Canvas submissions. Use the available submission slots. If Canvas requires one group submission, everyone supplies their package/link to Member 4, who includes all code packages or the shared repository link with the report.

Final completion checks:

- [ ] **E — Writing handoff:** all four deliver their own report text, package/README links, references, lessons learned, and AI disclosures to Member 4; all four review the final report and verify their own claims.
- [ ] **R — Report:** provided LaTeX template; PDF; maximum six main pages excluding references and AI Usage Statement; readable architecture diagram, figures/tables, defined metrics/units/workload sizes.
- [ ] **R — Attribution:** identify original/reused code and cite external sources. Include the AI Usage Statement describing tools/purposes, substantial assistance, and verification; identify substantial AI-generated code in the README.
- [ ] **R — README:** map major report components/experiments to actual files/functions, our contributions, commands/configurations, and result files behind key tables/figures.
- [ ] **E — Consistency:** update stale preprocessing/dependency documentation. Remove obsolete planning/change markup from final prose, explain actual design evolution, and verify model/context-limit and hardware claims against recorded configurations. Replace the old December 15 deadline.
- [ ] **E — Evidence:** check all final numbers against saved results; distinguish train findings from held-out results and reported milestone claims from independently recovered artifacts. Keep failed/negative results honest.
- [ ] **R — Code/data:** submit a documented ZIP or repository link accessible to staff. For files over 100 MB, provide download/generation instructions rather than including them directly.
- [ ] **E — Package:** verify required files are committed/included, compact results survive packaging, dependencies/models/environment are documented, and the rendered PDF meets the page limit.
- [ ] **E — Final version:** each member identifies their final code commit/branch or ZIP version; Member 4 records all versions against the final report. Each owner checks their submitted archive/link and staff access; local untracked or ignored files are not included automatically.
- [ ] **R/E — Delivery:** everyone uploads/provides their code/README package as assigned above; Member 4 submits the report, includes code if one group submission is required, and verifies all deliverables/receipts by December 7 at 11:59 p.m. **Every member individually submits the team dynamics form and confirms completion.**

Staff will inspect documentation, attribution, key code, and correspondence with the report rather than execute the code for functionality grading. Clear implementation/evidence pointers are therefore essential.

## 6. Suggested checkpoints

| Target | Completion gate |
|---|---|
| **Dec 2-3** | Recover milestone artifacts; SciFact ready; shared evaluator/protocol working; first RRF/reranking/generation examples |
| **Dec 4** | All five configurations integrated on a small workload; development tuning and both benchmark adapters work; methods/setup drafted |
| **Dec 5** | Settings frozen; held-out retrieval runs on both benchmarks, fixed QA workload, and timing evidence collected |
| **Dec 6** | Analysis, plots, cited examples, complete report draft, README map, and disclosures assembled |
| **Dec 7** | Cross-check code/results/PDF/access, submit report/code, and complete individual forms before the deadline |

If necessary, reduce optional sweeps or use a justified fixed QA/SciFact subset. Preserve both-benchmark retrieval, the required baselines, evidence for the adaptive method, separate QA/provenance, and submission obligations. Any scope reduction must be documented.

**Ready to submit when:** every claimed method has code, every reported result has saved evidence, the final report/README agree, and all submission items are delivered.
