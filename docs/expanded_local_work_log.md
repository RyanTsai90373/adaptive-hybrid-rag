# Local expanded work log — December 5, 2026

Scope: the user's request to work on reranking, retrieval evaluation, QA scoring and timing locally. No GitHub push has been made for this work.

## Latest status — supersedes the earlier progress notes below

- Retrieval: provisional held-out results for BM25, dense, RRF, always-rerank and adaptive are in `runs/evaluation-heldout-v1/`. The new evaluator's QASPER BM25 train Recall@10 agrees with the milestone to four decimals, but the full evaluator has not been independently audited against Member 4's implementation. QASPER held-out has 646 eligible questions; SciFact has 300. Chunk depth 100 limits the number of distinct evaluation units.
- Reranking: pinned cross-encoder revision `233902d25c440f23af6f7d6e94d2946bac0bee0a` was used for both held-out datasets. A policy was selected using train data only and stored in `runs/rerank-dev/adaptive-policy-v1.json` before held-out cross-encoder scores were produced. The choice is an experimental local policy, not a prospective team-wide agreement. Held-out scores, always/adaptive runs and decisions are under `runs/rerank-heldout/`.
- Adaptive timing: actual conditional runs are in `runs/rerank-heldout/*-adaptive-live.*`; their rankings match the corresponding cached adaptive rankings. SciFact reranked 162/300 queries and QASPER 745/1005. The measured stage excludes retrieval, fusion, model loading, warmup and writing; it is not end-to-end latency. Existing baseline timing remains a single uncontrolled development run.
- QA: all five systems have 30 fixed QASPER held-out input packets in `runs/qa-heldout-30/`. This sample is small, excludes unanswerable/incompletely mapped examples, and was selected after baseline rankings were produced, without consulting their scores. No actual answer or QA score has been produced. SciFact qrels provide no reference answers. Two one-question train smoke attempts with local Qwen3 8B timed out (180 seconds at context 8192; 290 seconds at context 6144). Their failure records are under `runs/qa-smoke/`; the local Ollama server was stopped to release resources. Do not interpret timeout rows as generated answers.
- Verification: focused BM25, RRF, timing, retrieval metric, reranking policy and QA metric tests passed (18 tests total). Ranking consistency does not prove retrieval quality or end-to-end reproducibility.
- Delivery: the existing `runs/member2-complete-handoff.zip` predates this expanded work and omits it. No package or rankings have been sent to teammates. Local runs and indexes are Git-ignored; these new scripts and this log are uncommitted.

## Earlier progress notes (historical; some statuses below are outdated)

## Checklist status at start

- Member 2 BM25 checks and RRF implementation exist; train and held-out BM25/dense/RRF runs exist for both benchmarks and RRF scores/ranks were independently recomputed.
- A diagram and local transfer archive exist; actual delivery to Members 1/3 has not been verified.
- Prior timing is one sequential development run on an M1; it is not controlled repeated-trial or measured end-to-end adaptive latency.

## Retrieval evaluator — in progress

`scripts/evaluate_retrieval.py` implements QASPER paragraph-level and SciFact document-level scoring, deduplicating child chunks by best rank and excluding explicitly marked BM25 padding. It checks corpus, query, label and run hashes. It reports Recall and hit at 1/5/10/20/100, MRR@10 and binary nDCG@10. The QASPER eligibility rule is `all_evidence_mapped` with nonempty gold paragraph IDs. Depth 100 distinct units is bounded by 100 input chunks; fewer than 100 distinct units can be observed. QASPER train BM25 Recall@10 = 0.1418927644, consistent with 0.1419 in the milestone; this is a cross-check, not validation of all cases.

Development JSON outputs for BM25, dense and RRF were rerun with provenance checks under ignored `runs/evaluation-dev-v2/`. Synthetic tests cover document deduplication and tampered qrels. Real held-out metrics and independently recovered milestone evaluator remain outstanding.

## Reranking and adaptive gate — in progress

`scripts/rerank_candidates.py` scores the first 50 fused chunks with a cross-encoder. Inputs are checksum-verified; outputs record score and per-query timing. `scripts/apply_rerank.py` can apply always or a frozen adaptive gate to cached scores. Cached scoring time is not an online adaptive timing measurement. A train-only policy selection implementation is in `scripts/tune_rerank_policy.py`; it has not yet been run or fully validated.

An initial SciFact train run used `cross-encoder/ms-marco-MiniLM-L6-v2` but did not record a revision. A repeat pinned to `233902d25c440f23af6f7d6e94d2946bac0bee0a` completed; QASPER train is in progress. SciFact train always-rerank Recall@10 was 0.82769 compared with RRF 0.82682; both are development values and do not establish held-out benefit. Model input pairs are limited to 512 tokens and can be truncated. Held-out runs require a policy selected on train and are not yet performed. Cross-encoder scores can differ by hardware/model precision; report actual configuration.

## QA scoring — in progress

`scripts/evaluate_qa.py` defines QASPER token F1 with multiple references, yes/no including false, explicit exclusion and failure accounting, and checksum-checked answer inputs. Unit and synthetic integration tests exist. No real QA answers have been generated or scored in this phase; SciFact qrels do not include answer text. The specified local `qwen3:8b`/Ollama is not installed here, and needs a capacity assessment before running on an 8 GB Mac. Never present synthetic test results as QA experiment results.

An attempted Homebrew installation of Ollama was interrupted before installation because it proposed unrelated dependency upgrades; downloaded Homebrew cache may remain. An Ollama executable from the downloaded Homebrew bottle was unpacked under ignored `runs/local-tools/` without installing it globally. No server, Qwen model download, or QA generation has been started. The model card lists the Qwen3 8B download as 5.2 GB; available disk was approximately 12 GiB during this work.
