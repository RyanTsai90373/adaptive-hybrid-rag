# Member 2 handoff: BM25, dense retrieval, RRF and timing

## Getting the artifacts

Clone this repository and extract `handoff/member2-retrieval-v1.zip` into a separate directory. The archive includes QASPER and SciFact processed train/held-out data, BM25/dense/RRF rankings, manifests, and the architecture diagram. SHA-256: `b71bb48803f98344cb923e09439f0d437f55ea978d7bab18e891bed031075aeb`. Its embedded documents are historical; use the current repository documentation for later updates. It contains index manifests but not complete indexes. Build indexes as described in README when needed. Complete raw runs outside this archive and indexes remain Git-ignored.

## Five responsibilities

1. BM25: `scripts/build_bm25_index.py`, `scripts/bm25_retrieve.py` implement parameter and query validation, deterministic accumulation and explicit padding. Regression tests: `tests/test_bm25_pipeline.py`.
2. RRF: `scripts/rrf_retrieve.py` combines ranked runs, rejects duplicate chunks, excludes marked BM25 padding and breaks ties by chunk ID. `scripts/verify_rrf_run.py` recomputes rankings and scores.
3. Runs: archive paths `runs/qasper-dev-provisional/` and `runs/scifact-test-provisional/` contain BM25, dense and RRF rankings and manifests. QASPER dev has 1,005 queries; SciFact test has 300. Train runs are also included. Rankings and checksums were validated; this is not independent validation of retrieval quality. Settings: `docs/member2_final_settings.json`.
4. Commands, settings and measurements: see `docs/member2_pipeline_benchmark.md` and `docs/member2_online_timing.md`. Stage timing records are in `results/member2-heldout-timing-v1/`; retrieval-through-fusion records are in `results/member2-online-timing-v1/`, and wrapper validation is in `results/member2-wrapper-validation-v2/`. Both full held-out datasets were run three times for the in-process retrieval-plus-fusion timing; all 3,915 rankings matched the reference. Timings exclude initialization, writing, reranking, generation and network, and were collected on a shared Mac rather than under controlled load.
5. Architecture: `docs/architecture.pdf` (source `docs/architecture.mmd`). The diagram describes the planned full system and should be checked against the final team implementation.

## Member 1 and Member 3

Member 1: resolve ranking `chunk_id` values against the matching processed corpus for passage text and provenance. Member 3: use the first 50 RRF chunks per query as the candidate pool; use the same pool for always/adaptive reranking. Both should use matching dataset split, manifests and query IDs. The archive does not include the later experimental reranking runs or QA results.

## Caveats

BM25 and dense depth 100; RRF k=60 and depth 100; dense BGE-M3 float16/MPS. Settings were confirmed after held-out runs existed, not through a prospective team-wide freeze. Original index manifests do not pin the model revision. QASPER has 58 and SciFact 2 identical question texts across train and held-out, despite distinct IDs. No actual answer-generation results are included. Substantial AI assistance was used; team members must review the work and disclose actual use. Uploading files does not itself confirm that teammates have received or integrated them.
