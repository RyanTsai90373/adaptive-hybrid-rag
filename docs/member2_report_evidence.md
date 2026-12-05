# Member 2: evidence for writing

This is a factual working note, not report prose. Verify all claims and numbers against the final runs before writing the report.

- Sparse retrieval: `scripts/build_bm25_index.py` and `scripts/bm25_retrieve.py`; Unicode word tokenizer, BM25 defaults k1=1.5 and b=0.75. Output uses chunk IDs and explicit padding flags.
- Hybrid: `scripts/rrf_retrieve.py` sums reciprocal rank contributions; defaults k=60 and input/output depth 100. Deterministic ties use chunk ID. Marked BM25 padding is excluded. These are development defaults until agreed and frozen.
- The RRF run manifest records hashes and offline fusion time. This time excludes the input retrieval and file loading; it is not end-to-end latency.
- Local development QASPER train BM25: 2,593 queries, 259,300 rows, 400 padding rows. SciFact train: 809 queries, 80,900 rows, no padding rows. See sibling run manifests for settings, timings and hashes. These are not held-out retrieval quality results.
- Architecture figure: `docs/architecture.pdf` and `docs/architecture.png`; source: `scripts/draw_architecture.py`. It represents the proposed complete system, including components owned by other members, and requires confirmation against the final implementation.
- Reused components include FAISS and BGE-M3. Cite their primary sources and the RRF publication in the final report; verify the exact sources used by the team.
- Substantial AI coding assistance was used for changes to BM25 validation, RRF, tests and documentation. Record actual use and team verification in the required disclosure.
