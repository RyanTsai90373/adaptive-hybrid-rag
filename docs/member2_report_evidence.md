# Member 2: evidence for writing

This is a factual working note, not report prose. Verify all claims and numbers against the final runs before writing the report.

- Sparse retrieval: `scripts/build_bm25_index.py` and `scripts/bm25_retrieve.py`; Unicode word tokenizer, BM25 defaults k1=1.5 and b=0.75. Output uses chunk IDs and explicit padding flags.
- Hybrid: `scripts/rrf_retrieve.py` sums reciprocal rank contributions; k=60 and input/output depth 100 were selected. Deterministic ties use chunk ID. Marked BM25 padding is excluded. See the settings file for the timing of the selection.
- The RRF run manifest records hashes and offline fusion time. This time excludes the input retrieval and file loading; it is not end-to-end latency.
- Local development QASPER train BM25: 2,593 queries, 259,300 rows, 400 padding rows. SciFact train: 809 queries, 80,900 rows, no padding rows. See sibling run manifests for settings, timings and hashes. These are not held-out retrieval quality results.
- Architecture figure: `docs/architecture.pdf` and `docs/architecture.png`; source: `scripts/draw_architecture.py`. It represents the proposed complete system, including components owned by other members, and requires confirmation against the final implementation.
- Reused components include FAISS and BGE-M3. Cite their primary sources and the RRF publication in the final report; verify the exact sources used by the team.
- Primary source pointers: [RRF (Cormack et al., SIGIR 2009)](https://doi.org/10.1145/1571941.1572114); [BGE-M3 paper](https://arxiv.org/abs/2402.03216); [BGE-M3 model card](https://huggingface.co/BAAI/bge-m3); [FAISS library paper](https://arxiv.org/abs/2401.08281). Check the final bibliography against what was actually used.
- Held-out corpus/query counts, verification and run paths are in `docs/member2_stage_log.md`; settings and their after-run confirmation are in `docs/member2_final_settings.json`. Evaluation quality remains unverified.
- Substantial AI coding assistance was used for changes to BM25 validation, RRF, tests and documentation. Record actual use and team verification in the required disclosure.
