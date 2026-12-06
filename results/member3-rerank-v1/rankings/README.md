# Member 3 held-out rankings (compressed)

`gunzip -k <file>.jsonl.gz` restores the exact bytes whose SHA-256 is recorded in the
sibling `*.manifest.json` (gzip `-n`, so archive metadata does not change the content).

| File | System |
|---|---|
| `always.jsonl.gz` | always-rerank (RRF top-50 re-sorted by the cross-encoder, RRF 51–100 appended) |
| `adaptive.jsonl.gz` | adaptive-rerank, shared frozen gate (`../adaptive-policy.json`) |
| `adaptive-pb.jsonl.gz` | adaptive-rerank, per-benchmark frozen gate |
| `*.decisions.jsonl.gz` | per-query gate decision and signals (`*-live` = measured live run) |
| `scores.jsonl.gz` | cached cross-encoder scores for the 50-chunk pool + agreement/gap signals |

Rows follow the shared run schema (`query_id`, `chunk_id`, `rank`, `score`, `latency_ms`);
`score` is `1/rank`. Resolve `chunk_id` against `data/processed/<dataset>/<split>/corpus.jsonl`.
The BM25/dense/RRF inputs are `runs/<dataset>-<split>-provisional/` from
`handoff/member2-retrieval-v1.zip`.
