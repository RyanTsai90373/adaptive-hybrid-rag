# Adaptive Hybrid RAG

Adaptive Hybrid RAG explores the trade-off between retrieval quality and latency
in retrieval-augmented generation. The approach combines BM25 and dense retrieval
using Reciprocal Rank Fusion (RRF), then uses confidence in the fused ranking to
decide when to apply cross-encoder reranking.

## Getting started

Use **Python 3.11**. Run these commands from the repository root to create an
environment and install dependencies. If `.venv` already exists, reuse it and
skip the first command.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The preprocessing and generation scripts use only the Python standard library.
The requirements file pins the analysis and dense retrieval dependencies.

## Download QASPER

Download the original QASPER v0.3 train/dev archive and extract its JSON files:

```bash
mkdir -p data/raw/qasper

curl --fail --location \
  --output data/raw/qasper/qasper-train-dev-v0.3.tgz \
  https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz

tar -xzf data/raw/qasper/qasper-train-dev-v0.3.tgz \
  -C data/raw/qasper \
  qasper-train-v0.3.json qasper-dev-v0.3.json
```

The download is a gzip-compressed tar archive (`.tgz`); the extracted datasets
are JSON files, each keyed by paper ID. The resulting paths are:

```text
data/raw/qasper/qasper-train-v0.3.json
data/raw/qasper/qasper-dev-v0.3.json
```

## Prepare QASPER

First create source paragraphs and retrieval chunks, then map the questions'
annotated evidence to those sources:

```bash
python scripts/prepare_qasper.py \
  data/raw/qasper/qasper-train-v0.3.json \
  --split train --output-dir data/processed/qasper/train

python scripts/map_qasper_evidence.py \
  data/raw/qasper/qasper-train-v0.3.json \
  --processed-dir data/processed/qasper/train
```

To prepare dev, use its input file and output directory:

```bash
python scripts/prepare_qasper.py \
  data/raw/qasper/qasper-dev-v0.3.json \
  --split dev --output-dir data/processed/qasper/dev

python scripts/map_qasper_evidence.py \
  data/raw/qasper/qasper-dev-v0.3.json \
  --processed-dir data/processed/qasper/dev
```

Chunks default to **180 words with 30 words of overlap** and stay within one
source paragraph. Change these values with `--chunk-words` and `--overlap-words`.
The scripts refuse to overwrite existing outputs. For another configuration,
choose a new output directory and use it for both commands.

## QASPER generated files

Each processed split contains:

| File | Contents |
|---|---|
| `corpus.jsonl` | Searchable chunks, source IDs, metadata, and word/character offsets |
| `paragraphs.jsonl` | Complete source paragraphs and abstracts |
| `queries.jsonl` | All questions and their IDs |
| `gold.jsonl` | Original human answers and evidence-to-source mappings |
| `evidence_audit.jsonl` | Evidence that needs attention before paragraph-based evaluation |
| `manifest.json` | Input checksum, chunk settings, counts, and corpus checksums |
| `evidence_manifest.json` | Mapping input/output checksums and coverage counts |

JSONL files contain one JSON object per line. Index `corpus.jsonl`, read questions
from `queries.jsonl`, and join reference annotations from `gold.jsonl` using
`query_id`. Keep reference answers and evidence outside retrieval indexes.

Raw datasets and generated outputs are excluded from Git. Small manifest copies
under `data/manifests/` record reproducible dataset builds.

See [the preprocessing reference](docs/preprocessing.md) for ID relationships,
evidence-matching rules, limitations, experiment conventions, and manifest usage.

## Prepare BEIR-SciFact

Download the official BEIR archive and verify the pinned SHA-256 before preparing
its upstream train and test splits. No extraction or additional packages are needed:

```bash
mkdir -p data/raw/beir-scifact
curl --fail --location \
  --output data/raw/beir-scifact/scifact.zip \
  https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip

echo '536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165  data/raw/beir-scifact/scifact.zip' | shasum -a 256 -c -

python scripts/prepare_scifact.py data/raw/beir-scifact/scifact.zip \
  --split train --output-dir data/processed/scifact/train
python scripts/prepare_scifact.py data/raw/beir-scifact/scifact.zip \
  --split test --output-dir data/processed/scifact/test
```

The script checks the archive checksum and refuses nonempty output directories.
The existing index/retrieval commands accept these processed directories. Index
`corpus.jsonl`, read `queries.jsonl`, and keep document-level `qrels.jsonl`
separate. Raw and processed files remain Git-ignored; small manifests are in
`data/manifests/`. See [SciFact preprocessing](docs/preprocessing.md#scifact)
for chunking, IDs, split policy, and QA limitations.

Run the [data validation commands](docs/preprocessing.md#validation) to check
either dataset against its sources and manifests before building indexes.

## Sparse retrieval (BM25)

Build a BM25 index over the same corpus used for dense retrieval, then retrieve
the top 100 chunks for every question:

```bash
python scripts/build_bm25_index.py \
  --processed-dir data/processed/qasper/train \
  --output-dir data/indexes/qasper-train-bm25

python scripts/bm25_retrieve.py \
  --index-dir data/indexes/qasper-train-bm25 \
  --processed-dir data/processed/qasper/train \
  --output runs/qasper-train/bm25.jsonl
```

The implementation lowercases Unicode word tokens and uses BM25 with `k1=1.5`
and `b=0.75` by default. The index and retrieval commands verify checksums so
an index cannot be accidentally used with a different corpus. The run uses the
same JSONL schema as dense retrieval: `query_id`, `chunk_id`, `rank`, `score`,
and `latency_ms`.

## Dense retrieval

For low-memory local indexing use `--device cpu --batch-size 1` and set
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false`.
The builder tokenizes one chunk and adds one embedding batch at a time; FAISS
still keeps the complete index in memory. Both train corpora were indexed and
retrieved locally on an 8 GB M1 using MPS, batch size 1, and `--model-dtype
float16`. Their RRF runs were independently checked; this does not verify
retrieval quality. Float16 may change rankings and must be labeled separately
from float32. See `docs/member2_stage_log.md` for held-out status and remaining
decisions. The environment must have compatible PyTorch, FAISS and Sentence
Transformers versions.

Embed a prepared split with `BAAI/bge-m3` and build an exact FAISS index, then
retrieve the top 100 chunks for every question:

```bash
python scripts/build_dense_index.py \
  --processed-dir data/processed/qasper/train \
  --output-dir data/indexes/qasper-train-bge-m3

python scripts/dense_retrieve.py \
  --index-dir data/indexes/qasper-train-bge-m3 \
  --processed-dir data/processed/qasper/train \
  --output runs/qasper-train/dense-bge-m3.jsonl
```

The model accepts up to 8,192 tokens; the longest QASPER chunk is about 1,100,
so no chunk is truncated. The index builder refuses to run if any chunk would
exceed the model limit. Embeddings are normalized, so scores are cosine
similarities. The first run downloads the model (about 2.3 GB).

Each line of the run file is one retrieved chunk:

```json
{"query_id": "qasper:...", "chunk_id": "qasper:...", "rank": 1, "score": 0.71, "latency_ms": 18.4}
```

`latency_ms` is per query (query encoding plus index search, after a warm-up
query) and repeats on each of that query's rows. A `.manifest.json` next to the
run records the model, device, latency summary, and checksums. Indexes and runs
are excluded from Git.

`dense_retrieve.py` validates every input before writing output: depth must be
positive and no larger than the index, index and ID counts must match, query IDs
must be unique with nonempty text, queries that the encoder would truncate are
refused, the model dimension must equal the index dimension, and FAISS `-1`
sentinels or duplicate neighbors abort the run (a failed run deletes its partial
file). `--revision` pins the model; the manifest records the resolved revision,
dtype, device and library versions. Tests: `tests/test_dense_retrieve.py`.

## Hybrid RRF retrieval

Report and handoff pointers: [Member 2 evidence](docs/member2_report_evidence.md),
[handoff](docs/member2_handoff.md), [architecture PDF](docs/architecture.pdf)
and [diagram source](scripts/draw_architecture.py). See [local timing](docs/member2_local_timing.md)
and [repeated held-out pipeline commands and timing](docs/member2_pipeline_benchmark.md)
and [retrieval-through-fusion timing](docs/member2_online_timing.md)
and the [stage log](docs/member2_stage_log.md) for current evidence and pending work. Local development BM25 run
manifests live under `runs/qasper-train/` and `runs/scifact-train/`; runs are
Git-ignored and must be transferred separately or regenerated.

Held-out retrieval runs for QASPER dev and SciFact test are under
`runs/qasper-dev-provisional/` and `runs/scifact-test-provisional/`. Both were
generated locally using the preselected development settings and verified for
run integrity, not retrieval quality. See `scripts/local_heldout_provisional.sh`
and `docs/member2_stage_log.md`. Member 2 confirmed the chosen settings after
the runs were produced; this is not a prospective team-wide freeze. See
`docs/member2_final_settings.json`. Do not tune repeatedly on held-out results.

Run BM25 and dense retrieval on the same prepared split, then fuse their runs:

```bash
python scripts/rrf_retrieve.py --processed-dir data/processed/qasper/train \
  --bm25-run runs/qasper-train/bm25.jsonl \
  --dense-run runs/qasper-train/dense-bge-m3.jsonl \
  --bm25-index-manifest data/indexes/qasper-train-bm25/bm25_index_manifest.json \
  --dense-index-manifest data/indexes/qasper-train-bge-m3/dense_index_manifest.json \
  --output runs/qasper-train/rrf.jsonl --k 60 --input-depth 100 --output-depth 100
```

Use corresponding prepared directories and runs for SciFact. The script validates
checksums and IDs, rejects duplicate chunks and malformed ranks, excludes explicitly
marked BM25 padding, and orders ties by chunk ID. Regenerate older BM25 runs that
lack `is_padding`. The recorded per-query time measures offline fusion only, not
end-to-end retrieval. Member 2 chose k=60 and input/output depth 100. Empty candidate sets have no output rows;
check query coverage before handing runs to other components.

The BM25 validation changes and RRF implementation received substantial AI coding
assistance and require team review and validation before submission.

## Cross-encoder reranking and adaptive policy

Member 3's component. Method, frozen thresholds, results and the report-to-code
map are in [docs/member3_reranking.md](docs/member3_reranking.md); compact
evidence is in `results/member3-rerank-v1/`. With the prepared data and the
BM25/dense/RRF runs from `handoff/member2-retrieval-v1.zip` in place, one
command reproduces train scoring, threshold selection, held-out always/adaptive
runs, live adaptive timing, verification and evaluation:

```bash
bash scripts/run_member3_rerank.sh
```

## End-to-end cited QA (final run)

`scripts/run_member3_qa.sh` runs the final QA experiment with the commands
below: a fixed 100-question QASPER dev workload, top-10 chunks (16,000
characters) from each of the five systems, frozen `qwen3:8b` settings
(`num_ctx` 16384), cited generation, token-F1 scoring and a summary with
provenance checks and examples (`scripts/summarize_member3_qa.py`). Results,
compressed answer files and the frozen configuration are in
`results/member3-qa-v1/`; see `qa-examples.md` for answers with their cited
chunks and papers. SciFact has no reference answers and is evaluated for
retrieval only.

## Prepare generation inputs

`scripts/prepare_generation_inputs.py` converts any system's chunk-ranked JSONL
run into question/context packets without model calls or reading gold/qrel files.
Use one workload JSON file across compared systems. For example, save this
development workload as `runs/qa-workload.json`:

```json
{
  "workload_id": "qasper-train-smoke-v1",
  "dataset": "qasper",
  "split": "train",
  "query_ids": ["qasper:74b0d3ee0cc9b0a3d9b264aba9901ff97048a897"]
}
```

After producing a BM25 run with the commands above, prepare its inputs with:

```bash
python scripts/prepare_generation_inputs.py \
  --processed-dir data/processed/qasper/train \
  --run runs/qasper-train/bm25.jsonl \
  --index-manifest data/indexes/qasper-train-bm25/bm25_index_manifest.json \
  --workload runs/qa-workload.json --system-id bm25 --run-id bm25-train-smoke \
  --retrieval-depth 10 --context-chars 16000 \
  --output runs/qasper-train/bm25-generation-inputs.jsonl
```

Depth counts original chunk ranks before filtering. Selection follows ascending
rank, keeps the first occurrence of exact repeated text, and includes whole
chunks until the next would exceed the character budget. Different overlapping
chunks remain eligible. The budget counts Unicode characters in the exact
rendered context, including source/citation metadata; it is not a model token
limit. These example settings are for development, not frozen final settings.

Each packet retains workload/query/system/run IDs, exact `model_input` (only
`question` and `context`), supplied source text/IDs and `C1`, `C2`, ... citation
labels, plus selection/omission details. Missing rankings, empty context and a
context too large to fit receive explicit statuses; every workload ID is kept.
Malformed ranks/IDs/scores fail before output is written. Only explicitly marked
`is_padding: true` rows are dropped; unmarked zero scores are retained and counted.

A sibling manifest records workload/input hashes, selection settings and run
provenance. Existing BM25/dense runs need their linked `--index-manifest` to
verify corpus identity. Other systems can provide a sibling run manifest with
`corpus_sha256`, `input_sha256["queries.jsonl"]`, and
`output_sha256["<run filename>"]`. Runs without sufficient metadata are marked
`unverified`, for development inspection only; mismatched hashes are rejected.

Member 4 must agree on the fixed QA workload, reference/scoring policy and answer
record format; the team must freeze selection settings and padding handling
before final generation. The proposed answer handoff keeps the packet identities,
answer/status, supporting IDs, exact context, model/prompt settings, timing and
errors. Generation consumes these packets; Member 4 owns answer F1 scoring.

## Generate cited answers

Use a local Ollama server with `qwen3:8b`. The generator uses the same
[fixed prompt](prompts/cited_qa_v1.txt), temperature 0, seed 0 and JSON response
schema for every system. The [raw generation API](https://docs.ollama.com/api/generate)
and [Qwen non-thinking format](https://huggingface.co/Qwen/Qwen3-8B/blob/main/tokenizer_config.json)
make the exact prompt explicit. Ollama >=0.40.11 is the verified baseline for
[disabling truncation and context shifting](https://github.com/ollama/ollama/blob/v0.40.11/api/types.go).

Start `ollama serve` in a separate terminal if needed, then:

```bash
ollama pull qwen3:8b
python scripts/generate_answers.py \
  --inputs runs/qasper-train/bm25-generation-inputs.jsonl \
  --output runs/qasper-train/bm25-answers.jsonl \
  --num-ctx 8192 --num-predict 512 --timeout 120
```

These are development settings. The script checks the installed model's digest,
architecture, tokenizer and context capacity; requests never truncate or shift
context. A conservative raw-prompt UTF-8 byte token bound reserves space for the
full output. It can reject inputs that tokenization would fit; increase the
explicit context setting within the actual model capacity or prepare smaller
contexts. No text is silently shortened. The loaded model digest and effective
context size are checked after each request.

Answer JSONL retains query/workload/system/run IDs, exact request and supplied
context, model identity/settings, raw response, timing/usage, citations and
supporting chunk/document IDs. Citation checks establish membership in supplied
context, not answer correctness or entailment. Insufficient evidence, invalid
citations, missing context, token limits, timeouts and request failures have
explicit statuses; failed answers stay null with raw output/error details saved.
There is one request attempt, with no repair prompt or automatic retries.

A sibling manifest saves settings, hashes and status/failure counts. A nonzero
exit reports failures; interrupted runs have `complete: false`. Use a fresh
output path to rerun. Gold/reference files are not read. Outputs remain Git-ignored.

Development runs accept train only. Held-out/final generation requires
`--phase final --freeze-config path/to/team-frozen.json`. The configuration binds
dataset/split/workload, input hashes, selection/generation settings, model digest
and each system's final ranking hash; see `check_freeze` in
[`scripts/generate_answers.py`](scripts/generate_answers.py). Create that team
configuration after agreement with Member 4 and receipt of final rankings.
