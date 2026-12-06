# Adaptive Hybrid RAG

Adaptive Hybrid RAG explores the trade-off between retrieval quality and latency
in retrieval-augmented generation. The approach combines BM25 and dense retrieval
using Reciprocal Rank Fusion (RRF), then uses confidence in the fused ranking to
decide when to apply cross-encoder reranking.

## Final report and evaluation evidence

The complete report source is [docs/report/final_report.tex](docs/report/final_report.tex).
Build it with `bash docs/report/build.sh` (Tectonic and Python `pypdf` required;
report-only Python dependencies are in `docs/report/requirements.txt`). The build
checks the six-page main-text limit, excluding references and the AI statement.
The source follows the `acmart` `sigconf,nonacm` format of our milestone. The
instructor's read-only Overleaf link currently returns an error, so exact parity
with that original template still requires confirmation.

The final assembly audit is [results/member4-evaluation-v1/audit.json](results/member4-evaluation-v1/audit.json).
It independently re-scores all ten held-out retrieval results and all five saved
QA answer files, checks their workload and provenance, and reconciles the
milestone BM25 train metrics. Numerical table inputs are `retrieval.csv`,
`qa.csv`, and `latency.csv` in the same directory; the report consumes generated
LaTeX tables in `docs/report/generated/`. The latency CSV copies saved M5
aggregate measurements; it does not independently recompute percentiles from
the unavailable raw M5 timing files. No model inference is needed for the audit.

To reproduce the audit without overwriting committed evidence:

```bash
evaluation_check_dir=$(mktemp -d /tmp/rag-evaluation.XXXXXX)
python3 scripts/verify_final_evaluation.py \
  --output-dir "$evaluation_check_dir/results" \
  --table-dir "$evaluation_check_dir/tables"
```

The command reads matching prepared data and baseline runs from the included
`handoff/member2-retrieval-v1.zip`, and decompresses reranking and QA artifacts
only into a temporary directory. Original source artifacts remain unchanged.
The old milestone evaluator, its three tests and six index/run/evaluation
manifests were recovered unchanged from
`origin/BM25` at `e09394476d7ce3093abedf72c8c4c9ca7be63ef0`.
The historical float32 dense run itself is absent from that archive, so recovery
of its summary is not a new independent dense inference/re-scoring result.
The handed-off BM25 train run also differs in bytes from the original milestone
manifest. Both scorers reproduce its historical quality metrics on that run;
this does not reproduce the original timing measurements. Newly recomputed
per-query records are saved as `milestone-bm25-per-query.jsonl.gz` in the audit
directory, labeled as recomputed rather than recovered original output.
The current final scorer is `evaluate_retrieval.py`; `eval_retrieval.py` is the
separate historical QASPER evaluator. Its automatic nonpositive BM25 filtering
is historical behavior, not the current general padding rule.

The archive also contains historical documentation. Treat the current README,
report and component references under `docs/` as authoritative; the embedded
notes describe the archive's creation, not the final evaluation status. Keep
the archive unchanged so its recorded checksums and evaluation inputs remain
valid. For model-based reproduction, copy its `data/processed/`, index manifests
under `data/indexes/`, and `runs/` into the matching repository directories;
build complete indexes using the commands below. The offline audit reads the
archive directly and needs no manual extraction.

After building/reviewing the report, `python3 scripts/package_submission.py`
creates a local `submission/` directory with the PDF, a code/evidence ZIP and a
SHA-256 manifest. It includes the handed-off archive needed by the offline
evaluation audit (under the course's 100 MB per-file limit). Use `--output-dir`
with a fresh path for subsequent versions. Packaging includes local uncommitted
source changes and records that fact; it does not create a Git commit or upload
anything. `submission/` is Git-ignored to prevent archiving archives recursively.

### Report-to-code and results index

| Report component | Implementation and contribution | Saved evidence |
|---|---|---|
| Data and relevance matching (§2.1, §3.1–3.2) | `prepare_qasper.py`, `map_qasper_evidence.py`, `prepare_scifact.py`: our parsing, deterministic chunk/ID construction and annotation mapping; source datasets reused | `data/manifests/`, audit → `eligibility` |
| BM25 baseline (§2.1) | `build_bm25_index.py`; `bm25_retrieve.py::top_ranked_documents`: our postings, standard BM25 scoring, validation and padding flags | Baseline runs/manifests in the handoff ZIP; `results/member4-evaluation-v1/retrieval.csv` |
| Dense baseline (§2.1) | `build_dense_index.py`, `dense_retrieve.py`: our indexing/retrieval wrapper and guards; pretrained BGE-M3, Sentence Transformers and FAISS reused | `results/member3-rerank-v1/dense-validation.json`, retrieval CSV |
| RRF (§2.2) | `rrf_retrieve.py::fuse`, `verify_rrf_run.py`: our fusion and independent run checks; published RRF algorithm reused | Handoff ZIP rankings/manifests; retrieval CSV |
| Always/adaptive reranking (§2.2) | `rerank_candidates.py`, `apply_rerank.py::order` / `should_rerank`, `live_adaptive_rerank.py`: our pool/gate/integration; pretrained MS MARCO MiniLM cross-encoder reused | `results/member3-rerank-v1/rankings/`, `heldout-summary.json` |
| Threshold selection and trade-off (§2.2, §4.3; Figure 2) | `analyze_rerank_dev.py`, `tune_rerank_policy.py`, `plot_rerank_tradeoff.py`: our train-only sweep, selection rule and plot | `dev-analysis.json`, `adaptive-policy*.json`, `train-tradeoff.pdf` |
| Generation and provenance (§2.3, §4.4) | `prepare_generation_inputs.py`, `generate_answers.py`, `prompts/cited_qa_v1.txt`: our context packets, prompt and citation checks; Qwen3/Ollama reused | `results/member3-qa-v1/qa-freeze.json`, `workload-100.json`, `answers/`, `qa-examples.md` |
| Retrieval metrics (§3.2, §4.1; Table 2) | `evaluate_retrieval.py::evaluate` / `score`; `verify_final_evaluation.py`: our scorer and final assembly audit | `results/member4-evaluation-v1/audit.json`, `retrieval.csv`; `heldout-per-query.jsonl.gz` |
| QA metrics (§3.2, §4.4; Table 4) | `evaluate_qa.py::references` / `token_f1`; `summarize_member3_qa.py`: our normalization, reference/failure handling and paired analysis | `qa.csv`, `results/member3-qa-v1/qa-summary.json`, `qa-per-query.jsonl.gz` |
| Timing (§3.3, §4.2; Table 3) | `benchmark_end_to_end.py`, `summarize_local_timing.py`: our per-query stage totals, nearest-rank summaries and trial aggregation | `latency.csv`, `results/member3-rerank-v1/end-to-end-{scifact-test,qasper-dev}.json` |
| Error analysis and uncertainty (§4.1, §4.3–4.4) | `rerank_analysis.py`, `bootstrap_rerank.py`, `bootstrap_baselines.py`, `summarize_member3_qa.py`: our pool coverage, useful/harmful reranks and paired bootstraps. `bootstrap_rerank.py` compares reranking against fusion; `bootstrap_baselines.py` compares fusion against the two required baselines, recomputing their per-query metrics from the handed-off runs | `heldout-summary.json`, `heldout-bootstrap.json`, `results/member4-evaluation-v1/baseline-bootstrap.json`, `qa-summary.json`, cited examples |
| Architecture (Figure 1) | `draw_final_architecture.py`: final diagram derived from the implementation | `docs/report/figures/architecture-final.pdf` |
| Historical milestone metrics | `eval_retrieval.py`, `tests/test_eval_retrieval.py`: recovered original evaluator/tests, not a replacement for the final scorer | `data/manifests/qasper-train-eval-baselines*.json`, `results/member4-evaluation-v1/audit.json` → `milestone` |

Implementation filenames in this table are under `scripts/` unless otherwise
qualified. Unqualified reranking result files are under
`results/member3-rerank-v1/`.

### Responsibilities and attribution

| Member | Component responsibility and handoff |
|---|---|
| Yu-An Chen | Data preparation, evidence/provenance mappings, generation packets and cited generator |
| Wei-Po Lin | BM25, RRF, integration, baseline artifacts/timing and architecture; initial reranking scaffolding |
| Siang-Yu Cheng | Dense validation, reviewed/extended reranking and gate selection, held-out runs/analysis; executed the final QA experiment with the shared generator/scorer |
| You-Hsiang Tsai | Milestone evaluator and reconciliation, final evaluation acceptance, report tables/analysis and assembly |

### Final scope and handoff limits

- Primary comparison: BM25, dense, RRF, always-rerank and the shared adaptive gate;
  benchmark-specific gates are secondary sensitivity results.
- QASPER dev retrieval: 646 eligible of 1,005 questions; SciFact test: 300 of 300.
  QA: the same 100 eligible QASPER dev questions per system. A stale limitation
  string in the immutable QA freeze file says “30-question”; the frozen workload,
  workload manifest and all actual answer/scoring files consistently contain 100.
- M5 timing uses rebuilt dense indexes, whose rankings can differ from the quality
  runs. Its adaptive totals are derived from measured per-query stages. Separate
  live adaptive runs validate actual skipping. M1 and M5 stages are never added.
- Required final actions outside this checkout: team review, original-template
  confirmation, accessible Canvas code/repository submission, report upload and
  receipts, and each member's individual team dynamics assessment.
- Local full-suite check: 58 tests pass; two additional dense test modules cannot
  load in the current system Python because FAISS/Sentence Transformers are not
  installed. Install the main requirements in a Python 3.11 environment to run
  those modules. The artifact re-scoring audit needs only the standard library.
- Large generated data/index/model files stay Git-ignored. The download and
  generation commands below provide regeneration instructions; staff need
  repository access or a complete code ZIP with this README and compact evidence.

### AI usage

Two AI coding assistants were used in this project. This section identifies the
code that received substantial AI assistance, as required by the final report
instructions; the report's AI Usage Statement describes tools, purposes and
verification.

| Code | Assistance |
|---|---|
| `scripts/bm25_retrieve.py` validation logic, `scripts/rrf_retrieve.py`, `tests/test_bm25_pipeline.py`, `tests/test_rrf.py` | Substantial AI coding assistance |
| `scripts/rerank_analysis.py`, `analyze_rerank_dev.py`, `verify_rerank_runs.py`, `bootstrap_rerank.py`, `benchmark_end_to_end.py`, `plot_rerank_tradeoff.py`, `summarize_member3_heldout.py`, `summarize_member3_qa.py`, `run_member3_*.sh`, `tests/test_member3_rerank.py`, `tests/test_dense_retrieve.py` | Written and revised substantially with Claude Code |
| `scripts/verify_final_evaluation.py`, recovery of `scripts/eval_retrieval.py` and its manifests, `docs/report/final_report.tex` assembly | OpenAI Codex |

Each component's owner reviewed the AI-assisted code they are responsible for,
ran its tests, and checked its reported numbers against the saved result files.
Member 3 additionally re-checked every reranking and QA number against the
result files, and Member 4's `scripts/verify_final_evaluation.py` independently
re-scores the other members' handed-off artifacts into
`results/member4-evaluation-v1/audit.json`.

Reused rather than written: BGE-M3, the MS MARCO MiniLM cross-encoder, Qwen3
via Ollama, Sentence Transformers, FAISS, and the published BM25 and RRF
algorithms, all cited in the report.

Reported metrics are computed from saved runs and annotations. Retrieval and QA
scores are checked by `scripts/verify_final_evaluation.py`; timing summaries
and bootstrap intervals retain their corresponding experiment and analysis
artifacts. AI assistance with implementation, verification and writing is
documented above.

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
float16`. Their RRF runs were independently checked for ranking integrity.
Held-out retrieval quality is separately scored in
`results/member4-evaluation-v1/retrieval.csv`. Float16 may change rankings and
must be labeled separately from float32. Recorded settings are in
`docs/member2_final_settings.json`; dense validation is documented in
[the reranking reference](docs/member3_reranking.md). The environment must have
compatible PyTorch, FAISS and Sentence Transformers versions.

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

The [final report](docs/report/final_report.pdf),
[architecture PDF](docs/report/figures/architecture-final.pdf), and
[diagram source](scripts/draw_final_architecture.py) describe the implemented
pipeline. The report-to-code index above links the final results to their
implementations. Separate M1 measurements and reproduction commands are in
[development timing](docs/member2_local_timing.md),
[repeated held-out pipeline timing](docs/member2_pipeline_benchmark.md), and
[retrieval-through-fusion timing](docs/member2_online_timing.md).
The baseline data, rankings and manifests are preserved in
`handoff/member2-retrieval-v1.zip`. Extracted runs under `runs/` are Git-ignored.

Held-out retrieval runs for QASPER dev and SciFact test are under
`runs/qasper-dev-provisional/` and `runs/scifact-test-provisional/`. Both were
generated locally using the preselected development settings and verified for
run integrity. The final quality evaluation and independent re-scoring are in
`results/member3-rerank-v1/heldout-summary.json` and
`results/member4-evaluation-v1/audit.json`. Original retrieval commands are in
`scripts/local_heldout_provisional.sh`. Member 2 confirmed the chosen settings
after the runs were produced; this is not a prospective team-wide freeze. See
`docs/member2_final_settings.json`. QASPER has 58 identical question texts across
train/dev, and SciFact has 2 across train/test, despite distinct query IDs.
Keep this split limitation visible when interpreting held-out results, and do
not tune repeatedly on them.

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

The final QA workload and settings are saved in
`results/member3-qa-v1/workload-100.json` and `qa-freeze.json`; all five systems
use the same 100 questions. `evaluate_qa.py` documents reference normalization,
maximum-over-reference F1 and failures-as-zero scoring. Generation consumes only
the question/context packets and retains their identities, source IDs, exact
context, model/prompt settings, timing and errors.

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
