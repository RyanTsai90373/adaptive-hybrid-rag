#!/usr/bin/env bash
# End-to-end cited QA on a fixed QASPER dev workload for all five retrieval systems.
# Uses Member 1's packet builder / generator and the shared QA scorer; run after
# run_member3_rerank.sh. Requires a local Ollama server with qwen3:8b.
set -euo pipefail
PY=.venv/bin/python
Q=runs/qa-heldout
P=data/processed/qasper/dev
R=runs/qasper-dev-provisional
H=runs/rerank-heldout-v1/qasper-dev
RES=results/member3-qa-v1
N=${N:-100}
GEN=(--ollama-url http://127.0.0.1:11434 --num-ctx 16384 --num-predict 512 --timeout 180)
mkdir -p $Q $RES

# 1. Fixed workload: hash-ordered sample of answerable, fully mapped questions (no retrieval results read).
[ -f $Q/workload-$N.json ] || $PY scripts/select_qa_workload.py --processed-dir $P --output $Q/workload-$N.json --count $N > /dev/null

# 2. Same context policy for every system: top-10 ranked chunks, 16,000-character budget.
prep() {  # system-id run [index-manifest]
  local extra=(); [ -n "${3:-}" ] && extra=(--index-manifest "$3")
  [ -f $Q/$1-inputs.jsonl ] || $PY scripts/prepare_generation_inputs.py --processed-dir $P --run "$2" "${extra[@]}" \
    --workload $Q/workload-$N.json --system-id $1 --run-id $1-qasper-dev-v1 --retrieval-depth 10 \
    --context-chars 16000 --output $Q/$1-inputs.jsonl > /dev/null
}
prep bm25 $R/bm25.jsonl data/indexes/qasper-dev-bm25/bm25_index_manifest.json
prep dense $R/dense-bge-m3.jsonl data/indexes/qasper-dev-bge-m3-fp16-mps/dense_index_manifest.json
prep rrf $R/rrf.jsonl
prep always $H/always.jsonl
prep adaptive $H/adaptive-live.jsonl
INPUTS=($Q/bm25-inputs.jsonl $Q/dense-inputs.jsonl $Q/rrf-inputs.jsonl $Q/always-inputs.jsonl $Q/adaptive-inputs.jsonl)

# num_ctx 16384: the generator bounds prompt tokens by UTF-8 bytes; the largest packet needs 13,252.
# An attempt at 8192 rejected 25/26 packets before any request (kept in runs/qa-heldout/aborted-ctx8192/).
# 3. Freeze model digest, prompt, generation and selection settings before generating.
[ -f $Q/qa-freeze.json ] || $PY scripts/freeze_qa_experiment.py --inputs "${INPUTS[@]}" --output $Q/qa-freeze.json "${GEN[@]}" > /dev/null

# 4. Generate cited answers (temperature 0, seed 0, one attempt) and 5. score token F1.
for s in bm25 dense rrf always adaptive; do
  [ -f $Q/$s-answers.manifest.json ] || $PY scripts/generate_answers.py --inputs $Q/$s-inputs.jsonl \
    --output $Q/$s-answers.jsonl "${GEN[@]}" --phase final --freeze-config $Q/qa-freeze.json || true
  [ -f $Q/$s-qa-score.json ] || $PY scripts/evaluate_qa.py --processed-dir $P --answers $Q/$s-answers.jsonl --output $Q/$s-qa-score.json > /dev/null
done
$PY scripts/summarize_member3_qa.py --qa-dir $Q --processed-dir $P --output $RES
echo "done: $RES"
