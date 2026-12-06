#!/usr/bin/env bash
# Member 3: full reranking experiment (development tuning -> frozen policy -> held-out).
# Inputs: prepared data and BM25/dense/RRF runs from handoff/member2-retrieval-v1.zip
# (see docs/member3_reranking.md). Writes raw runs to runs/ (Git-ignored) and compact
# evidence to results/member3-rerank-v1/. Run from the repository root.
set -euo pipefail
export TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
DEV=runs/rerank-dev
OUT=runs/rerank-heldout-v1
RES=results/member3-rerank-v1
REV=233902d25c440f23af6f7d6e94d2946bac0bee0a
BS=16
mkdir -p "$DEV" "$OUT" "$RES"

train_run() { [ "$1" = scifact ] && echo runs/scifact-train || echo runs/qasper-train; }
heldout_split() { [ "$1" = scifact ] && echo test || echo dev; }

# 1. Development: cross-encoder scores for the first 50 RRF chunks of every train query.
for d in scifact qasper; do
  R=$(train_run $d)
  [ -f "$DEV/$d-train-scores.jsonl" ] || $PY scripts/rerank_candidates.py \
    --processed-dir data/processed/$d/train --rrf $R/rrf-fp16-mps.jsonl --bm25 $R/bm25.jsonl \
    --dense $R/dense-fp16-mps.jsonl --output $DEV/$d-train-scores.jsonl --phase development \
    --device mps --batch-size $BS --revision $REV
done

# 2. Train-only analysis, threshold selection (frozen), and trade-off figure.
TRAIN_ARGS=(--scores $DEV/scifact-train-scores.jsonl --processed-dir data/processed/scifact/train
            --scores $DEV/qasper-train-scores.jsonl --processed-dir data/processed/qasper/train)
[ -f $RES/dev-analysis.json ] || $PY scripts/analyze_rerank_dev.py "${TRAIN_ARGS[@]}" --output $RES/dev-analysis.json > /dev/null
[ -f $RES/adaptive-policy.json ] || $PY scripts/tune_rerank_policy.py "${TRAIN_ARGS[@]}" --output $RES/adaptive-policy.json > /dev/null
POLICY=$RES/adaptive-policy.json

# 3-6. Held-out: score pool (= always-rerank cost), apply always/adaptive, live adaptive, verify.
for d in scifact qasper; do
  s=$(heldout_split $d); P=data/processed/$d/$s; R=runs/$d-$s-provisional; O=$OUT/$d-$s
  mkdir -p $O
  [ -f $O/scores.jsonl ] || $PY scripts/rerank_candidates.py --processed-dir $P --rrf $R/rrf.jsonl \
    --bm25 $R/bm25.jsonl --dense $R/dense-bge-m3.jsonl --output $O/scores.jsonl --phase heldout \
    --policy $POLICY --device mps --batch-size $BS --revision $REV
  [ -f $O/always.jsonl ] || $PY scripts/apply_rerank.py --scores $O/scores.jsonl --mode always --policy $POLICY --output $O/always.jsonl > /dev/null
  [ -f $O/adaptive.jsonl ] || $PY scripts/apply_rerank.py --scores $O/scores.jsonl --mode adaptive --policy $POLICY --output $O/adaptive.jsonl > /dev/null
  [ -f $O/adaptive-live.jsonl ] || $PY scripts/live_adaptive_rerank.py --processed-dir $P --scores $O/scores.jsonl \
    --policy $POLICY --output $O/adaptive-live.jsonl --device mps --batch-size $BS > /dev/null
  $PY scripts/verify_rerank_runs.py --scores $O/scores.jsonl --rrf $R/rrf.jsonl --always $O/always.jsonl \
    --adaptive $O/adaptive.jsonl --policy $POLICY --live $O/adaptive-live.jsonl > $O/verification.json
done

# 7. Retrieval metrics for all five systems and the compact summary used in the report.
$PY scripts/summarize_member3_heldout.py --heldout-dir $OUT --policy $POLICY --output $RES/heldout-summary.json
$PY scripts/plot_rerank_tradeoff.py --analysis $RES/dev-analysis.json --policy $POLICY --output $RES/train-tradeoff.pdf
echo "done: $RES"
