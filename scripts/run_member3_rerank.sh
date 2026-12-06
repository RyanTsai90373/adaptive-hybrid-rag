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
# Two frozen gates: shared thresholds (primary) and per-benchmark thresholds (secondary, suffix -pb).
for d in scifact qasper; do
  s=$(heldout_split $d); P=data/processed/$d/$s; R=runs/$d-$s-provisional; O=$OUT/$d-$s
  PB=$RES/adaptive-policy-per-benchmark-$d.json
  mkdir -p $O
  [ -f $O/scores.jsonl ] || $PY scripts/rerank_candidates.py --processed-dir $P --rrf $R/rrf.jsonl \
    --bm25 $R/bm25.jsonl --dense $R/dense-bge-m3.jsonl --output $O/scores.jsonl --phase heldout \
    --policy $POLICY --policy $PB --device mps --batch-size $BS --revision $REV
  [ -f $O/always.jsonl ] || $PY scripts/apply_rerank.py --scores $O/scores.jsonl --mode always --policy $POLICY --output $O/always.jsonl > /dev/null
  for v in "adaptive:$POLICY" "adaptive-pb:$PB"; do
    name=${v%%:*}; pol=${v#*:}
    [ -f $O/$name.jsonl ] || $PY scripts/apply_rerank.py --scores $O/scores.jsonl --mode adaptive --policy $pol --output $O/$name.jsonl > /dev/null
    [ -f $O/$name-live.jsonl ] || $PY scripts/live_adaptive_rerank.py --processed-dir $P --scores $O/scores.jsonl \
      --policy $pol --output $O/$name-live.jsonl --device mps --batch-size $BS > /dev/null
    $PY scripts/verify_rerank_runs.py --scores $O/scores.jsonl --rrf $R/rrf.jsonl --always $O/always.jsonl \
      --adaptive $O/$name.jsonl --policy $pol --live $O/$name-live.jsonl > $O/$name-verification.json
  done
done

# 7. Retrieval metrics for all five systems and the compact summary used in the report.
$PY scripts/summarize_member3_heldout.py --heldout-dir $OUT --policy $POLICY --output $RES/heldout-summary.json
$PY scripts/bootstrap_rerank.py --per-query $RES/heldout-per-query.jsonl.gz --output $RES/heldout-bootstrap.json > /dev/null
$PY scripts/plot_rerank_tradeoff.py --analysis $RES/dev-analysis.json --policy $POLICY \
  --extra-policy $RES/adaptive-policy-per-benchmark-scifact.json --extra-policy $RES/adaptive-policy-per-benchmark-qasper.json \
  --output $RES/train-tradeoff.pdf
# 8. Same-machine end-to-end retrieval latency for all five systems (3 trials).
#    Indexes are rebuilt locally into *-m5 directories (BM25 is byte-identical to Member 2's).
for d in scifact qasper; do
  s=$(heldout_split $d); P=data/processed/$d/$s
  [ -f data/indexes/$d-$s-bm25-m5/bm25_index.json ] || $PY scripts/build_bm25_index.py --processed-dir $P --output-dir data/indexes/$d-$s-bm25-m5 > /dev/null
  [ -f data/indexes/$d-$s-bge-m3-fp16-m5/index.faiss ] || $PY scripts/build_dense_index.py --processed-dir $P \
    --output-dir data/indexes/$d-$s-bge-m3-fp16-m5 --device mps --batch-size 16 --model-dtype float16 \
    --revision 5617a9f61b028005a4858fdac845db406aefb181 > /dev/null
  [ -f $OUT/$d-$s/end-to-end.jsonl ] || $PY scripts/benchmark_end_to_end.py --processed-dir $P \
    --bm25-index data/indexes/$d-$s-bm25-m5 --dense-index data/indexes/$d-$s-bge-m3-fp16-m5 \
    --reference-rrf runs/$d-$s-provisional/rrf.jsonl --policy $POLICY --policy $RES/adaptive-policy-per-benchmark-$d.json \
    --output $OUT/$d-$s/end-to-end.jsonl --trials 3 > /dev/null
  cp $OUT/$d-$s/end-to-end.manifest.json $RES/end-to-end-$d-$s.json
done
echo "done: $RES"
