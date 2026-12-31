#!/usr/bin/env bash
# Train sp-midi on the prepared full dataset. This is a convenience wrapper
# around scripts/train-dev.sh with full-dataset defaults.
#
# The full corpus is too large for a single in-memory shard. Use SHARD_COUNT to
# partition the sorted token files; each shard is trained in order, resuming from
# the same checkpoint so the LR schedule carries across shards. AdamW state does
# too with CORE=femto; the default core, candle, starts it afresh.
#
# Example (small smoke on full prep layout):
#   RUN_NAME=full-smoke STEPS=100 MAX_STREAMS=2000 SHARD_COUNT=1 \
#     bash scripts/train-full.sh
#
# Example (real run, 8 shards x 50k steps = 400k optimizer steps):
#   RUN_NAME=full-400k STEPS=50000 DECAY=400000 SHARD_COUNT=8 \
#     CHECKPOINT_EVERY=500 SAMPLE_EVERY=2000 EVAL_STEPS=200 \
#     bash scripts/train-full.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export RUNS_DIR="${RUNS_DIR:-data/full/runs}"
export TOKENS_DIR="${TOKENS_DIR:-data/full/train-tokens}"
export VALIDATION_DIR="${VALIDATION_DIR:-data/full/val-tokens}"
export RUN_NAME="${RUN_NAME:-full-run}"
export STEPS="${STEPS:-50000}"
export DECAY="${DECAY:-$((STEPS * ${SHARD_COUNT:-1}))}"
export CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-500}"
export SAMPLE_EVERY="${SAMPLE_EVERY:-1000}"
export EVAL_STEPS="${EVAL_STEPS:-200}"
export SHARD_COUNT="${SHARD_COUNT:-8}"

echo "Full training run: RUN_NAME=$RUN_NAME STEPS_PER_SHARD=$STEPS SHARD_COUNT=$SHARD_COUNT DECAY=$DECAY"
echo "Tokens: $TOKENS_DIR"
echo "Validation: $VALIDATION_DIR"
echo "Runs: $RUNS_DIR/$RUN_NAME"

for shard in $(seq 0 $((SHARD_COUNT - 1))); do
  echo
  echo "=== Shard $shard / $SHARD_COUNT ==="
  SHARD_INDEX="$shard" SHARD_COUNT="$SHARD_COUNT" bash scripts/train-dev.sh
done

echo
echo "All shards complete. Run SKIP_TRAIN=1 to re-evaluate/select best if needed."
