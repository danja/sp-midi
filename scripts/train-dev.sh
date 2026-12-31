#!/usr/bin/env bash
# Run a full dev training pass, evaluate checkpoints, and generate samples.
# All settings can be overridden with environment variables, e.g.
#   STEPS=200 BATCH_SIZE=4 RUN_NAME=quick bash scripts/train-dev.sh
set -euo pipefail

export PATH="$HOME/.cargo/bin:$PATH"
export LC_ALL=C  # awk must parse/print decimal points, not locale commas

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

RUN_NAME="${RUN_NAME:-dev-1500}"
RUNS_DIR="${RUNS_DIR:-data/dev/runs}"
RUN_DIR="${RUN_DIR:-$RUNS_DIR/$RUN_NAME}"
TOKENS_DIR="${TOKENS_DIR:-data/dev/tokens}"
# candle (transformer), lstm or femto. A run that femtoGPT started stays with it.
if [[ -z "${CORE:-}" && -f "$RUN_DIR/model.bin" ]]; then
  CORE=femto
fi
CORE="${CORE:-candle}"
if [[ "$CORE" == femto ]]; then EXT=bin; else EXT=safetensors; fi
MIDI_CHANNEL="${MIDI_CHANNEL:-1}"     # channel for rendered samples; 10 for drums
STEPS="${STEPS:-1500}"
BATCH_SIZE="${BATCH_SIZE:-8}"
CONTEXT="${CONTEXT:-64}"
EMBEDDING="${EMBEDDING:-64}"
LAYERS="${LAYERS:-4}"
HEADS="${HEADS:-4}"
DROPOUT="${DROPOUT:-0.0}"
SEED="${SEED:-42}"
LR_BASE="${LR_BASE:-0.001}"
LR_MIN="${LR_MIN:-0.00001}"
WARMUP="${WARMUP:-100}"
DECAY="${DECAY:-$STEPS}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-50}"  # in tens of steps
SAMPLE_EVERY="${SAMPLE_EVERY:-25}"  # in tens of steps, femto only
SAMPLE_TOKENS="${SAMPLE_TOKENS:-64}"
COUNT="${COUNT:-100}"
TEMPERATURES="${TEMPERATURES:-0.8 0.95 1.0}"  # softmax temperature for grammar-aware sampling
TOP_K="${TOP_K:-40}"
TOP_P="${TOP_P:-0.92}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.08}"
VALIDATION_DIR="${VALIDATION_DIR:-}"  # e.g. data/dev/val-tokens
EVAL_STEPS="${EVAL_STEPS:-200}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
SELECT_BEST="${SELECT_BEST:-1}"       # only used when VALIDATION_DIR is set
SKIP_TRAIN="${SKIP_TRAIN:-0}"         # set to 1 to evaluate/generate from existing checkpoints
SHARD_COUNT="${SHARD_COUNT:-1}"       # partition sorted token files across shards
SHARD_INDEX="${SHARD_INDEX:-0}"

mkdir -p "$RUN_DIR"
cargo build --release
BIN="$ROOT_DIR/target/release/sp-midi"

summarize_windows() {
  awk '
    /^Step:/ {
      if (first == "") first = $4
      last = $4
      sum += $4
      if (min == "" || $4 + 0 < min + 0) min = $4
      count++
    }
    END {
      if (count > 0) {
        printf "windows=%d first_loss=%s last_loss=%s min_loss=%s mean_loss=%.4f\n", count, first, last, min, sum / count
      } else {
        print "no loss lines found"
      }
    }
  ' "$1"
}

evaluate_checkpoint() {
  local checkpoint="$1"
  local log="$2"
  "$BIN" evaluate \
    --checkpoint "$checkpoint" \
    --tokens-dir "$VALIDATION_DIR" \
    --steps "$EVAL_STEPS" \
    --batch-size "$EVAL_BATCH_SIZE" > "$log" 2>&1
  summarize_windows "$log"
}

train_args=(
  --core "$CORE"
  --tokens-dir "$TOKENS_DIR"
  --checkpoint "$RUN_DIR/model.$EXT"
  --steps "$STEPS"
  --batch-size "$BATCH_SIZE"
  --context "$CONTEXT"
  --embedding "$EMBEDDING"
  --layers "$LAYERS"
  --heads "$HEADS"
  --dropout "$DROPOUT"
  --seed "$SEED"
  --lr-base "$LR_BASE"
  --lr-min "$LR_MIN"
  --warmup "$WARMUP"
  --decay "$DECAY"
  --sample-every "$SAMPLE_EVERY"
  --sample-tokens "$SAMPLE_TOKENS"
)
if [[ "$CORE" == femto ]]; then
  train_args+=(--checkpoint-every "$CHECKPOINT_EVERY")
else
  train_args+=(--checkpoint-every $((CHECKPOINT_EVERY * 10)) --keep-checkpoints)
fi
if [[ -n "${MAX_STREAMS:-}" ]]; then
  train_args+=(--max-streams "$MAX_STREAMS")
fi
if [[ "$SHARD_COUNT" -gt 1 ]]; then
  train_args+=(--shard-index "$SHARD_INDEX" --shard-count "$SHARD_COUNT")
fi

if [[ "$SKIP_TRAIN" == "1" ]]; then
  echo "Skipping training; evaluating existing checkpoints in $RUN_DIR"
else
  echo "Starting $RUN_NAME: steps=$STEPS batch=$BATCH_SIZE shard=${SHARD_INDEX:-0}/${SHARD_COUNT:-1} checkpoint=$RUN_DIR/model.$EXT" | tee -a "$RUN_DIR/run.log"
  "$BIN" train "${train_args[@]}" 2>&1 | tee -a "$RUN_DIR/train.log"
fi

SAMPLE_CHECKPOINT="$RUN_DIR/model.$EXT"

if [[ -n "$VALIDATION_DIR" ]]; then
  echo "Evaluating final checkpoint on held-out tokens from $VALIDATION_DIR"
  final_summary="$(evaluate_checkpoint "$RUN_DIR/model.$EXT" "$RUN_DIR/validation.log")"
  printf '%s\n' "$final_summary" | tee "$RUN_DIR/validation-summary.txt"

  if [[ "$SELECT_BEST" == "1" ]]; then
    best_bin="$RUN_DIR/model.$EXT"
    best_log="$RUN_DIR/validation.log"
    best_loss="${final_summary##*mean_loss=}"
    for checkpoint in "$RUN_DIR"/checkpoint-step-*."$EXT"; do
      [[ -e "$checkpoint" ]] || continue
      name="$(basename "$checkpoint" ".$EXT")"
      log="$RUN_DIR/validation-$name.log"
      summary="$(evaluate_checkpoint "$checkpoint" "$log")"
      printf '%s\n' "$summary" > "$RUN_DIR/validation-$name.summary.txt"
      mean="${summary##*mean_loss=}"
      if awk -v a="$mean" -v b="$best_loss" 'BEGIN { exit !(a < b) }'; then
        best_loss="$mean"
        best_bin="$checkpoint"
        best_log="$log"
      fi
    done

    cp "$best_bin" "$RUN_DIR/best.$EXT"
    cp "${best_bin%."$EXT"}.json" "$RUN_DIR/best.json"
    {
      echo "source=$(basename "$best_bin")"
      echo "mean_loss=$best_loss"
      summarize_windows "$best_log"
    } > "$RUN_DIR/best-checkpoint.txt"
    SAMPLE_CHECKPOINT="$RUN_DIR/best.$EXT"
    echo "Selected best checkpoint: $(basename "$best_bin") (mean_loss=$best_loss)"
  fi
fi

printf '%s\n' "$SAMPLE_CHECKPOINT" > "$RUN_DIR/sample-checkpoint.txt"
echo "Generating samples from $SAMPLE_CHECKPOINT"
read -r -a temperatures <<< "$TEMPERATURES"
for temperature in "${temperatures[@]}"; do
  "$BIN" generate \
    --checkpoint "$SAMPLE_CHECKPOINT" \
    --count "$COUNT" \
    --temperature "$temperature" \
    --top-k "$TOP_K" \
    --top-p "$TOP_P" \
    --repetition-penalty "$REPETITION_PENALTY" \
    --seed "$SEED" \
    --channel "$MIDI_CHANNEL" \
    --output "$RUN_DIR/sample-t${temperature}.tok" 2>&1 \
    | tee "$RUN_DIR/generate-t${temperature}.log"
done

# Samples stop after COUNT tokens, usually without the <EOS> that validate wants,
# so this only reports.
"$BIN" validate --output-dir "$RUN_DIR" 2>&1 | tee "$RUN_DIR/validate.log" || true

awk '
  /^Step:/ {
    if (first == "") first = $4
    last = $4
    sum += $4
    if (min == "" || $4 + 0 < min + 0) min = $4
    count++
  }
  END {
    if (count > 0) {
      printf "steps=%d first_loss=%s last_loss=%s min_loss=%s mean_loss=%.4f\n", count, first, last, min, sum / count
    } else {
      print "no loss lines found"
    }
  }
' "$RUN_DIR/train.log" | tee "$RUN_DIR/loss-summary.txt"

echo "Run complete: $RUN_DIR"
