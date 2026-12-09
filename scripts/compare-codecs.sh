#!/usr/bin/env bash
# Compare training runs that may use different token formats.
#
# Each argument is VAL_DIR,CHECKPOINT: held-out tokens (with codec.json) and the
# model trained on that format. Prints held-out loss per token and per note
# (per note is comparable across formats), then musical metrics of $SAMPLES generated
# samples, written next to the checkpoint in gen-compare/.
#
#   bash scripts/compare-codecs.sh \
#     data/drums/val-tokens,data/drums/runs/drums-15000/best.bin \
#     data/drums-metric/val-tokens,data/drums-metric/runs/metric-15000/best.bin
#
# EVAL_STEPS (default 100), COUNT (tokens per sample, default 448), TEMPERATURE
# (default 0.9), REPETITION_PENALTY (default 1.08; use 1.0 for drums) and
# SAMPLES (default 8; more samples give steadier metrics) can be overridden.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.cargo/bin:$PATH"
# candle checkpoints (.safetensors) need the candle feature.
features=()
if [[ "$*" == *.safetensors* ]]; then features=(--features candle); fi
cargo build --release --quiet "${features[@]}"
B=target/release/sp-midi
EVAL_STEPS="${EVAL_STEPS:-100}"
COUNT="${COUNT:-448}"
TEMPERATURE="${TEMPERATURE:-0.9}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.08}"
SAMPLES="${SAMPLES:-8}"

stat() { # json field
  python3 -c "import json,sys; print(json.load(sys.stdin)[\"$1\"])"
}

printf '%-28s %8s %8s %9s | %9s %5s %5s %5s %5s\n' run loss/tok tok/note loss/note notes/abar empty poly rep1 rep4
for pair in "$@"; do
  val="${pair%%,*}"
  checkpoint="${pair#*,}"
  name="${checkpoint#data/}"

  loss=$($B evaluate --checkpoint "$checkpoint" --tokens-dir "$val" --steps "$EVAL_STEPS" 2>&1 \
    | grep -o "Loss: [0-9.]*" | awk '{s+=$2;n++} END {printf "%.4f", s/n}')
  tokens=$(cat "$val"/*.tok | wc -w)
  notes=$($B metrics "$val" --json | stat notes)

  gen="$(dirname "$checkpoint")/gen-compare"
  rm -rf "$gen" && mkdir -p "$gen"
  for seed in $(seq 1 "$SAMPLES"); do
    $B generate --checkpoint "$checkpoint" --count "$COUNT" --temperature "$TEMPERATURE" \
      --repetition-penalty "$REPETITION_PENALTY" \
      --seed "$seed" --output "$gen/s$seed.tok" > /dev/null
  done
  $B metrics "$gen" --codec "${checkpoint%.*}.json" --json > "$gen/metrics.json"

  python3 - "$name" "$loss" "$tokens" "$notes" "$gen/metrics.json" <<'PY'
import json, sys
name, loss, tokens, notes, path = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
m = json.load(open(path))
print(f"{name[-28:]:28} {loss:8.4f} {tokens / notes:8.2f} {loss * tokens / notes:9.3f} | "
      f"{m['notes_per_active_bar']:9.1f} {m['empty_bar_share']:5.2f} {m['polyphony']:5.2f} "
      f"{m['repeat_1']:5.2f} {m['repeat_4']:5.2f}")
PY
done

echo
echo "Reference data (first VAL_DIR):"
$B metrics "${1%%,*}"
