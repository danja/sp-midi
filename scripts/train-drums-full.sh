#!/usr/bin/env bash
# LSTM runs on merged drums from all of Lakh, in parallel, one thread each:
# the plugin's shape with two seeds, then a longer context and a wider model.
# Prepare the data first:
#
#   MERGE_TRACKS=1 SPLIT_BY=song VAL_FRACTION=0.02 DATA_DIR=data/drums-full \
#     bash scripts/prepare-drums.sh
#
# Rerun to resume. `train --steps` counts steps from the checkpoint on, so this
# passes only what is left of STEPS.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.cargo/bin:$PATH"
D="${DATA_DIR:-data/drums-full}"
STEPS="${STEPS:-300000}"
cargo build --release --quiet
# A copy, so that later builds don't touch running or resumed jobs.
[[ -x "$D/sp-midi-train" ]] || cp target/release/sp-midi "$D/sp-midi-train"

run() { # name seed extra-flags...
  local name=$1 seed=$2 done=0 state="$D/$1/model.train.json"
  shift 2
  [[ -f "$state" ]] && done=$(grep -o '[0-9]\+' "$state")
  if (( done >= STEPS )); then
    echo "$name already at $done steps"
    return
  fi
  RAYON_NUM_THREADS=1 nice -n 19 "$D/sp-midi-train" train --core lstm --layers 2 "$@" \
    --seed "$seed" --tokens-dir "$D/train-tokens" --checkpoint "$D/$name/model.safetensors" \
    --steps $((STEPS - done)) --batch-size 8 --warmup 300 --decay "$STEPS" \
    --checkpoint-every 5000 >> "$D/$name.log" 2>&1 && echo "$name done" || echo "$name FAILED"
}

run lstm112-c64 42 --hidden 112 --context 64 &
run lstm112-c64-s43 43 --hidden 112 --context 64 &
run lstm112-c128 42 --hidden 112 --context 128 &
run lstm256-c64 42 --hidden 256 --context 64 &
wait
