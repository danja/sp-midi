#!/usr/bin/env bash
# Does the plugin carry on in the style of the music it is given? Runs
# examples/style_eval.rs on the plugin's models: the plugin's sampling
# settings first, then temperature and repetition penalty. Each setting runs
# as its own process, all at once. Writes $OUT/<model>.txt. See docs/style.md.
#
#   DRUM_VAL=dir MELODIC_VAL=dir scripts/style-eval.sh [model ...]
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH" LC_ALL=C
cd "$(dirname "$0")/.."
: "${DRUM_VAL:?held-out drum token directory}" "${MELODIC_VAL:?held-out melodic token directory}"
OUT=${OUT:-data/style-eval}
STREAMS=${STREAMS:-200}
mkdir -p "$OUT"
cargo build --release --example style_eval
A=plugin/sp-midi-vst3/assets
models=("$@")
[ ${#models[@]} -gt 0 ] || models=(lstm transformer melodic-lstm melodic-transformer)
rows=note,p8,p8-long,p8-anchor
for model in "${models[@]}"; do
  case $model in melodic-*) val=$MELODIC_VAL ;; *) val=$DRUM_VAL ;; esac
  n=0
  for args in "--penalty 1.08" \
    "--penalty 1.08 --temperature 0.7 --rows $rows" \
    "--penalty 1.08 --temperature 1.1 --rows $rows" \
    "--penalty 1.0 --rows $rows" \
    "--penalty 1.08 --bars 16 --rows prev,$rows"; do
    # shellcheck disable=SC2086
    target/release/examples/style_eval "$A/$model.safetensors" "$val" $args \
      --streams "$STREAMS" > "$OUT/$model.part$n" 2>&1 &
    n=$((n + 1))
  done
done
wait
for model in "${models[@]}"; do
  cat "$OUT/$model".part* > "$OUT/$model.txt" && rm "$OUT/$model".part*
  echo "done $model"
done
