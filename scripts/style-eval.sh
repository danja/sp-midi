#!/usr/bin/env bash
# Does the plugin carry on in the style of the music it is given? Runs
# examples/style_eval.rs on the plugin's four models: the plugin's sampling
# settings first, then temperature and repetition penalty. Writes
# $OUT/<model>.txt. See docs/style.md.
#
#   DRUM_VAL=dir MELODIC_VAL=dir scripts/style-eval.sh
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH" LC_ALL=C
cd "$(dirname "$0")/.."
: "${DRUM_VAL:?held-out drum token directory}" "${MELODIC_VAL:?held-out melodic token directory}"
OUT=${OUT:-data/style-eval}
STREAMS=${STREAMS:-200}
mkdir -p "$OUT"
cargo build --release --example style_eval
run() { target/release/examples/style_eval "$@" --streams "$STREAMS"; }
A=plugin/sp-midi-vst3/assets
for model in lstm transformer melodic-lstm melodic-transformer; do
  case $model in melodic-*) val=$MELODIC_VAL ;; *) val=$DRUM_VAL ;; esac
  {
    run "$A/$model.safetensors" "$val" --penalty 1.08
    for t in 0.7 1.1; do
      run "$A/$model.safetensors" "$val" --penalty 1.08 --temperature "$t" --rows note,p8,p8-long,p8-anchor
    done
    run "$A/$model.safetensors" "$val" --penalty 1.0 --rows note,p8,p8-long,p8-anchor
    run "$A/$model.safetensors" "$val" --penalty 1.08 --bars 16 --rows prev,note,p8,p8-long,p8-anchor
  } > "$OUT/$model.txt" 2>&1
  echo "done $model"
done
