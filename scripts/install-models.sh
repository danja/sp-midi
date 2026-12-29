#!/usr/bin/env bash
# Copy trained checkpoints into the plugin's assets, which the browser version
# embeds too. Arguments are NAME=RUN_DIR with NAME one of lstm, transformer
# (drums), melodic-lstm, melodic-transformer, piano-lstm, piano-transformer:
#
#   bash scripts/install-models.sh lstm=data/drums20k-merged/lstm \
#     melodic-transformer=data/melodic20k/tf64x4
set -euo pipefail
cd "$(dirname "$0")/.."
assets=plugin/sp-midi-vst3/assets
for pair in "$@"; do
  name="${pair%%=*}"
  run="${pair#*=}"
  case "$name" in
    lstm | transformer | melodic-lstm | melodic-transformer) ;;
    piano-lstm | piano-transformer) ;; # CC BY-NC-SA 4.0, see README.md
    *) echo "unknown model name $name" >&2; exit 1 ;;
  esac
  install -m 644 "$run/model.safetensors" "$assets/$name.safetensors"
  install -m 644 "$run/model.json" "$assets/$name.json"
  echo "$name <- $run ($(cat "$run/model.train.json"))"
done
