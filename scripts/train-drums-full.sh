#!/usr/bin/env bash
# LSTM runs on merged drums from all of Lakh, in parallel, one thread each:
# the plugin's shape with two seeds, then a longer context and a wider model.
# Prepare the data first:
#
#   MERGE_TRACKS=1 SPLIT_BY=song VAL_FRACTION=0.02 DATA_DIR=data/drums-full \
#     bash scripts/prepare-drums.sh
#
# Rerun to resume.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.cargo/bin:$PATH"
D="${DATA_DIR:-data/drums-full}"
STEPS="${STEPS:-300000}"
source scripts/training-runs.sh
prepare_binary

run lstm112-c64 42 --layers 2 --hidden 112 --context 64 &
run lstm112-c64-s43 43 --layers 2 --hidden 112 --context 64 &
run lstm112-c128 42 --layers 2 --hidden 112 --context 128 &
run lstm256-c64 42 --layers 2 --hidden 256 --context 64 &
wait
