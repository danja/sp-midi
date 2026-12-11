#!/usr/bin/env bash
# LSTMs on melodic parts (everything but drums, one instrument per stream), in
# parallel, one thread each. Rerun to resume. Prepare the data first:
#
#   SPLIT_BY=song VAL_FRACTION=0.05 DATA_DIR=data/melodic20k COUNT=20000 \
#     INVENTORY=data/full/inventory.txt \
#     EXTRACT_ARGS="--channels no-drums --codec event --grid 4 --min-notes 32" \
#     bash scripts/prepare-full.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.cargo/bin:$PATH"
D="${DATA_DIR:-data/melodic20k}"
STEPS="${STEPS:-100000}"
source scripts/training-runs.sh
prepare_binary

run lstm112-c64 42 --layers 2 --hidden 112 --context 64 &
run lstm112-c128 42 --layers 2 --hidden 112 --context 128 &
run lstm192-c64 42 --layers 2 --hidden 192 --context 64 &
wait
