#!/usr/bin/env bash
# Piano models on MAESTRO, on the GPU: the plugin's transformer shape at context
# 256 and an LSTM. One run at a time. Prepare the data with
# scripts/prepare-maestro.sh first. Needs the CUDA toolkit (docs/training.md).
# Rerun to resume; RUNS="tf128x6-c256-t4" does only that one.
#
# The weights are CC BY-NC-SA 4.0, like MAESTRO. See README.md.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/cuda/bin:$HOME/.cargo/bin:$PATH" CUDA_HOME="$HOME/cuda" \
  LD_LIBRARY_PATH="$HOME/cuda/lib64"
D="${DATA_DIR:-data/maestro}"
STEPS="${STEPS:-60000}"
DEVICE=cuda
source scripts/training-runs.sh
prepare_binary

CORE=candle BATCH=16 run tf128x6-c256-t4 42 --embedding 128 --layers 6 --heads 8 \
  --context 256 --time-heads 4
CORE=lstm BATCH=64 run lstm192-c128 42 --layers 2 --hidden 192 --context 128
