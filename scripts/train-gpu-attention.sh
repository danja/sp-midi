#!/usr/bin/env bash
# Drum transformers on all of Lakh after the attention fix (queries and keys
# train), with and without time heads, at contexts 64, 256 and 512. 60,000
# steps of 4,096 tokens (batch 64 at context 64, 16 at 256, 8 at 512), so only
# the context changes. One run at a time on the card. Needs the CUDA toolkit
# (docs/training.md) and data/drums-full. Rerun to resume. docs/model-core.md
# has the results.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/cuda/bin:$HOME/.cargo/bin:$PATH" CUDA_HOME="$HOME/cuda" \
  LD_LIBRARY_PATH="$HOME/cuda/lib64"
D="${DATA_DIR:-data/drums-full}"
STEPS="${STEPS:-60000}"
CORE=candle DEVICE=cuda BATCH="${BATCH:-64}" TRAIN_BINARY=sp-midi-train-cuda-attn
source scripts/training-runs.sh
prepare_binary

small="--embedding 64 --layers 4 --heads 4"
big="--embedding 128 --layers 6 --heads 8"
run tf64x4-attn 42 $small --context 64
run tf64x4-attn-t2 42 $small --context 64 --time-heads 2
run tf128x6-attn 42 $big --context 64
run tf128x6-attn-t4 42 $big --context 64 --time-heads 4
BATCH=16 run tf128x6-attn-c256 42 $big --context 256
BATCH=16 run tf128x6-attn-c256-t4 42 $big --context 256 --time-heads 4
BATCH=8 run tf128x6-attn-c512 42 $big --context 512
BATCH=8 run tf128x6-attn-c512-t4 42 $big --context 512 --time-heads 4
