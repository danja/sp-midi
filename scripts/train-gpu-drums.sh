#!/usr/bin/env bash
# Drum transformers on all of Lakh, on the NVIDIA card at batch 64: the
# plugin's shape with two seeds, and the 1.2M shape. One at a time, since they
# share the card. About 40 minutes on an RTX 5070. Needs the CUDA toolkit
# (docs/training.md) and data/drums-full (train-drums-full.sh). Rerun to resume.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/cuda/bin:$HOME/.cargo/bin:$PATH" CUDA_HOME="$HOME/cuda" \
  LD_LIBRARY_PATH="$HOME/cuda/lib64"
D="${DATA_DIR:-data/drums-full}"
STEPS="${STEPS:-60000}"
CORE=candle DEVICE=cuda BATCH="${BATCH:-64}"
source scripts/training-runs.sh
prepare_binary

run tf64x4-gpu 42 --embedding 64 --layers 4 --heads 4 --context 64
run tf64x4-gpu-s43 43 --embedding 64 --layers 4 --heads 4 --context 64
run tf128x6-gpu 42 --embedding 128 --layers 6 --heads 8 --context 64
