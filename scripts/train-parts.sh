#!/usr/bin/env bash
# Accompaniment model (docs/accompany.md) on the GPU: bass, chords and melody from
# Lakh, some given and the others predicted. Prepares data/parts first if it isn't
# there. Needs the CUDA toolkit (docs/training.md). Rerun to resume.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/cuda/bin:$HOME/.cargo/bin:$PATH" CUDA_HOME="$HOME/cuda" \
  LD_LIBRARY_PATH="$HOME/cuda/lib64" LC_ALL=C
D="${DATA_DIR:-data/parts}"
STEPS="${STEPS:-60000}"
DEVICE=cuda
source scripts/training-runs.sh
if [[ ! -f "$D/summary.json" ]]; then
  cargo build --release --quiet
  target/release/sp-midi extract-parts --output "$D" --max-songs "${SONGS:-20000}"
fi
prepare_binary

CORE=candle BATCH=16 run tf128x6-c512-t4 42 --embedding 128 --layers 6 --heads 8 \
  --context 512 --time-heads 4
