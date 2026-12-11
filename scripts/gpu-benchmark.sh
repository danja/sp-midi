#!/usr/bin/env bash
# Time training steps on the CPU and an NVIDIA card for several shapes and batch
# sizes, to see when the card is worth using. Needs the CUDA toolkit, see
# docs/training.md.
#
#   bash scripts/gpu-benchmark.sh [TOKENS_DIR]
#
# Prints the median ms per step, leaving out the first 20 steps (the card
# compiles and warms up), and the last step's loss. The CPU figures are only
# fair when no other training is running.
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."

TOKENS=${1:-data/drums20k-merged/val-tokens}
STEPS=${STEPS:-120}
DEVICES=${DEVICES:-cpu cuda}
BATCHES=${BATCHES:-8 64 256}
OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT

# Its own target directory, so the plain build in target/ stays as it is.
cargo build --release --features cuda --target-dir target/cuda --quiet
BIN=target/cuda/release/sp-midi

bench() { # label core flags...
  local label=$1 core=$2 batch device log
  shift 2
  for batch in $BATCHES; do
    for device in $DEVICES; do
      log="$OUT/$label-$batch-$device"
      "$BIN" train --core "$core" "$@" --device "$device" --batch-size "$batch" \
        --tokens-dir "$TOKENS" --checkpoint "$log.safetensors" --steps "$STEPS" \
        --checkpoint-every "$STEPS" > "$log.log"
      grep -o 'Loss: [0-9.]* (Elapsed: [0-9]*' "$log.log" | tail -n +21 |
        awk '{ print $4, $2 }' > "$log.txt"
      printf '%-18s %6s %6s %10s %8s\n' "$label" "$batch" "$device" \
        "$(cut -d' ' -f1 "$log.txt" | sort -n | awk '{ a[NR] = $1 } END { print a[int((NR + 1) / 2)] }')" \
        "$(tail -1 "$log.txt" | cut -d' ' -f2)"
    done
  done
}

printf '%-18s %6s %6s %10s %8s\n' shape batch device ms/step loss
bench lstm112-c64 lstm --hidden 112 --layers 2
bench tf64x4-c64 candle --embedding 64 --layers 4
bench tf128x6-c64 candle --embedding 128 --layers 6
bench tf256x8-c256 candle --embedding 256 --layers 8 --heads 8 --context 256
