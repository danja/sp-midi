#!/usr/bin/env bash
# Prepare MAESTRO v3 (piano performances, https://g.co/magenta/maestro-dataset)
# for training, keeping its own train/validation/test split. The sustain pedal
# goes into the note lengths. Training files also get copies in every other key,
# some of them 5% faster or slower. Resumable, like the other prepare scripts.
#
# MAESTRO is CC BY-NC-SA 4.0. Models trained on it keep that licence, see
# README.md.
#
#   bash scripts/prepare-maestro.sh
#   VARIANTS=0:100 DATA_DIR=data/maestro-plain bash scripts/prepare-maestro.sh
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH" LC_ALL=C
cd "$(dirname "$0")/.."

MAESTRO_DIR="${MAESTRO_DIR:-$HOME/data/maestro-v3.0.0}"
DATA_DIR="${DATA_DIR:-data/maestro}"
CODEC="${CODEC:-performance}"
VARIANTS="${VARIANTS:-0:100,-5:100,-4:105,-3:95,-2:100,-1:105,1:95,2:100,3:105,4:95,5:100,6:105}"
csv="$MAESTRO_DIR/maestro-v3.0.0.csv"

mkdir -p "$DATA_DIR"
cargo build --release --quiet

extract() { # split token-dir variants
  local manifest="$DATA_DIR/$1-manifest.txt"
  # The split and year come before the file name, which has no commas in it.
  sed -n "s|.*,$1,[0-9]\{4\},\([^,]*\.midi\),.*|$MAESTRO_DIR/\1|p" "$csv" > "$manifest"
  [[ -s "$manifest" ]] || { echo "no $1 files in $csv" >&2; exit 1; }
  target/release/sp-midi extract --manifest "$manifest" \
    --output-dir "$DATA_DIR/$2" --errors "$DATA_DIR/$1-errors.tsv" \
    --summary "$DATA_DIR/$1-summary.json" --codec "$CODEC" --sustain \
    --min-notes 32 --variants="$3"
  target/release/sp-midi validate --output-dir "$DATA_DIR/$2"
}

extract train train-tokens "$VARIANTS"
extract validation val-tokens 0:100
extract test test-tokens 0:100
