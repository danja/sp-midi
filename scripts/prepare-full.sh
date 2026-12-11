#!/usr/bin/env bash
# Prepare the full LMD corpus for training. Resumable: extraction skips files
# whose token streams already exist.
#
# Prerequisites:
#   - LMD-full extracted under data/lmd_full (or set LMD_DIR)
#   - Rust toolchain on PATH
#
# Example:
#   bash scripts/prepare-full.sh
#   LMD_DIR=/path/to/lmd_full VAL_FRACTION=0.02 bash scripts/prepare-full.sh
set -euo pipefail

export PATH="$HOME/.cargo/bin:$PATH"
export LC_ALL=C

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

LMD_DIR="${LMD_DIR:-data/lmd_full}"
DATA_DIR="${DATA_DIR:-data/full}"
INVENTORY="${INVENTORY:-$DATA_DIR/inventory.txt}"
MANIFEST="${MANIFEST:-$DATA_DIR/full-manifest.txt}"
TOKENS_DIR="${TOKENS_DIR:-$DATA_DIR/tokens}"
ERRORS="${ERRORS:-$DATA_DIR/errors.tsv}"
SUMMARY="${SUMMARY:-$DATA_DIR/summary.json}"
SPLIT_REPORT="${SPLIT_REPORT:-$DATA_DIR/split.txt}"
TRAIN_DIR="${TRAIN_DIR:-$DATA_DIR/train-tokens}"
VAL_DIR="${VAL_DIR:-$DATA_DIR/val-tokens}"
VAL_FRACTION="${VAL_FRACTION:-0.02}"
SPLIT_BY="${SPLIT_BY:-stream}" # song keeps all tracks of a song on one side
SEED="${SEED:-42}"
COUNT="${COUNT:-0}" # 0 means all inventoried files
# Extra flags for `sp-midi extract`, e.g. "--channels drums --grid 4".
read -r -a EXTRACT_ARGS <<< "${EXTRACT_ARGS:-}"

mkdir -p "$DATA_DIR"
cargo build --release
BIN="$ROOT_DIR/target/release/sp-midi"

if [[ ! -f "$INVENTORY" ]]; then
  echo "Inventorying MIDI files from $LMD_DIR"
  "$BIN" inventory --input "$LMD_DIR" --output "$INVENTORY"
else
  echo "Reusing inventory $INVENTORY"
fi

if [[ "$COUNT" -gt 0 ]]; then
  echo "Selecting $COUNT files (seed $SEED)"
  "$BIN" select-dev --inventory "$INVENTORY" --output "$MANIFEST" --count "$COUNT" --seed "$SEED"
else
  # Full manifest: one path per inventoried file, deterministic order.
  echo "Writing full manifest from $INVENTORY"
  cp "$INVENTORY" "$MANIFEST"
fi

echo "Extracting token streams to $TOKENS_DIR"
"$BIN" extract \
  --manifest "$MANIFEST" \
  --output-dir "$TOKENS_DIR" \
  --errors "$ERRORS" \
  --summary "$SUMMARY" \
  "${EXTRACT_ARGS[@]}"

echo "Validating token streams"
"$BIN" validate --output-dir "$TOKENS_DIR"

echo "Splitting train/validation (val_fraction=$VAL_FRACTION seed=$SEED)"
"$BIN" split-validation \
  --tokens-dir "$TOKENS_DIR" \
  --train-dir "$TRAIN_DIR" \
  --val-dir "$VAL_DIR" \
  --val-fraction "$VAL_FRACTION" \
  --split-by "$SPLIT_BY" \
  --seed "$SEED" \
  --report "$SPLIT_REPORT"

echo "Full dataset prepared under $DATA_DIR"
