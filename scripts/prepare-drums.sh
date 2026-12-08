#!/usr/bin/env bash
# Prepare a drums-only corpus from LMD: keep GM percussion (channel 10), snap
# onsets to a 4-tick grid (32nds and 16th triplets at 96 PPQ), drop tracks with
# fewer than 32 hits, and encode each hit's length as the time to the next hit.
#
# Example (10k-file subset, then a training run):
#   COUNT=10000 bash scripts/prepare-drums.sh
#   TOKENS_DIR=data/drums/train-tokens VALIDATION_DIR=data/drums/val-tokens \
#     RUNS_DIR=data/drums/runs RUN_NAME=drums-15000 STEPS=15000 MIDI_CHANNEL=10 \
#     bash scripts/train-dev.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export DATA_DIR="${DATA_DIR:-data/drums}"
export INVENTORY="${INVENTORY:-data/full/inventory.txt}" # reuse if present
export VAL_FRACTION="${VAL_FRACTION:-0.05}"
GRID="${GRID:-4}"
MIN_NOTES="${MIN_NOTES:-32}"
export EXTRACT_ARGS="--channels drums --grid $GRID --min-notes $MIN_NOTES ${EXTRACT_ARGS:-}"

exec bash "$ROOT_DIR/scripts/prepare-full.sh"
