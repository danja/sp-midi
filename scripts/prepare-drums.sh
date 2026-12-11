#!/usr/bin/env bash
# Prepare a drums-only corpus from LMD: keep GM percussion (channel 10) and
# drop tracks with fewer than 32 hits.
#
# CODEC=event (default): snap onsets to a 4-tick grid (32nds and 16th triplets
#   at 96 PPQ) and encode each hit's length as the time to the next hit.
# CODEC=metric: bar/beat/slot tokens and 9 kit classes; non-4/4 files are
#   skipped (see files_wrong_meter in summary.json).
#
# MERGE_TRACKS=1: merge all drum tracks of a file into one stream (default 0,
#   one stream per track). Lakh often splits a kit over several tracks.
#
# Example (10k-file subset, then a training run):
#   COUNT=10000 bash scripts/prepare-drums.sh
#   TOKENS_DIR=data/drums/train-tokens VALIDATION_DIR=data/drums/val-tokens \
#     RUNS_DIR=data/drums/runs RUN_NAME=drums-15000 STEPS=15000 MIDI_CHANNEL=10 \
#     bash scripts/train-dev.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CODEC="${CODEC:-event}"
if [[ "$CODEC" == "metric" ]]; then
  export DATA_DIR="${DATA_DIR:-data/drums-metric}"
  GRID="${GRID:-0}" # the metric codec snaps to its own grid
else
  export DATA_DIR="${DATA_DIR:-data/drums}"
fi
export INVENTORY="${INVENTORY:-data/full/inventory.txt}" # reuse if present
export VAL_FRACTION="${VAL_FRACTION:-0.05}"
GRID="${GRID:-4}"
MIN_NOTES="${MIN_NOTES:-32}"
export EXTRACT_ARGS="--channels drums --codec $CODEC --grid $GRID --min-notes $MIN_NOTES ${EXTRACT_ARGS:-}"
if [[ "${MERGE_TRACKS:-0}" == "1" ]]; then
  EXTRACT_ARGS+=" --merge-tracks"
fi

exec bash "$ROOT_DIR/scripts/prepare-full.sh"
