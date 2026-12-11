#!/usr/bin/env bash
# candle transformers for the plugin, on the same corpora as its LSTMs: merged
# drums and melodic parts, a small and a bigger shape each, in parallel, one
# thread each. Rerun to resume. See train-drums-full.sh and train-melodic.sh
# for preparing data like this.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.cargo/bin:$PATH"
STEPS="${STEPS:-100000}"
CORE=candle
source scripts/training-runs.sh

for D in ${DATA_DIRS:-data/drums20k-merged data/melodic20k}; do
  prepare_binary
  run tf64x4 42 --embedding 64 --layers 4 --heads 4 --context 64 &
  run tf128x6 42 --embedding 128 --layers 6 --heads 8 --context 64 &
done
wait
