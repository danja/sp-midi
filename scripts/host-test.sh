#!/usr/bin/env bash
# Run the built plugin through the test host: bursts of blocks, position jumps,
# bus changes, missing channels, restarts while processing, and a render.
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH" LC_ALL=C
cd "$(dirname "$0")/../plugin/sp-midi-vst3"
cargo build --release --lib --example vst3_host
for scenario in steady burst wide narrow null reactivate race midi render follow keep piano accompany; do
  echo "== $scenario"
  timeout 120 target/release/examples/vst3_host target/release/libsp_midi_vst3.so "$scenario"
done
echo "All scenarios survived."
