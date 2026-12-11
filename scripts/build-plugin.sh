#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"
cd "$(dirname "$0")/.."

cargo build --release --manifest-path plugin/sp-midi-vst3/Cargo.toml

echo "Built plugin/sp-midi-vst3/target/release/libsp_midi_vst3.so"
echo "Built plugin/sp-midi-vst3/target/release/sp-midi-vst3 (standalone)"

if [[ "${INSTALL:-0}" == "1" ]]; then
  VST3_HOME="${VST3_HOME:-$HOME/.vst3}"
  target="$VST3_HOME/sp-midi.vst3/Contents/x86_64-linux"
  mkdir -p "$target"
  # Replace the file instead of writing into it: a running host has it mapped.
  cp --remove-destination plugin/sp-midi-vst3/target/release/libsp_midi_vst3.so "$target/sp-midi.so"
  echo "Installed VST3 bundle at $VST3_HOME/sp-midi.vst3"
fi
