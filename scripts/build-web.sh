#!/usr/bin/env bash
# Build the browser page in web/: the wasm module into web/pkg, and the
# plugin's models and profile next to the page, where worker.js fetches them.
# Needs the wasm32-unknown-unknown target and wasm-bindgen-cli at the version
# in wasm/Cargo.lock. Then serve it with python3 -m http.server -d web 8000.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --release --target wasm32-unknown-unknown --manifest-path wasm/Cargo.toml
wasm-bindgen --target web --no-typescript --out-dir web/pkg \
  wasm/target/wasm32-unknown-unknown/release/sp_midi_wasm.wasm
mkdir -p web/models
for name in lstm transformer melodic-lstm melodic-transformer piano-lstm piano-transformer; do
  cp "plugin/sp-midi-vst3/assets/$name.safetensors" "plugin/sp-midi-vst3/assets/$name.json" web/models/
done
cp plugin/sp-midi-vst3/assets/PIANO-LICENCE.md web/models/ # goes wherever the piano models go
cp plugin/sp-midi-vst3/profile.ttl web/profile.ttl
ls -la web/pkg web/models
