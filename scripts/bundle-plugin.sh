#!/usr/bin/env bash
# Build the plugin and lay it out as VST3 and CLAP bundles for this OS, plus
# the standalone app. Used by .github/workflows/plugin.yml; works locally too.
#
#   scripts/bundle-plugin.sh              # bundles in plugin/sp-midi-vst3/target/bundled
#   DIST=out scripts/bundle-plugin.sh     # somewhere else
#
# On macOS it builds for Intel and Apple Silicon and joins them with lipo,
# then signs ad hoc (not notarized).
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.cargo/bin:$PATH"

CRATE=plugin/sp-midi-vst3
NAME=sp-midi
DIST="${DIST:-$CRATE/target/bundled}"
TARGET_DIR="$CRATE/target"
rm -rf "$DIST"
mkdir -p "$DIST"

build() {
  cargo build --release --manifest-path "$CRATE/Cargo.toml" "$@"
}

plist() {
  # $1 bundle dir, $2 bundle id suffix
  cat > "$1/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleExecutable</key><string>$NAME</string>
  <key>CFBundleIdentifier</key><string>com.sp-midi.generator.$2</string>
  <key>CFBundleName</key><string>$NAME</string>
  <key>CFBundleDisplayName</key><string>$NAME</string>
  <key>CFBundlePackageType</key><string>BNDL</string>
  <key>CFBundleSignature</key><string>????</string>
  <key>CFBundleShortVersionString</key><string>0.1.0</string>
  <key>CFBundleVersion</key><string>0.1.0</string>
  <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST
  printf 'BNDL????' > "$1/Contents/PkgInfo"
}

case "$(uname -s)" in
  Linux)
    build
    mkdir -p "$DIST/$NAME.vst3/Contents/x86_64-linux"
    cp "$TARGET_DIR/release/libsp_midi_vst3.so" "$DIST/$NAME.vst3/Contents/x86_64-linux/$NAME.so"
    cp "$TARGET_DIR/release/libsp_midi_vst3.so" "$DIST/$NAME.clap"
    cp "$TARGET_DIR/release/sp-midi-vst3" "$DIST/$NAME-standalone"
    ;;
  MINGW* | MSYS* | CYGWIN*)
    build
    mkdir -p "$DIST/$NAME.vst3/Contents/x86_64-win"
    cp "$TARGET_DIR/release/sp_midi_vst3.dll" "$DIST/$NAME.vst3/Contents/x86_64-win/$NAME.vst3"
    cp "$TARGET_DIR/release/sp_midi_vst3.dll" "$DIST/$NAME.clap"
    cp "$TARGET_DIR/release/sp-midi-vst3.exe" "$DIST/$NAME-standalone.exe"
    ;;
  Darwin)
    for target in x86_64-apple-darwin aarch64-apple-darwin; do
      build --target "$target"
    done
    lib() { echo "$TARGET_DIR/$1/release/libsp_midi_vst3.dylib"; }
    bin() { echo "$TARGET_DIR/$1/release/sp-midi-vst3"; }
    for kind in vst3 clap; do
      bundle="$DIST/$NAME.$kind"
      mkdir -p "$bundle/Contents/MacOS"
      lipo -create "$(lib x86_64-apple-darwin)" "$(lib aarch64-apple-darwin)" \
        -output "$bundle/Contents/MacOS/$NAME"
      plist "$bundle" "$kind"
      codesign --force --deep --sign - "$bundle"
    done
    lipo -create "$(bin x86_64-apple-darwin)" "$(bin aarch64-apple-darwin)" \
      -output "$DIST/$NAME-standalone"
    codesign --force --sign - "$DIST/$NAME-standalone"
    ;;
  *)
    echo "unsupported OS: $(uname -s)" >&2
    exit 1
    ;;
esac

echo "Bundles in $DIST:"
ls -la "$DIST"
