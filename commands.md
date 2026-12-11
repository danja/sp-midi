# What to run now

Run from the repo root on branch `drums-vocab-v3`; each block pastes as-is.
Step times are from the 2-core cloud session; your PC is probably faster.
Background for every step is in `improve-plan.md` and `docs/`.

## 0. Turn on GitHub Pages and merge (once, in the browser)

On GitHub, go to Settings > Pages and set Source to GitHub Actions. Then
merge `drums-vocab-v3` into `main`. The Web workflow publishes the browser
version to https://danja.github.io/sp-midi/ on each push to `main`. Builds
of the plugin for Linux, Windows and macOS are on every Plugin workflow run
under Actions; if you have a Windows or Mac machine to hand, try one.

## 1. Update and build (~5 min first time)

```sh
git checkout drums-vocab-v3 && git pull
export PATH="$HOME/.cargo/bin:$PATH"
cargo test --release
cargo build --release                      # includes the new candle core
```

## 2. Build the plugin and try it in Reaper

The plugin now gets nice-plug 0.4.2 from crates.io instead of
`~/github/nice-plug`, the same version as your checkout. It compiles and
its tests pass in the cloud session, but nobody has run it in a DAW since
the Model menu went in.

```sh
INSTALL=1 scripts/build-plugin.sh
```

In Reaper, check:

- it loads and plays with Model on Transformer (the femtoGPT model as before);
- Model on LSTM: the voices restart and it should play denser, closer to
  real drum parts; switch back and forth while playing to check nothing
  hangs or sticks;
- **Density** (now default 0): raising it should make the model itself play
  more often (it caps note and rest lengths: half bar at 0.25, beat at 0.5,
  8th at 0.75, 16th at 1); no notes are invented after the fact.

If the build fails, paste the first error.

## 3. Listen to the merged-track LSTM

The 20,000-file runs are done on the new PC (results in
`docs/model-core.md`). Merging each song's drum tracks fixed most of the
one-drum loops. Load these into Reaper and compare; each number uses the same
random seed for both models:

- `data/listen-2026-12-11/separate-1.mid`, `-2.mid`, `-3.mid`: LSTM trained on
  separate tracks
- `data/listen-2026-12-11/merged-1.mid`, `-2.mid`, `-3.mid`: LSTM trained on
  merged tracks

To prepare the data and train it again from scratch:

```sh
MERGE_TRACKS=1 SPLIT_BY=song DATA_DIR=data/drums20k-merged COUNT=20000 \
  bash scripts/prepare-drums.sh
D=data/drums20k-merged
target/release/sp-midi train --core lstm --hidden 112 --layers 2 \
  --tokens-dir $D/train-tokens --checkpoint $D/lstm/model.safetensors \
  --steps 30000 --batch-size 8 --warmup 300 --decay 30000 --checkpoint-every 2000
```

## 4. Send back

- whether the plugin loads, switches models and reopens its editor without
  trouble, and how Density sounds;
- what you think of the merged files against the separate ones. If they're
  better, the merged LSTM can replace the one in the plugin.
