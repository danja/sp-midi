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

## 3. Full Lakh training

Four LSTMs on merged drums from all 178,561 files. If the PC restarts, run
this again and it carries on from the last checkpoint:

```sh
bash scripts/train-drums-full.sh
```

The data is already in `data/drums-full`. To prepare it from scratch:

```sh
MERGE_TRACKS=1 SPLIT_BY=song VAL_FRACTION=0.02 DATA_DIR=data/drums-full \
  bash scripts/prepare-drums.sh
```

## 4. Try the new LSTM in the plugin

Model on LSTM now uses the one trained on 20,000 files. It should play fewer
notes than before and repeat its bars more. Try Temperature 0.8 and Repetition
Penalty 1.0 against the defaults (0.9 and 1.08), and say which sounds better.
