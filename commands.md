# What to run now

Run from the repo root on branch `drums-vocab-v3`; each block pastes as-is.
Step times are from the 2-core cloud session; your PC is probably faster.
Background for every step is in `improve-plan.md` and `docs/`.

## 1. Update and build (~5 min first time)

```sh
git checkout drums-vocab-v3 && git pull
export PATH="$HOME/.cargo/bin:$PATH"
cargo test --release
cargo build --release                      # includes the new candle core
```

## 2. Try the four models in Reaper

```sh
INSTALL=1 scripts/build-plugin.sh
```

Put the plugin on a track with a drum kit (Part on Drums) and on another with a
synth (Part on Melodic, Voice Stack 1). On each, compare Transformer with LSTM.
Things worth reporting: which sounds better, whether switching Part or Model
while playing ever hangs or leaves a note on, and whether closing and reopening
the editor is safe.

## 3. Resume training after a restart

Each of these carries on from its last checkpoint, and does nothing if it has
finished:

```sh
bash scripts/train-transformers.sh
bash scripts/train-melodic.sh
bash scripts/train-drums-full.sh
```

## 4. Put a trained model in the plugin and browser version

```sh
bash scripts/install-models.sh lstm=data/drums-full/lstm112-c64
```

The names are `lstm`, `transformer`, `melodic-lstm` and `melodic-transformer`.
Then build again as in step 2.
