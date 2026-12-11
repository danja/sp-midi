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

## 3. Prepare drum tokens from 20k Lakh files (~20 min)

The 405-file sample made the bigger model overfit; this is ~50× more data.
Skip the download if `data/lmd_full` already exists.

```sh
mkdir -p data
curl -L -o data/lmd_full.tar.gz http://hog.ee.columbia.edu/craffel/lmd/lmd_full.tar.gz
echo "6fcfe2ac49ca08f3f214cec86ab138d4fc4dabcd7f27f491a838dae6db45a12b  data/lmd_full.tar.gz" | sha256sum -c -
tar -xzf data/lmd_full.tar.gz -C data
```

```sh
SPLIT_BY=song DATA_DIR=data/drums20k COUNT=20000 bash scripts/prepare-drums.sh
cat data/drums20k/summary.json
```

## 4. Train two candle models (small ~30 min, big ~1.5 h)

If you pulled before 10 December, run `git pull && cargo build --release`
first: the earlier scripts rebuilt the CLI without the candle core, which
made `--core candle` fail.

Same data and schedule; only the size differs. The question is whether more
data lets the bigger model win instead of overfitting.

```sh
D=data/drums20k
target/release/sp-midi train --core candle \
  --tokens-dir $D/train-tokens --checkpoint $D/small/model.safetensors \
  --steps 30000 --batch-size 8 --warmup 300 --decay 30000 --checkpoint-every 2000 \
  2>&1 | tee $D/small.log

target/release/sp-midi train --core candle --embedding 128 --layers 6 --heads 8 \
  --tokens-dir $D/train-tokens --checkpoint $D/big/model.safetensors \
  --steps 30000 --batch-size 8 --warmup 300 --decay 30000 --checkpoint-every 2000 \
  2>&1 | tee $D/big.log
```

Interrupted? Rerun the same command; it resumes from the last checkpoint.

Then an LSTM of the same size as `small` (about 45 min). On the Lakh sample
it beat the transformer, so this checks whether that holds with more data:

```sh
D=data/drums20k
target/release/sp-midi train --core lstm --hidden 112 --layers 2 \
  --tokens-dir $D/train-tokens --checkpoint $D/lstm/model.safetensors \
  --steps 30000 --batch-size 8 --warmup 300 --decay 30000 --checkpoint-every 2000 \
  2>&1 | tee $D/lstm.log
```

Optional extra run, the big model with phase features (add `--phase`, use
`$D/big-phase/model.safetensors` and `$D/big-phase.log`).

## 5. Compare (~5 min)

Held-out loss plus musical metrics of 16 generated samples each, sampled the
way that works best for drums:

```sh
D=data/drums20k
SAMPLES=16 COUNT=896 TEMPERATURE=0.8 REPETITION_PENALTY=1.0 EVAL_STEPS=200 \
bash scripts/compare-codecs.sh \
  $D/val-tokens,$D/small/model.safetensors \
  $D/val-tokens,$D/big/model.safetensors \
  $D/val-tokens,$D/lstm/model.safetensors
```

## 6. Listen

```sh
D=data/drums20k
for m in small big lstm; do
  target/release/sp-midi generate --checkpoint $D/$m/model.safetensors \
    --count 1500 --temperature 0.8 --repetition-penalty 1.0 --channel 10 \
    --seed 1 --output $D/$m/listen.tok
done
```

Open `data/drums20k/small/listen.mid` and `data/drums20k/big/listen.mid` and
`data/drums20k/lstm/listen.mid` in Reaper.

## 7. Send back

Paste into the chat:

- `summary.json` from step 3;
- the last few `Step:` lines of `small.log`, `big.log` and `lstm.log`;
- the table from step 5;
- whether the plugin built and how Density sounds;
- your impression of the three `listen.mid` files (attach them if you can).
