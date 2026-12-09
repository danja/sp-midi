# Commands: drum model run

Run from the repo root on branch `drums-vocab-v3`. Each block can be pasted
as-is. Most of these take minutes to hours; the times are rough CPU figures.

## 0. Get the branch

```sh
git fetch origin && git checkout drums-vocab-v3 && git pull
export PATH="$HOME/.cargo/bin:$PATH"
cargo test --release
```

## 1. Download and check LMD-full (1.77 GB)

```sh
mkdir -p data
curl -L -o data/lmd_full.tar.gz http://hog.ee.columbia.edu/craffel/lmd/lmd_full.tar.gz
echo "6fcfe2ac49ca08f3f214cec86ab138d4fc4dabcd7f27f491a838dae6db45a12b  data/lmd_full.tar.gz" | sha256sum -c -
tar -xzf data/lmd_full.tar.gz -C data      # creates data/lmd_full/0..f/*.mid
ls data/lmd_full | head                    # expect 0 1 2 ... f
```

If the URL has moved, the download link is on
https://colinraffel.com/projects/lmd/#get.

## 2. Build the plugin (not compiled in the cloud session)

```sh
scripts/build-plugin.sh
```

Needs `~/github/nice-plug`. A failure here is worth reporting back.

## 3. Prepare drum tokens

Start with 10k files (a few minutes):

```sh
COUNT=10000 bash scripts/prepare-drums.sh
cat data/drums/summary.json
```

Look at `tracks_with_notes` (drum streams kept) and `tracks_too_short`. If too
few streams survive, lower the floor:

```sh
rm -rf data/drums/tokens data/drums/train-tokens data/drums/val-tokens
MIN_NOTES=16 COUNT=10000 bash scripts/prepare-drums.sh
```

The whole corpus (2-3 h, reuses the inventory):

```sh
DATA_DIR=data/drums-full bash scripts/prepare-drums.sh
```

## 4. Quick smoke run (~2 min)

```sh
TOKENS_DIR=data/drums/train-tokens VALIDATION_DIR=data/drums/val-tokens \
  RUNS_DIR=data/drums/runs RUN_NAME=drums-smoke STEPS=200 MIDI_CHANNEL=10 \
  bash scripts/train-dev.sh
```

## 5. Real run (~70 min at 0.27 s/step)

```sh
TOKENS_DIR=data/drums/train-tokens VALIDATION_DIR=data/drums/val-tokens \
  RUNS_DIR=data/drums/runs RUN_NAME=drums-15000 STEPS=15000 MIDI_CHANNEL=10 \
  bash scripts/train-dev.sh 2>&1 | tee data/drums/drums-15000.out
```

Interrupted? Rerun the same command: training resumes from the run's last
`model.bin` checkpoint (the config must match). Check the step numbers in
`train.log`.

Results:

```sh
cat data/drums/runs/drums-15000/loss-summary.txt
cat data/drums/runs/drums-15000/best-checkpoint.txt
ls data/drums/runs/drums-15000/sample-*.mid     # open in any GM player/DAW
```

## 6. More samples from the best checkpoint

```sh
for t in 0.8 0.95 1.1; do
  target/release/sp-midi generate --checkpoint data/drums/runs/drums-15000/best.bin \
    --count 512 --temperature $t --channel 10 \
    --output data/drums/runs/drums-15000/extra-t$t.tok
done
```

## 7. Put the drum model in the plugin

The plugin reads the model shape from the `model.json` written next to the
checkpoint, so any trained size works (bigger ones cost more CPU per voice).

```sh
target/release/sp-midi strip-checkpoint \
  --input data/drums/runs/drums-15000/best.bin \
  --output plugin/sp-midi-vst3/assets/model.bin
cargo test --release            # checks the asset matches the vocabulary
INSTALL=1 scripts/build-plugin.sh
```

Set the plugin's `Output Channel` to 10. On channel 10 the Density control adds
ghost notes on the groove's most used kit piece (see `docs/infill.md`); 0 turns
it off.

## 8. Optional: metric format (bars/beats) for comparison

Same files, different token layout. Non-4/4 files are skipped; check
`files_wrong_meter` in the summary.

```sh
git pull
CODEC=metric COUNT=10000 bash scripts/prepare-drums.sh     # -> data/drums-metric
cat data/drums-metric/summary.json
TOKENS_DIR=data/drums-metric/train-tokens VALIDATION_DIR=data/drums-metric/val-tokens \
  RUNS_DIR=data/drums-metric/runs RUN_NAME=metric-15000 STEPS=15000 MIDI_CHANNEL=10 \
  bash scripts/train-dev.sh 2>&1 | tee data/drums-metric/metric-15000.out
```

Compare both runs (loss per note plus musical metrics of generated samples):

```sh
bash scripts/compare-codecs.sh \
  data/drums/val-tokens,data/drums/runs/drums-15000/best.bin \
  data/drums-metric/val-tokens,data/drums-metric/runs/metric-15000/best.bin
```

The plugin can't play metric-format models yet; use the `.mid` samples.

## 9. Optional: the new candle model core

First build takes a few minutes (downloads and compiles candle).

```sh
git pull
cargo build --release --features candle
target/release/sp-midi train --core candle \
  --tokens-dir data/drums/train-tokens \
  --checkpoint data/drums/candle-15000/model.safetensors \
  --steps 15000 --batch-size 8 --warmup 100 --decay 15000 --checkpoint-every 1000 \
  2>&1 | tee data/drums/candle-15000.out
```

Compare with the femtoGPT run (both use the event-format tokens):

```sh
bash scripts/compare-codecs.sh \
  data/drums/val-tokens,data/drums/runs/drums-15000/best.bin \
  data/drums/val-tokens,data/drums/candle-15000/model.safetensors
```

Render more samples (`--channel 10` for drums):

```sh
target/release/sp-midi generate --checkpoint data/drums/candle-15000/model.safetensors \
  --count 1024 --channel 10 --repetition-penalty 1.0 --temperature 0.8 \
  --output data/drums/candle-15000/sample.tok
```

The plugin still uses femtoGPT checkpoints.

## Sharing results back

Paste or attach `summary.json`, `loss-summary.txt`, the `compare-codecs.sh`
output, and a sample `.mid` or `.tok` into the chat.
