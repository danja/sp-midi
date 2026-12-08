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

Set the plugin's `Output Channel` to 10 and `Density` to 0. Density fills gaps
with pentatonic notes, which makes sense for melody but not for drums.

## Sharing results back

Paste or attach `summary.json`, `loss-summary.txt` and a sample `.mid` or `.tok`
into the chat.
