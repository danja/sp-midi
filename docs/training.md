# Training Harness

## Purpose

Drive femtoGPT over the tokenized dev corpus, produce checkpoints, and give
enough observability to tell whether the model is learning before scaling to
the full Lakh dataset. See [model.md](model.md) for the wrapper and
[data-prep.md](data-prep.md) / [tokenizer.md](tokenizer.md) for the input.

## Interface

`sp-midi train` takes `--tokens-dir`, `--checkpoint`, `--steps`, `--batch-size`,
model hyperparameters (`--context`, `--embedding`, `--layers`, `--heads`,
`--dropout`), optimizer settings (`--lr-base`, `--lr-min`, `--warmup`,
`--decay`), and `--seed`. `--max-streams` limits the corpus for smoke tests.

The harness encodes every `.tok` file into a flat `Vec<usize>` and runs
femtoGPT's `train_cpu` loop. Stream boundaries are marked by their existing
`<BOS>`/`<EOS>` tokens, but femtoGPT's random window sampling can still span a
boundary.

## Training loop baseline

Start from femtoGPT's own defaults:

* Optimizer: `AdamW`.
* Learning rate: linear warmup (100 steps) to 1e-3, then linear decay to 1e-5
  over ~50,000 steps.
* Callback every N steps: generate a short sample with `infer`, decode it with
  the tokenizer, and save a checkpoint.
* Log step, loss, elapsed time, and sample output to a run log.

Keep the first runs short. A smoke test that overfits a handful of songs is the
fastest way to prove the whole pipeline (extraction → tokens → training →
generation) is wired correctly.

## Checkpointing and reproducibility

* Write checkpoints atomically (temp file then rename) so an interrupted run
  cannot corrupt the last good state.
* Save optimizer state, hyperparameters, vocabulary version, and seed alongside
  the weights. A manifest hash and code revision should be added before any
  long run.
* Support resume: load the checkpoint with optimizer state and continue.
  Refuse to resume if the config or vocabulary version does not match.
* Retain "last" and "best" (by validation loss) checkpoints.

## Evaluation

* Hold out a fixed subset of files (by checksum-derived hash) before training;
  never train on those tokens.
* Track token-level cross-entropy loss on the holdout at each checkpoint.
* Inspect generated samples manually for musical plausibility; loss alone is
  not sufficient, but automated checks (valid token grammar, no runaway repeats)
  can catch regressions cheaply.

## Current implementation

```sh
cargo run --release -- train --steps 100 --batch-size 4 --max-streams 16 \
  --warmup 1 --decay 1000 --checkpoint data/dev/probe.bin
```

Adding the same `--checkpoint` on a later run resumes from it (config must
match). `--checkpoint-every` and `--sample-every` count femtoGPT callback
invocations, which occur every 10 training steps. Checkpoints are written
atomically as `model.bin` plus `model.json`.

A 100-step probe on 16 streams (context 64, embedding 64, 4 layers/4 heads,
batch 4) took about 0.17 s/step on CPU and reduced loss from ~4.99 (random
baseline for a 147-token vocabulary) to ~3.5. Resuming continued at optimizer
step 101. This is a wiring check, not evidence of musical quality.

## Reusable long run

`scripts/train-dev.sh` wraps the full workflow:

```sh
scripts/train-dev.sh
STEPS=200 BATCH_SIZE=4 RUN_NAME=quick scripts/train-dev.sh
```

Settings are environment variables (`RUN_NAME`, `STEPS`, `BATCH_SIZE`,
`CONTEXT`, `EMBEDDING`, `LAYERS`, `HEADS`, `DROPOUT`, `SEED`, `LR_BASE`,
`LR_MIN`, `WARMUP`, `DECAY`, `CHECKPOINT_EVERY`, `SAMPLE_EVERY`,
`SAMPLE_TOKENS`, `COUNT`, `TEMPERATURES`, `MAX_STREAMS`, `TOKENS_DIR`,
`VALIDATION_DIR`, `EVAL_STEPS`, `EVAL_BATCH_SIZE`). It builds the binary, trains
into `data/dev/runs/<RUN_NAME>/`, generates samples at each requested
temperature, optionally measures held-out loss, validates all `.tok` files in
the run directory, and writes `train.log`, `loss-summary.txt`, and per-run
generation/evaluation logs. `LC_ALL=C` is exported so `awk` parses decimal
points consistently.

A smoke run (`RUN_NAME=script-smoke STEPS=2 ...`) verified the script including
checkpointing, generation, validation, and the loss summary.

## Dev run: `dev-1500`

The default run (1,500 steps, batch 8, full 1,000-file dev subset, context 64,
embedding 64, 4 layers/4 heads, seed 42) completed on CPU.

* Loss: first `4.9904137`, last `3.105895`, minimum `2.7710626`,
  mean `3.4545`.
* Window averages: `3.4880` (1–250), `3.0040` (251–500), `2.9920` (501–750),
  `2.8560` (751–1000), `2.7760` (1001–1250), `2.7840` (1251–1500).
* The sharp early drop ended in a plateau after roughly 1,000 steps; more steps
  at this configuration are unlikely to help much without a larger model,
  longer context, or different data.
* Checkpoints are written every 50 callbacks (roughly every 500 steps), with a
  final `model.bin` (2.6 MB) and `model.json`.
* The six in-training samples show the grammar being learned: early samples are
  mostly rests, later ones contain repeated pitch/duration pairs.

These are **training** losses, not held-out validation losses. The run is
evidence that the model learns the token distribution, not that it produces
good music.

## Held-out run: `dev-1500-holdout`

`sp-midi split-validation` assigns streams by `SHA256(seed:filename)`, so the
split is reproducible without reading file contents. With seed 42 and a 10%
validation fraction it produced 4,529 train and 510 validation streams
(`data/dev/split.txt`). The same 1,500-step configuration was then retrained
on train-only streams:

```sh
target/release/sp-midi split-validation
TOKENS_DIR=data/dev/train-tokens \
  VALIDATION_DIR=data/dev/val-tokens \
  RUN_NAME=dev-1500-holdout \
  scripts/train-dev.sh
```

* Training loss: first `4.9905643`, last `2.725788`, minimum `2.5427184`,
  mean `3.1995`.
* Window averages: `3.4720`, `2.9520`, `2.4680`, `2.2720`, `2.2600`, `2.1600`.
* Held-out loss: 200 sampled windows, mean `2.9041`, minimum `1.9065437`
  (`validation-summary.txt`). The gap from the final training window (~2.16)
  shows a real generalisation gap, though the model is still far better than
  the ~4.99 random baseline.

`sp-midi evaluate` reuses `train_cpu` with a zero learning rate because femtoGPT
has no teacher-forced evaluation API. It samples windows, prints their losses,
and never saves the checkpoint, so no training state is changed. Mean and
extrema are summarised with `awk`.

## Best-checkpoint selection: `dev-1500-holdout-best`

Training now also writes retained copies named `checkpoint-step-<step>.bin`
(with matching `.json`) at each checkpoint callback. With
`CHECKPOINT_EVERY=50`, a 1,500-step run saved steps 491, 991, and 1491. When
`VALIDATION_DIR` is set, `scripts/train-dev.sh` evaluates the final checkpoint
and every retained checkpoint on the holdout, copies the lowest-mean-loss one
to `best.bin`/`best.json`, and samples from it. `SELECT_BEST=0` disables this.

The same 1,500-step holdout configuration was rerun with selection enabled:

| Checkpoint | Held-out mean loss |
| --- | --- |
| step 491 | 3.1763 |
| step 991 | 3.0089 |
| step 1491 | **2.9349** |
| final (step 1500) | 2.9459 |

The winner was step 1491, marginally better than the final checkpoint; the
monotonic improvement confirms there was no early-stopping win at this scale.
Training loss for this run: first `4.9900975`, last `2.9267802`, mean `3.2758`.
`best-checkpoint.txt` records the source and its validation summary, and
`sample-checkpoint.txt` records which weights produced the samples.

## Open questions

* How to feed more data than fits in a single `&[usize]`: shard the corpus and
  train sequential windows, or extend femtoGPT to accept an iterator.
* Batch size and whether CPU `train_cpu` or GPU `train` is practical on the
  available hardware (GPU needs OpenCL).
* Context length, given the quadratic attention cost and the token rate of the
  chosen grammar.
* Early-stopping criterion and how often to sample during long runs.
