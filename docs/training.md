# Training Harness

## Purpose

Drive femtoGPT over the tokenized dev corpus, produce checkpoints, and give
enough observability to tell whether the model is learning before scaling to
the full Lakh dataset. See [model.md](model.md) for the wrapper and
[data-prep.md](data-prep.md) / [tokenizer.md](tokenizer.md) for the input.

## Planned interface

A CLI that takes, at minimum:

* `--manifest` — the dev (or full) file list from data preparation.
* `--tokenizer-config` — the versioned vocabulary and duration table.
* `--config` — model hyperparameters and training settings.
* `--checkpoint` — where to write/read `TrainingState` plus metadata.
* `--seed` — RNG seed for reproducibility.

The harness encodes the manifest into token IDs, constructs the GPT through the
wrapper in [model.md](model.md), and runs the femtoGPT training loop.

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
* Save `optimizer_step`, optimizer state, hyperparameters, vocabulary version,
  dataset manifest hash, seed, and code revision alongside the weights.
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

## Open questions

* How to feed more data than fits in a single `&[usize]`: shard the corpus and
  train sequential windows, or extend femtoGPT to accept an iterator.
* Batch size and whether CPU `train_cpu` or GPU `train` is practical on the
  available hardware (GPU needs OpenCL).
* Context length, given the quadratic attention cost and the token rate of the
  chosen grammar.
* Early-stopping criterion and how often to sample during long runs.
