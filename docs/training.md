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

## Open questions

* How to feed more data than fits in a single `&[usize]`: shard the corpus and
  train sequential windows, or extend femtoGPT to accept an iterator.
* Batch size and whether CPU `train_cpu` or GPU `train` is practical on the
  available hardware (GPU needs OpenCL).
* Context length, given the quadratic attention cost and the token rate of the
  chosen grammar.
* Early-stopping criterion and how often to sample during long runs.
