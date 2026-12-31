# Training Harness

## Purpose

Drive femtoGPT over the tokenized dev corpus, produce checkpoints, and give
enough observability to tell whether the model is learning before scaling to
the full Lakh dataset. This was written for femtoGPT, the first core. The models in
the plugin were trained with the candle cores, and [model.md](model.md) describes
both. See [data-prep.md](data-prep.md) / [tokenizer.md](tokenizer.md) for the input.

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

The first runs started from femtoGPT's own defaults:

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
  --warmup 1 --decay 1000 --checkpoint data/dev/probe.safetensors
```

Adding the same `--checkpoint` on a later run resumes from it (config must
match). This trains a candle transformer. `--core lstm` and `--core femto` choose
the others, and a checkpoint that exists keeps its own core. `--checkpoint-every`
counts steps (default 500), and `--keep-checkpoints` keeps a numbered copy of each.
With femtoGPT, `--checkpoint-every` and `--sample-every` count tens of steps, numbered
copies are always kept, and the file ends in `.bin` rather than `.safetensors`. A
`model.json` goes with either.

A 100-step femtoGPT probe on 16 streams (context 64, embedding 64, 4 layers/4 heads,
batch 4) took about 0.17 s/step on CPU and reduced loss from ~4.99 (random
baseline for the then 147-token v1 vocabulary) to ~3.5. Resuming continued at
optimizer step 101. This is a wiring check, not evidence of musical quality. The
vocabulary has 167 tokens now, so these figures don't carry over.

## Reusable long run

`scripts/train-dev.sh` wraps the full workflow:

```sh
scripts/train-dev.sh
STEPS=200 BATCH_SIZE=4 RUN_NAME=quick scripts/train-dev.sh
```

Settings are environment variables (`CORE`, `RUN_NAME`, `STEPS`, `BATCH_SIZE`,
`CONTEXT`, `EMBEDDING`, `LAYERS`, `HEADS`, `DROPOUT`, `SEED`, `LR_BASE`,
`LR_MIN`, `WARMUP`, `DECAY`, `CHECKPOINT_EVERY`, `SAMPLE_EVERY`,
`SAMPLE_TOKENS`, `COUNT`, `TEMPERATURES`, `MAX_STREAMS`, `TOKENS_DIR`,
`VALIDATION_DIR`, `EVAL_STEPS`, `EVAL_BATCH_SIZE`). It builds the binary, trains
into `data/dev/runs/<RUN_NAME>/`, generates samples at each requested
temperature, optionally measures held-out loss, validates all `.tok` files in
the run directory, and writes `train.log`, `loss-summary.txt`, and per-run
generation/evaluation logs. `LC_ALL=C` is exported so `awk` parses decimal
points consistently.

`CORE` is `candle` by default. A run directory that already has a femtoGPT `model.bin`
stays with femtoGPT. The runs below were all made with femtoGPT, so repeating one
needs `CORE=femto`. `CHECKPOINT_EVERY` is in tens of steps for every core. Only
femtoGPT uses `DROPOUT` and prints samples while training.

A smoke run (`RUN_NAME=script-smoke STEPS=2 ...`) verified the script including
checkpointing, generation, validation, and the loss summary.

## Dev run: `dev-1500`

The default run (1,500 steps, batch 8, full 1,000-file dev subset, context 64,
embedding 64, 4 layers/4 heads, seed 42) completed on CPU.

* Loss: first `4.9904137`, last `3.105895`, minimum `2.7710626`,
  mean `3.4545`.
* Window averages: `3.4880` (1-250), `3.0040` (251-500), `2.9920` (501-750),
  `2.8560` (751-1000), `2.7760` (1001-1250), `2.7840` (1251-1500).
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

For femtoGPT checkpoints, `sp-midi evaluate` reuses `train_cpu` with a zero learning
rate, because femtoGPT has no teacher-forced evaluation API. The candle and LSTM
cores compute the loss directly. It samples windows, prints their losses,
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

## Scaling the data: `dev5-2500` and `dev5-7500`

The 5,000-file subset has 41.9M training tokens versus 8.3M for the 1,000-file
subset. A first 2,500-step run (`dev5-2500`) was therefore undertrained: it saw
only about 3% of its tokens, compared with 9% for the 1,500-step 1k run. On its
own holdout it reached `3.0198`, worse than the 1k run's `2.9349`; cross-eval
confirmed the gap (`dev5-2500` = `3.0497` on the 1k holdout, `dev1-best` =
`2.9312` on the 5k holdout). Sample note density at low temperature improved,
but this was an undertrained model, not a better one.

A longer 7,500-step run (`dev5-7500`) equalised exposure. It was interrupted by
a tool timeout at step 6,164 and resumed from the step-5,991 checkpoint; the
two log segments were concatenated into `train.log`. Best-checkpoint results:

| Checkpoint | Held-out mean loss |
| --- | --- |
| step 5,991 | 2.9704 |
| step 6,482 | 2.8831 |
| step 6,982 | 2.8429 |
| step 7,482 | **2.7602** |
| final (step 7,500) | 2.8618 |

Cross-evaluation confirms a real improvement: `dev5-7500` best scored `2.8554`
on the original 1k holdout (vs `2.9349` for `dev1-best`), and `2.7602` on its
own holdout (vs `2.9312` for `dev1-best`). More data helps **only when training
is long enough to use it**. Training loss: first `4.9899564`, last `3.078223`,
mean `3.0967` over 7,673 logged steps.

## Cost scaling

Measured throughput on this CPU (from logged per-step elapsed times) is
**~0.27 s/step** for the small model (batch 8, context 64) and **~1.6 s/step**
for a larger model (batch 4, context 128, embedding 128, 8 heads, 6 layers).
Step cost is independent of corpus size; corpus size only changes how many
steps are needed for a given coverage. At ~8.3k tokens per file, ~512 sampled
tokens/step, and the ~9% coverage that worked for the 1k/5k runs, steps needed
are roughly `1.5 × file_count`:

| Files | Train tokens | Steps for ~9% coverage | Small model | Larger model |
| --- | --- | --- | --- | --- |
| 5k | 42M | 7,500 | ~34 min | ~3.4 h |
| 10k | 83M | 15,000 | ~1.1 h | ~6.8 h |
| 25k | 208M | 37,000 | ~2.8 h | ~17 h |
| 50k | 417M | 74,000 | ~5.5 h | ~33 h |
| 100k | 835M | 147,000 | ~11 h | ~66 h |
| 178k | 1.5B | 262,000 | ~20 h | ~5 days |

One-time extraction of the full corpus would add ~2-3 h. Loading 1.5B tokens
as a single `Vec<usize>` needs ~12 GB, so sharding/iterable training is required
beyond roughly 25k files. Checkpoint evaluation also adds up: each retained
checkpoint costs ~25-100 s depending on model size.

A larger-model probe (`dev5-big-3000`, 5k data, context 128, embedding 128,
8 heads, 6 layers, batch 4) was started but stopped after step 1,130 because
it was too slow. Its held-out losses at steps 241/491/741/991 were
`3.7631/3.7083/3.7166/3.7582`, versus `3.1679/3.0505` for the small model at
steps 491/991. It needs several thousand more steps to converge, so CPU
scaling of model size is poor value here. More data with the small model, or a
GPU/sharded-fork route, is the better use of time.

## Scaling to 10k files: `dev10-15000`

The 10,000-file subset has 45,760 training streams / ~83M tokens. A
15,000-step run at ~9% coverage was split into three 5,000-step segments to fit
the tool's per-command timeout: the first segment used `scripts/train-dev.sh`,
the next two resumed directly with the same CLI arguments appending to
`train.log`, and a final `SKIP_TRAIN=1` invocation evaluated every checkpoint
and generated samples.

```sh
TOKENS_DIR=data/dev10/train-tokens VALIDATION_DIR=data/dev10/val-tokens \
  RUN_NAME=dev10-15000 STEPS=5000 WARMUP=200 DECAY=15000 \
  CHECKPOINT_EVERY=200 EVAL_STEPS=100 scripts/train-dev.sh
# repeat with the same args for segments 2 and 3 (the script resumes)
SKIP_TRAIN=1 TOKENS_DIR=data/dev10/train-tokens \
  VALIDATION_DIR=data/dev10/val-tokens RUN_NAME=dev10-15000 \
  CHECKPOINT_EVERY=200 EVAL_STEPS=100 scripts/train-dev.sh
```

Training loss: first `4.990088`, last `2.3205712`, minimum `1.7695951`, mean
`2.8035` over 15,000 steps. Best checkpoint was step 13,991 with held-out mean
`2.4379` (100 windows). Earlier checkpoints: `3.0783` (1,991), `3.0270`
(3,991), `2.7664` (6,991), `2.5728` (8,991), `2.5211` (11,991).

Cross-evaluation on fixed holdouts, using the same 100-window budget:

| Model | On 1k holdout | On 5k holdout |
| --- | --- | --- |
| `dev5-7500` best | 2.9083 | 2.8978 |
| `dev10-15000` best | **2.4730** | **2.3642** |

Doubling data and steps again produced another clear gain. `SKIP_TRAIN=1` in
the script skips the training command but still evaluates retained checkpoints,
selects `best.bin`, generates samples, and validates outputs.

## Scaling to 25k files: `dev25-37000`

The 25,000-file subset has 115,094 training streams / ~208M tokens. A 37,000-step
small-model run was split into seven 5,000-step segments plus a final 2,000-step
segment, all launched in one background script (`/tmp/opencode/dev25-remaining.sh`)
that appended to a single `train.log`; a final `SKIP_TRAIN=1` pass evaluated all
checkpoints and generated samples.

Training loss: first `4.9906487`, last `2.1577623`, minimum `0.8057307`, mean
`2.1684` over 37,000 steps. Best-checkpoint results:

| Checkpoint | Held-out mean loss |
| --- | --- |
| step 4,991 | 2.8873 |
| step 9,991 | 2.1263 |
| step 14,991 | 2.1239 |
| step 19,991 | 1.9514 |
| step 24,991 | 1.8447 |
| step 29,991 | 1.8122 |
| step 34,991 | **1.8040** |
| final (step 37,000) | 1.8747 |

Cross-evaluation on the older fixed holdouts (100 windows each):

| Holdout | `dev25-37000` best loss |
| --- | --- |
| 10k validation | 1.6972 |
| 5k validation | 1.9329 |
| 1k validation | 1.8762 |

Loss keeps dropping with more data and steps: the 25k best improved by ~0.63
nats over the 10k best on their own holdouts (`1.8040` vs `2.4379`), a larger
absolute gain than 5k→10k (~0.32). More data had not saturated at this scale.
The final checkpoint was slightly worse than step 34,991, so best-checkpoint
selection still matters.

## Sharded training

A single `Vec<usize>` for the full corpus (~1.5B tokens) would need ~12 GB, so
`train` now supports `--shard-index N --shard-count M`. Token streams are
assigned by their position in the sorted file list (`index % M`), giving
disjoint, reproducible, roughly balanced shards; each process only holds one
shard's tokens. `scripts/train-dev.sh` exposes the same knobs as
`SHARD_INDEX`/`SHARD_COUNT`.

Because femtoGPT keeps `OptimizerState.step` inside the checkpoint, resuming
from `model.bin` on the next shard continues both the AdamW moments and the
global LR schedule. Checkpoint numbering uses the global optimizer step, so
retained checkpoints from consecutive segments do not collide. The only thing
lost is windows that would cross a shard boundary; with shards of tens of
millions of tokens that fraction is negligible. No femtoGPT patch is needed.

## Scaling to 50k files: `dev50-75000`

The 50,000-file subset has 229,222 training streams / ~417M tokens and 25,455
validation streams / ~47.7M tokens. The run used five shards, each trained in
three 5,000-step segments (15 segments total, 75,000 optimizer steps). Each
segment resumed from the shared `model.bin`, so AdamW moments and the global
`DECAY=75000` schedule carried across shards; checkpoints were retained every
500 callbacks (~5,000 steps). A final `SKIP_TRAIN=1` pass evaluated all retained
checkpoints plus the final weights, then generated samples.

Training loss: first `4.990623`, last `1.285192`, minimum `0.70202076`, mean
`1.9103` over 75,000 steps. Validation results (100 sampled windows each):

| Checkpoint | Held-out mean loss |
| --- | --- |
| step 4,991 | 2.5739 |
| step 9,991 | 2.1181 |
| step 14,991 | 1.9559 |
| step 19,991 | 1.8578 |
| step 24,991 | 1.9535 |
| step 29,991 | 1.8824 |
| step 34,991 | 1.8078 |
| step 39,991 | 1.7529 |
| step 44,991 | 1.7965 |
| step 49,991 | 1.7806 |
| step 54,991 | 1.7960 |
| step 59,991 | 1.7483 |
| step 64,991 | 1.7334 |
| step 69,991 | 1.7158 |
| step 74,991 | 1.6879 |
| final (step 75,000) | **1.6332** |

The final checkpoint beat every retained intermediate checkpoint, so
`best-checkpoint.txt` points at `model.bin` rather than a step file. Its
100-window final evaluation was `first_loss=1.1561854 last_loss=1.9472065
min_loss=0.2050173 mean_loss=1.6332`. Loss decreased steadily but noisily;
step 24,991 briefly regressed before the longer-decay tail took over.

Cross-evaluation on the fixed hashed holdouts (100 windows each, batch 1):

| Holdout | `dev25-37000` best | `dev50-75000` best |
| --- | --- | --- |
| 50k validation | 1.9028 | **1.6332** |
| 25k validation | 1.8040 | **1.7277** |
| 10k validation | 1.6972 | **1.6603** |
| 5k validation | 1.9329 | **1.5047** |
| 1k validation | 1.8762 | **1.7658** |

The older holdouts remain valid comparisons: the hashed split uses
`SHA256(seed:filename)`, so the same streams are assigned to validation in every
nested subset, and none of them appear in the 50k training shards. The 50k model
improves on the 25k model on every shared holdout. The gains are smaller on the
10k/25k holdouts (~0.04-0.08 nats) and larger on 5k (~0.43) and on the 50k
holdout itself (~0.27). These are sampled estimates: femtoGPT's `train_cpu`
picks windows with `rand::thread_rng`, so repeating a 100-window evaluation
varies by a few hundredths. Raw logs are in `cross-eval.txt` in the run folder.

See [generative.md](generative.md) for sample-quality caveats: lower loss did
**not** translate into reliably better musical output, so the VST3 plugin
kept the 25k checkpoint at the time. It has different models now, see
[model.md](model.md).

## Full dataset preparation and training

For a from-scratch full LMD-full run, the prepared scripts are:

```sh
# 1) Inventory, extract, validate, and split the full corpus.
#    Resumable: extraction skips existing .tok files.
bash scripts/prepare-full.sh

# 2) Train across sharded token files, resuming the same checkpoint.
#    Defaults are conservative; tune for your machine.
RUN_NAME=full-400k STEPS=50000 DECAY=400000 SHARD_COUNT=8 \
  CHECKPOINT_EVERY=500 SAMPLE_EVERY=2000 EVAL_STEPS=200 \
  bash scripts/train-full.sh
```

`prepare-full.sh` writes under `data/full/` by default: `inventory.txt`,
`full-manifest.txt`, `tokens/`, `errors.tsv`, `summary.json`, `split.txt`,
`train-tokens/`, and `val-tokens/`. Set `VAL_FRACTION=0.02` (default) to keep a
small fixed holdout while maximizing training data; use `SEED=42` for
reproducibility.

`train-full.sh` wraps `scripts/train-dev.sh` with `RUNS_DIR=data/full/runs`,
`TOKENS_DIR=data/full/train-tokens`, and `VALIDATION_DIR=data/full/val-tokens`.
It runs shards sequentially, each resuming from the same checkpoint so the LR schedule
carries across shards. AdamW moments carry across with `CORE=femto` only; the other
cores start them afresh at each shard. `DECAY` should cover the total planned
optimizer steps across all shards.

Before a long run, record the exact command, git revision, manifest hash, and
data summary. Keep `train.log`, retained checkpoints, `best-checkpoint.txt`, and
validation summaries; they are the audit trail for the run.

## Training on an NVIDIA card

The candle and LSTM cores can train and evaluate on a card through CUDA, with
`--device cuda` in a build that has the `cuda` cargo feature. The default is
still the CPU, and the default build doesn't need any of this. Checkpoints are
the same either way, so a run can change device when it resumes, and the
plugin and browser version aren't affected. femtoGPT stays on the CPU.

On the RTX 5070 (12 GB) with CUDA 13.4 (12 December 2026), the tests pass:
from the same weights, 20 optimizer steps on the card give the CPU's losses to
within 0.01, for both cores. `scripts/gpu-benchmark.sh` with `STEPS=60` gave
these medians in ms per step, with nothing else running on the 20-core CPU:

| shape | parameters | batch 8, CPU | GPU | batch 64, CPU | GPU | batch 256, CPU | GPU |
|---|---|---|---|---|---|---|---|
| LSTM, 112 units, context 64 | 0.21M | 57 | 47 | 382 | 48 | 1,655 | 73 |
| transformer 64 dim, 4 layers, context 64 | 0.21M | 33 | 5 | 258 | 8 | 955 | 27 |
| transformer 128 dim, 6 layers, context 64 | 1.2M | 92 | 8 | 735 | 15 | 2,847 | 63 |
| transformer 256 dim, 8 layers, context 256 | 6.3M | 1,060 | 28 | 8,913 | 239 | | out of memory |

The transformers gain most: 6 to 12 times at the batch of 8 the scripts use,
and 35 to 45 times at bigger batches. The LSTM steps through its 64 tokens
one at a time, so at batch 8 the card is hardly faster. With batch 64 it is 8
times faster, but 8 times the windows per step also changes the training, so
the learning rate and step count would need retuning. The largest shape fits
at batch 64 and not at 256, where its attention scores alone take several GB.

The training scripts give each run one thread, so that several can share the
CPU. That way the 1.2M transformer took 190 ms a step, 5.3 hours for 100,000
steps. On the card, at 8 ms a step, the same run would take about 13 minutes.

Building needs the CUDA toolkit. An RTX 50-series card needs 12.8 or later,
and candle 0.11 supports up to 13.4. Mint's `nvidia-cuda-toolkit` package is
12.0, which is too old. NVIDIA's installer can put just the toolkit in the
home directory, leaving the driver alone, and doesn't need root. `--nox11`
stops it trying to open a terminal window when it isn't run from one:

```sh
wget https://developer.download.nvidia.com/compute/cuda/13.4.3/local_installers/cuda_13.4.3_linux.run
echo "d79b49d3ab39f5d45d48d91b31275de4  cuda_13.4.3_linux.run" | md5sum -c
sh cuda_13.4.3_linux.run --nox11 --silent --toolkit --toolkitpath=$HOME/cuda --no-man-page
```

Then, in each shell that builds or trains:

```sh
export CUDA_HOME=$HOME/cuda PATH=$HOME/cuda/bin:$PATH LD_LIBRARY_PATH=$HOME/cuda/lib64
cargo test --release --features cuda --target-dir target/cuda
bash scripts/gpu-benchmark.sh
```

The tests include one per core that takes 20 optimizer steps from the same
weights on the CPU and the card and compares the losses. The benchmark times
both at several shapes and batch sizes. The separate target directory keeps
the CUDA build from replacing the ordinary binary.

## Open questions

* Batch size and whether CPU `train_cpu` or GPU `train` is practical on the
  available hardware (GPU needs OpenCL).
* Context length, given the quadratic attention cost and the token rate of the
  chosen grammar.
* Early-stopping criterion and how often to sample during long runs.
* Whether the grammar-aware CLI sampler changes which checkpoints look best by
  ear compared with the old CDF-cutoff samples.
