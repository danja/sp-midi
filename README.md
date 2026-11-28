# sp-midi

Stochastic Parrot for MIDI: data preparation and harnesses for a tiny
transformer trained on the [Lakh MIDI Dataset](https://colinraffel.com/projects/lmd/#get).

See [docs/index.md](docs/index.md) for the living design documents.

## Status

The full dev path is wired end to end: inventory → seeded manifest → strict MIDI
extraction → token validation → deterministic train/validation split → femtoGPT
training/checkpoints → token stream and MIDI generation → held-out evaluation.
A 1,500-step run reduced loss from `4.99` to a ~`2.16` final training window;
held-out loss was `2.90`. Output is grammatically valid but still rest-heavy
and not musically convincing.

## Setup

Rust is installed at `~/.cargo/bin`. If `cargo` is not on your PATH:

```sh
export PATH="$HOME/.cargo/bin:$PATH"
```

The LMD-full files are expected in `data/lmd_full` (gitignored). femtoGPT is a
relative path dependency at `../femtoGPT`.

## Data pipeline

```sh
cargo run --release -- inventory         # write data/inventory.txt
cargo run --release -- select-dev        # write data/dev-manifest.txt (seed 42, 1000 files)
cargo run --release -- extract           # write data/dev/{tokens,errors.tsv,summary.json}
cargo run --release -- validate          # check every token stream decodes
cargo run --release -- split-validation  # 90/10 hashed split into train-/val-tokens
```

## Training and generation

For a full dev run with logs, checkpoints and samples:

```sh
scripts/train-dev.sh                 # 1500 steps, batch 8, full dev corpus
STEPS=200 BATCH_SIZE=4 RUN_NAME=quick scripts/train-dev.sh
```

Everything is overridable by environment variable (`STEPS`, `BATCH_SIZE`,
`SEED`, `CONTEXT`, `TEMPERATURES`, `MAX_STREAMS`, `VALIDATION_DIR`, ...).
Outputs go to `data/dev/runs/<RUN_NAME>/`. For a held-out evaluation:

```sh
TOKENS_DIR=data/dev/train-tokens \
  VALIDATION_DIR=data/dev/val-tokens \
  RUN_NAME=dev-1500-holdout \
  scripts/train-dev.sh
```

`sp-midi evaluate --checkpoint ... --tokens-dir ...` can also measure held-out
loss for an existing checkpoint without changing it.

The underlying commands are also usable directly:

```sh
cargo run --release -- train --steps 100 --batch-size 4 --max-streams 16 \
  --warmup 1 --decay 1000 --checkpoint data/dev/probe.bin

cargo run --release -- generate --checkpoint data/dev/probe.bin \
  --count 100 --output data/dev/sample.tok
```

Training resumes when `--checkpoint` already exists and the config matches.
Generation writes `sample.tok` and `sample.mid`.

Run `cargo test` for unit tests.
