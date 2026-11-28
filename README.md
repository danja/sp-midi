# sp-midi

Stochastic Parrot for MIDI: data preparation and harnesses for a tiny
transformer trained on the [Lakh MIDI Dataset](https://colinraffel.com/projects/lmd/#get).

See [docs/index.md](docs/index.md) for the living design documents.

## Status

The full dev path is wired end to end: inventory → seeded manifest → strict MIDI
extraction → token validation → femtoGPT training/checkpoints → token stream and
MIDI generation. This proves the plumbing; the model has only had short probes,
not a real training run.

## Setup

Rust is installed at `~/.cargo/bin`. If `cargo` is not on your PATH:

```sh
export PATH="$HOME/.cargo/bin:$PATH"
```

The LMD-full files are expected in `data/lmd_full` (gitignored). femtoGPT is a
relative path dependency at `../femtoGPT`.

## Data pipeline

```sh
cargo run --release -- inventory    # write data/inventory.txt
cargo run --release -- select-dev   # write data/dev-manifest.txt (seed 42, 1000 files)
cargo run --release -- extract      # write data/dev/{tokens,errors.tsv,summary.json}
cargo run --release -- validate     # check every token stream decodes
```

## Training and generation

```sh
cargo run --release -- train --steps 100 --batch-size 4 --max-streams 16 \
  --warmup 1 --decay 1000 --checkpoint data/dev/probe.bin

cargo run --release -- generate --checkpoint data/dev/probe.bin \
  --count 100 --output data/dev/sample.tok
```

Training resumes when `--checkpoint` already exists and the config matches.
Generation writes `sample.tok` and `sample.mid`.

Run `cargo test` for unit tests.
