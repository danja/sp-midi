# Stochastic Parrot for MIDI

**MIDI GPT VST**

Data preparation and harnesses for a tiny
transformer trained on the [Lakh MIDI Dataset](https://colinraffel.com/projects/lmd/#get).

See [docs/index.md](docs/index.md) for the living design documents.

## Status

The full dev path is wired end to end: inventory → seeded manifest → strict MIDI
extraction → token validation → deterministic train/validation split → femtoGPT
training/checkpoints → token stream and MIDI generation → held-out evaluation.
A 1,500-step run reduced loss from `4.99` to a ~`2.16` final training window;
best-checkpoint held-out loss was `2.93`. Scaling to 5,000 files with 7,500
steps improved it to `2.76`, 10,000 files with 15,000 steps to `2.44`,
25,000 files with 37,000 steps to `1.80`, and a sharded 50,000-file /
75,000-step run to `1.63`. Output is grammatically valid and increasingly
varied, but still short and repetitive rather than musical; much of the earlier
"rest collapse" was caused by misusing femtoGPT's CDF-cutoff temperature
parameter. The live plugin now samples from raw logits with a grammar mask,
softmax temperature, top-k/top-p and repetition penalty; the CLI keeps the
legacy CDF cutoff. The 50k model improves every fixed holdout, but its samples
collapse more often, so the live plugin still embeds the 25k checkpoint.
Generation runs
at ~66 tokens/s with ~19 MB RSS on this CPU, comfortably faster than real-time
playback.

## Setup

Rust is installed at `~/.cargo/bin`. If `cargo` is not on your PATH:

```sh
export PATH="$HOME/.cargo/bin:$PATH"
```

The LMD-full files are expected in `data/lmd_full` (gitignored). A minimal
femtoGPT v0.2.0 fork is vendored at `vendor/femto-gpt`, so no sibling checkout
is needed. It adds only `GPT::infer_with_sampler`; the CLI still uses upstream's
legacy `GPT::infer` CDF-cutoff sampler.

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
`SEED`, `CONTEXT`, `TEMPERATURES`, `MAX_STREAMS`, `VALIDATION_DIR`,
`SELECT_BEST`, `EVAL_STEPS`, `SHARD_INDEX`, `SHARD_COUNT`, ...).
`SHARD_COUNT`/`SHARD_INDEX` split the sorted token files across processes so
larger-than-memory corpora can be trained in segments. `TEMPERATURES` defaults
to `0.8 0.95 1.0`; femtoGPT treats temperature as a CDF cutoff, so values above
1 are rejected.
Outputs go to
`data/dev/runs/<RUN_NAME>/`. For a held-out evaluation with best-checkpoint
selection:

```sh
TOKENS_DIR=data/dev/train-tokens \
  VALIDATION_DIR=data/dev/val-tokens \
  RUN_NAME=dev-1500-holdout-best \
  scripts/train-dev.sh
```

This retains numbered checkpoints, evaluates each on the holdout, and writes
`best.bin` plus `best-checkpoint.txt`; samples are generated from that best
checkpoint. `SELECT_BEST=0` skips selection and `SKIP_TRAIN=1` skips training,
which is useful for evaluating a run that was completed in segments.
`sp-midi evaluate --checkpoint ... --tokens-dir ...` can measure held-out loss
for any checkpoint without changing it.

The underlying commands are also usable directly:

```sh
cargo run --release -- train --steps 100 --batch-size 4 --max-streams 16 \
  --warmup 1 --decay 1000 --checkpoint data/dev/probe.bin

cargo run --release -- generate --checkpoint data/dev/probe.bin \
  --count 100 --temperature 0.95 --top-k 40 --top-p 0.92 \
  --repetition-penalty 1.08 --output data/dev/sample.tok
```

Training resumes when `--checkpoint` already exists and the config matches.
Generation writes `sample.tok` and `sample.mid`. `sp-midi strip-checkpoint
--input data/dev/runs/dev25-37000/best.bin --output inference.bin` exports a
weight-only checkpoint (858 KB vs 2.6 MB) for embedding in the plugin.

Run `cargo test` for unit tests.

## Live VST3 plugin

`plugin/sp-midi-vst3` is a self-contained VST3/CLAP instrument with the 25k best
checkpoint embedded. It generates notes on a background thread and emits them to
the host's MIDI output with sample-accurate timing. `Transport Sync` is on by
default: in VST3/CLAP hosts it follows DAW tempo, play state, and BBT position;
standalone mode or a host without usable BBT falls back to the free-running
`Tempo` parameter. No offline switch is needed: a synced host that processes
much faster than real time, submits an unusually large buffer, or advances the
sample position while stopped is treated as rendering for that block; a playing
transport with frozen/stepping host clocks is detected too. The plugin asks the
generator for the ticks it needs, restarts the sample timeline at frame 0 while
remembering the stream tick where it began, and drains the event ring while
waiting. Normal playback never takes the waiting path. Incoming NoteOns seed the
next generated chunk without discarding notes already queued.

The dark egui editor uses two columns: CLOCK/ROUTING on the left and ENGINE on
the right, with the live status strip pinned above them.
Routing switches include `MIDI Trigger` (NoteOn seeds the next prompt, on by
default), `MIDI Thru` (off), and `Self Feedback` (on). `Input Channel` (default
1) filters trigger/thru notes, and `Output Channel` (default 1) routes both
generated and thru notes. `Voice Stack` (default 2, up to 4) runs independent
lines on consecutive channels from `Output Channel`, wrapping at 16; only the
first line is seeded by a host NoteOn. Engine controls include softmax
`Temperature` (default 0.9 T), `Top K` (40), `Top P` (0.92),
`Repetition Penalty` (1.08), generated-note velocity, `Density` (default 0.5),
chunk size, lookahead, incoming velocity gate, and seed. Sampling masks out tokens that
would break the `(note|rest, duration)` grammar. `Density = 0` passes tokens
through unchanged; higher values split long notes and fill long gaps with
short pentatonic notes.
The status strip shows clock/play state, queued-versus-sent/refused notes,
triggers, voice count, stream, and last note. Counters are cumulative for the
plugin instance, so render figures survive activation cycles. Raising `Voice Stack`
multiplies inference work by the voice count.

```sh
scripts/build-plugin.sh                 # build .so + standalone
INSTALL=1 scripts/build-plugin.sh       # also install to ~/.vst3
plugin/sp-midi-vst3/target/release/sp-midi-vst3 --backend dummy
```

No extra installation was needed here: Rust 1.100.1 satisfies nice-plug's MSRV,
JACK/ALSA libraries are present, and the local `nice-plug` and `nice-plug-egui`
checkouts at `~/github/nice-plug` build. A DAW is optional; JACK plus
`jack_midi_dump` was used to verify note_on/note_off output in standalone
free-running mode. See [docs/runtime.md](docs/runtime.md) for the design and the
RTP-MIDI server plan.
