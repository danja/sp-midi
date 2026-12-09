# Stochastic Parrot for MIDI

**MIDI GPT VST**

Data preparation and harnesses for a tiny
transformer trained on the [Lakh MIDI Dataset](https://colinraffel.com/projects/lmd/#get).

See [docs/index.md](docs/index.md) for the living design documents.

## Status

The full dev path is wired end to end: inventory → seeded manifest → strict MIDI
extraction → token validation → deterministic train/validation split → femtoGPT
training/checkpoints → token stream and MIDI generation → held-out evaluation.

The token format is **vocab v3**: 167 symbols with note triples `N V D`
(pitch, velocity bin, duration), rest pairs `R D`, and an `S` prefix for a note
that starts together with the next one (chords, simultaneous drum hits).
Velocity is quantized to 8 bins and durations use 26 buckets up to 8192 ticks.
V3 fixes a v2 encoder bug where simultaneous notes were serialized one after
another and timing drifted for the rest of the track, so **v2 token streams and
checkpoints must be re-extracted and retrained**; the v1/v2 loss figures below
were measured on drifted data.

Prior v1 dev runs reached held-out loss `2.93` (1.5k), `2.76` (5k/7.5k), `2.44`
(10k/15k), `1.80` (25k/37k), and `1.63` (50k/75k). Those results are useful as
baselines, but a full v2 training run is needed before comparing quality.

The live plugin samples from raw logits with a grammar mask, softmax
temperature, top-k/top-p and repetition penalty; the CLI keeps the legacy
CDF-cutoff sampler. The embedded plugin checkpoint is currently a tiny v2 smoke
checkpoint for build/test compatibility; replace it with a trained v2 checkpoint
before musical evaluation.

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

### Drums only

`extract --channels drums` keeps only GM percussion (MIDI channel 10);
`--channels no-drums` is the complement for melodic models. In drum mode each
hit's `D` is the time to the next hit (drum note-offs are arbitrary), so the
stream carries pure rhythm. `--grid 4` snaps onsets to 32nds/16th triplets and
`--min-notes` drops short fragments. `scripts/prepare-drums.sh` wraps this:

```sh
COUNT=10000 bash scripts/prepare-drums.sh       # data/drums/{tokens,train-tokens,val-tokens}
TOKENS_DIR=data/drums/train-tokens VALIDATION_DIR=data/drums/val-tokens \
  RUNS_DIR=data/drums/runs RUN_NAME=drums-15000 STEPS=15000 MIDI_CHANNEL=10 \
  bash scripts/train-dev.sh
```

`generate --channel 10` (or `MIDI_CHANNEL=10` in the script) renders samples on
the drum channel so any GM player uses a kit.

### Token formats

`extract --codec event|metric` picks the token layout; the choice is recorded
in `codec.json` and in checkpoints, so training and generation follow it
automatically. `metric` writes bar, beat and slot tokens instead of durations
(and 9 kit classes for drums). On synthetic drums it learned faster early but
`event` was ahead by 2000 steps, so `event` stays the default. See
`docs/codecs.md`.
`sp-midi metrics DIR...` reports musical statistics (notes per bar, grid share,
polyphony, bar repetition) for data or generated samples, and
`scripts/compare-codecs.sh` puts runs side by side. The plugin still plays the
`event` format only.

### Model cores

`train --core candle` (build with `--features candle`) trains a new
transformer core (rotary positions, KV cache) in place of femtoGPT. On the
synthetic drums it trained 8× faster per step, reached 23% lower held-out loss
and generated 14× faster. `generate`, `evaluate` and the scripts pick the core
from the checkpoint. See `docs/model-core.md`.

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
--input <run>/best.bin --output inference.bin` exports a weight-only checkpoint
(optimizer state removed) for embedding in the plugin.

Run `cargo test` for unit tests.

## Live VST3 plugin

`plugin/sp-midi-vst3` is a self-contained VST3/CLAP instrument with an embedded
checkpoint. It generates notes on a background thread and emits them to the
host's MIDI output with sample-accurate timing. The checked-in asset is
currently a tiny v2 smoke checkpoint; replace it with a trained v2 checkpoint
for real musical output.

`Transport Sync` is on by default: in VST3/CLAP hosts it follows DAW tempo, play
state, and BBT position; standalone mode or a host without usable BBT falls back
to the free-running `Tempo` parameter. No offline switch is needed: a synced
host that processes much faster than real time, submits an unusually large
buffer, or advances the sample position while stopped is treated as rendering
for that block; a playing transport with frozen/stepping host clocks is detected
too. The plugin asks the generator for the ticks it needs, restarts the sample
timeline at frame 0 while remembering the stream tick where it began, and drains
the event ring while waiting. Normal playback never takes the waiting path.
Incoming NoteOns seed the next generated chunk without discarding notes already
queued.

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
chunk size, lookahead, incoming velocity gate, and seed. Sampling masks out tokens that would break the `N V D` / `R D` grammar.
`Density = 0` passes tokens through unchanged; higher values split long notes on
the grid and fill gaps with Euclidean rhythms on the line's own 16th grid, using
passing tones from the line's own recent pitch set, or ghost notes on the most
used kit piece for a voice on channel 10 (`docs/infill.md`).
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
