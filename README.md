# Stochastic Parrot for MIDI

**MIDI GPT VST**

Small transformers trained on the
[Lakh MIDI Dataset](https://colinraffel.com/projects/lmd/#get), played live in
a VST3/CLAP plugin. The current focus is drums.

The design docs are indexed in [docs/index.md](docs/index.md), the plan with
its progress log is [improve-plan.md](improve-plan.md), and the next things to
run are in [commands.md](commands.md). AI assistants should start with
[AGENTS.md](AGENTS.md). Docs follow [docs/danify.md](docs/danify.md).

## Status

The whole path works end to end: inventory, seeded manifest, strict MIDI
extraction, token validation, a deterministic train/validation split,
training, held-out evaluation, and generation of token streams and MIDI.

Everything is built as swappable parts so ideas can be compared. There are two
token formats (`event`, the default, and `metric` with bar and beat tokens),
three model cores (the vendored femtoGPT, a candle transformer with rotary
positions and a key-value cache, and an LSTM whose inference is plain Rust), and a `metrics` command that measures
generated music against the training data. The choices are recorded in
`codec.json` and in each checkpoint, so later commands follow them.

On the 405-file Lakh sample in `data-preserve/` the candle core reaches 23%
lower held-out loss than femtoGPT at the same step count, trains about 8 times
faster per step and generates about 14 times faster. An LSTM of the same size
beats the transformer on held-out loss there, plays closer to the data's
density and runs at about 85 µs per token. Experiment results are
written up in `docs/codecs.md`, `docs/model-core.md`, `docs/density.md` and
`docs/infill.md`.

The `event` format is vocab v3: 167 symbols, with notes as `N V D` (pitch,
velocity bin, duration), rests as `R D`, and an `S` prefix for a note that
starts together with the next one. Velocity has 8 bins and durations 26 buckets
up to 8192 ticks. V3 fixed a v2 bug where simultaneous notes were written one
after another and timing drifted for the rest of the track, so v2 token files
and checkpoints need re-extracting and retraining. Loss figures from v1 and v2
runs aren't comparable with v3.

## Setup

Rust is at `~/.cargo/bin`. If `cargo` isn't on your PATH:

```sh
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release      # the CLI, including the candle core
cargo test --release
```

LMD-full goes in `data/lmd_full` (gitignored). A minimal femtoGPT v0.2.0 fork
is vendored at `vendor/femto-gpt`. It adds `GPT::infer_with_sampler`, which the
plugin and the femtoGPT adapter use.

## Data

```sh
cargo run --release -- inventory         # write data/inventory.txt
cargo run --release -- select-dev        # write data/dev-manifest.txt (seed 42, 1000 files)
cargo run --release -- extract           # write data/dev/{tokens,errors.tsv,summary.json}
cargo run --release -- validate          # check every token stream decodes
cargo run --release -- split-validation  # 90/10 hashed split into train-/val-tokens
```

`extract --channels drums` keeps only GM percussion (MIDI channel 10), and
`--channels no-drums` keeps the rest. In drum mode each hit's `D` is the time
to the next hit, since drum note-offs are arbitrary. `--grid 4` snaps onsets to
32nds and 16th triplets, and `--min-notes` drops short fragments.
`scripts/prepare-drums.sh` does all of this for a slice of Lakh:

```sh
DATA_DIR=data/drums20k COUNT=20000 bash scripts/prepare-drums.sh
```

`extract --codec metric` writes bar, beat and slot tokens instead of durations,
with the kit folded into 9 classes for drums. On real drums the `event` format
generated much more convincing grooves, so `event` stays the default. See
`docs/codecs.md`.

## Training and generation

The candle core is the one to use for new work:

```sh
target/release/sp-midi train --core candle \
  --tokens-dir data/drums20k/train-tokens --checkpoint data/drums20k/small/model.safetensors \
  --steps 30000 --batch-size 8 --warmup 300 --decay 30000 --checkpoint-every 2000
```

`--embedding`, `--layers`, `--heads` and `--context` set the shape. `--phase`
adds sin/cos features of song time at beat and bar periods, and `--activation
snake` swaps GELU for Snake; neither beat plain GELU on the Lakh sample (see
`docs/model-core.md`). Training resumes when the checkpoint exists and the
config matches. Without `--core candle` it trains femtoGPT as before.
`--core lstm --hidden 112 --layers 2` trains the LSTM at the same parameter
count.

```sh
target/release/sp-midi generate --checkpoint data/drums20k/small/model.safetensors \
  --count 1500 --temperature 0.8 --repetition-penalty 1.0 --channel 10 \
  --output data/drums20k/small/listen.tok
```

Generation writes the `.tok` and a `.mid` next to it. Sampling masks out
tokens that would break the grammar, then applies softmax temperature, top-k,
top-p and a repetition penalty. For drums use `--repetition-penalty 1.0`: the
default of 1.08 suppresses the repetition that grooves need. `--density`
(0 to 1) makes the model play more often by capping note and rest lengths
while it samples (`docs/density.md`).

To compare runs, `scripts/compare-codecs.sh` reports held-out loss (per token
and per note) and the musical metrics of generated samples for each checkpoint:

```sh
SAMPLES=16 COUNT=896 TEMPERATURE=0.8 REPETITION_PENALTY=1.0 \
bash scripts/compare-codecs.sh \
  data/drums20k/val-tokens,data/drums20k/small/model.safetensors \
  data/drums20k/val-tokens,data/drums20k/big/model.safetensors
```

`sp-midi metrics DIR...` on its own gives notes per active bar, empty bars,
16th-grid share, polyphony and bar repetition for any token files.
`sp-midi evaluate --checkpoint ... --tokens-dir ...` measures held-out loss
without touching the checkpoint.

`scripts/train-dev.sh` is the older femtoGPT harness, configured by environment
variables (`STEPS`, `BATCH_SIZE`, `SEED`, `CONTEXT`, `TEMPERATURES`,
`VALIDATION_DIR`, `SELECT_BEST`, `EVAL_STEPS`, `SHARD_INDEX`, `SHARD_COUNT`,
`MIDI_CHANNEL`, ...). With a validation directory it keeps numbered
checkpoints, evaluates each one, and writes `best.bin` and
`best-checkpoint.txt`. Outputs go to `data/dev/runs/<RUN_NAME>/`.
`sp-midi strip-checkpoint --input <run>/best.bin --output inference.bin` drops
the optimizer state from a femtoGPT checkpoint so it can go in the plugin.

## Live VST3/CLAP plugin

`plugin/sp-midi-vst3` embeds a femtoGPT checkpoint and generates notes on a
background thread, sending them to the host's MIDI output with sample-accurate
timing. The Model menu picks between two embedded checkpoints:
Transformer, a 64-dim, 4-layer femtoGPT model (`assets/model.bin`), and LSTM,
2 layers of 112 units trained on the Lakh sample drums
(`assets/lstm.safetensors`). Both use the event vocabulary. Switching restarts
the voices. candle transformer checkpoints can't be embedded, since the plugin
builds without candle.

`Transport Sync` is on by default. In VST3/CLAP hosts it follows the DAW's
tempo, play state and bar/beat position. Standalone, or in a host without
usable bar/beat info, it falls back to the free-running `Tempo` parameter.
Offline rendering needs no switch: a host that processes much faster than real
time, sends an unusually large buffer, or moves the sample position while
stopped is treated as rendering for that block, and so is a playing transport
whose clock is frozen or stepping. The plugin then asks the generator for the
ticks it needs, restarts the sample timeline at frame 0 while remembering the
stream tick where it began, and drains the event queue while waiting. Normal
playback never takes this path. Incoming NoteOns seed the next generated chunk
without throwing away notes already queued.

The editor has the CLOCK/ROUTING controls on the left, ENGINE on the right and
a status strip above. `MIDI Trigger` (on by default) lets a NoteOn seed the next
prompt, `MIDI Thru` (off) passes input through, and `Self Feedback` is on.
`Input Channel` (default 1) filters trigger and thru notes, and `Output
Channel` (default 1) routes both generated and thru notes. `Voice Stack`
(default 2, up to 4) runs independent lines on consecutive channels from
`Output Channel`, wrapping at 16. Only the first line is seeded by a host
NoteOn, and each extra voice adds a model's worth of work.

The engine controls are `Temperature` (default 0.9), `Top K` (40), `Top P`
(0.92), `Repetition Penalty` (1.08), note velocity, `Density` (default 0),
chunk size, lookahead, an incoming velocity gate, and the seed. `Density` at 0
plays the model's own density. Higher values cap note and rest lengths while
sampling (half a bar at 0.25 down to a 16th at 1), so the model plays more
often and still picks every pitch and drum. The status strip shows the clock
and play state, queued versus sent or refused notes, triggers, voice count,
stream and the last note. Its counters run for the life of the plugin
instance, so render figures survive activation cycles.

```sh
scripts/build-plugin.sh                 # build the .so and the standalone
INSTALL=1 scripts/build-plugin.sh       # also install to ~/.vst3
plugin/sp-midi-vst3/target/release/sp-midi-vst3 --backend dummy
```

The plugin needs the local `nice-plug` and `nice-plug-egui` checkouts at
`~/github/nice-plug`; Rust 1.100.1 satisfies nice-plug's MSRV and the
JACK/ALSA libraries are needed for the standalone. JACK with `jack_midi_dump`
was enough to check note_on/note_off output in free-running mode, no DAW
needed. See [docs/runtime.md](docs/runtime.md) for the design and the RTP-MIDI
server plan.
