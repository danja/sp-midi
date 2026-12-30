# AGENTS.md

Notes for AI assistants working on sp-midi. Read this first, then
`improve-plan.md` for what's in progress and `docs/index.md` for the design
docs.

## What this is

sp-midi ("Stochastic Parrot for MIDI") trains small transformers on MIDI from
the [Lakh MIDI Dataset](https://colinraffel.com/projects/lmd/#get) and plays
them live in a VST3/CLAP plugin. Right now the work is mostly on drums: a
drum-only corpus, token formats that suit rhythm, a faster model core, and
controls that make the model play denser or sparser. It's a research
playground as much as a product, so most changes are experiments that get
measured and written up.

The owner is Danny Ayers. He often works from his phone, with a cloud session
doing the building and short training runs, and his PC doing full-data
training and plugin testing in Reaper.

## Build everything as swappable modules

This is the main rule. Everything should be built in a very modular form, so
that an idea can be tried, measured against what's there, and kept or dropped
without untangling it from the rest.

In practice:

- A new approach goes in its own module behind an existing interface, or a
  new small interface. Look at how these are done before adding another:
  `src/codec/` (token formats behind the `Codec`, `Grammar` and
  `StreamDecoder` traits), `src/nn/` (model cores behind `LanguageModel` and
  `IncrementalModel`), `src/density.rs` (sampling-time shaping) and
  `src/infill.rs` (post-hoc infill). A new candle model implements
  `CandleTrainable` and gets the training loop for free.
- Choices that change what a model or token file means get recorded with the
  artifact: `codec.json` next to token directories, `codec`, `core`,
  `activation` and `phase_features` in a checkpoint's `.json`. Loading code
  reads them and refuses mismatches. Old files without a field must still load
  with the previous behaviour, via a `serde(default)`.
- New options are opt-in flags with the old behaviour as default, until
  results say otherwise. Don't delete the previous approach when adding a new
  one: keep it selectable so it can be compared.
- Heavy dependencies go behind a cargo feature. `candle` is a default feature
  for the CLI; the plugin depends on sp-midi with `default-features = false`.
- The plugin and the CLI share code in the library. Put logic in `src/` where
  it can be tested, and keep the plugin side to thin calls.

## Measure, then write it up

An experiment isn't finished until it's measured and recorded.

- Training loss alone isn't enough. Use held-out loss (`sp-midi evaluate`),
  and for anything about musical output, `sp-midi metrics` (notes per active
  bar, empty bars, 16th-grid share, polyphony, bar repetition at lags 1 and 4)
  on generated samples next to the reference data.
- `scripts/compare-codecs.sh VAL_DIR,CHECKPOINT ...` runs both for several
  models. Use `SAMPLES=16 TEMPERATURE=0.8 REPETITION_PENALTY=1.0` for drums.
  Loss per token isn't comparable across token formats; use loss per note.
- Single generated samples vary a lot. Use 16 or more, and two seeds per
  variant when the difference is small. The gap between seeds is the noise
  floor; say so when a result is inside it.
- Write results into the relevant `docs/*.md` with the table and the honest
  reading, including what didn't work. Tick the box in `improve-plan.md` and
  add a line to its progress log.
- Experiment harnesses live in `examples/` (`infill_eval.rs`,
  `density_eval.rs`, `style_eval.rs`) so they can be rerun.

## Writing docs

All prose (docs, README, commit messages, plan notes) follows
[docs/danify.md](docs/danify.md), at least level 1. The short version: no em
dashes, plain technical English, prose instead of bullet lists with bold
lead-ins, few headings, real commands, paths and numbers, no hype words, and
nothing invented. Keep lists for things that really are lists, like steps
to run. Use level 2 (Danny's own voice) only when asked.

This covers code comments and user-facing strings too (plugin UI text, CLI
help). Number ranges use a plain hyphen (`1-16`), not an en dash. Danny
doesn't use em dashes, so text with them in is someone else's and should be
fixed when you touch it.

## Layout

```
src/
  main.rs          CLI (clap): inventory, extract, validate, train, evaluate, generate, metrics, ...
  midi.rs          MIDI parsing (midly), channel filter, time signatures, MIDI writing
  tokens.rs        event-format (vocab v3) encoder/decoder and constants
  codec/           token formats: event (v3), metric (bar/beat/slot) and performance (free timing,
                   overlapping notes, docs/piano.md) and frames (given and made-up parts), Vocab, Grammar
  parts/           accompaniment (docs/accompany.md): roles, labelling and data, input modes (mode.rs),
                   accompanists behind one trait (harmony.rs by rules, model.rs trained), Band;
                   the plugin side is src/accompany.rs there
  augment.rs       transposed and stretched copies at extraction (--variants)
  runtime.rs       shared with the plugin: grammar mask, sampler, streaming decoder
  session.rs       one generated part chunk by chunk on a tick timeline (used by wasm/)
  play.rs          what live playing needs from a token format: sampler, decoder, prompts
                   (plugin and session.rs)
  nn/              model cores: femto.rs (vendored femtoGPT), candle.rs (RoPE, KV cache),
                   lstm.rs (training), lstm_cpu.rs and transformer_cpu.rs (plain-Rust
                   inference of the LSTM and the candle transformer, no candle),
                   candle_train.rs (training loop shared by the candle cores),
                   device.rs (CPU or CUDA for training),
                   embedded.rs (the cores the plugin can embed, loaded from bytes),
                   time_rope.rs (rotary positions on song time, --time-heads)
  model.rs         ModelConfig (+ codec/core/activation/phase), femtoGPT checkpoints
  train.rs         femtoGPT training, dataset loading, LR schedule, evaluation
  generate.rs      CLI generation (any core, density shaping)
  density.rs       sampling-time density: length cap and logit tilt
  follow.rs        Follow Input: notes played in, turned into a prompt (docs/style.md)
  infill.rs        rule-based infill (Euclidean fills), library only
  metrics.rs       musical metrics
  extract.rs, manifest.rs   corpus preparation and splits
plugin/sp-midi-vst3/   the VST3/CLAP plugin (nice-plug), embeds six checkpoints from assets/;
                       profile.ttl describes it for other tools, see README.agents.md
                       (drums, melodic and piano, transformer and LSTM), picked by Part and Model
wasm/                  wasm-bindgen wrapper (Generator) for the browser, own Cargo.lock
web/                   the browser page: worker.js fetches models/ and runs them, app.js schedules, drums.js and
                       synth.js make the sounds
.github/workflows/     plugin.yml (tests, Linux/Windows/macOS bundles, releases on v* tags),
                       web.yml (wasm build, Pages from main)
vendor/femto-gpt/      minimal femtoGPT fork
vendor/nice-plug/      nice-plug 0.4.2 with three fixes, see SP-MIDI-PATCHES.md there
scripts/               prepare-full.sh, prepare-drums.sh, train-dev.sh, compare-codecs.sh, sample-stats.py,
                       build-plugin.sh, bundle-plugin.sh, install-models.sh, train-drums-full.sh,
                       train-melodic.sh, train-transformers.sh, gpu-benchmark.sh,
                       train-gpu-drums.sh, train-gpu-attention.sh, build-web.sh,
                       train-parts.sh, prepare-maestro.sh, train-maestro.sh (piano; weights are CC BY-NC-SA 4.0, name them piano-*)
examples/              experiment harnesses
docs/                  design notes and experiment write-ups
improve-plan.md        the phased plan with checkboxes and a progress log
commands.md            what Danny should run next on his PC
```

`data/` is gitignored and holds corpora, tokens and runs. Never commit it.
`data-preserve/sample-midi.zip` is a 405-file Lakh sample that is committed on
purpose, for sessions that can't download Lakh.

## Building and testing

```sh
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release            # CLI, including the candle core
cargo test --release             # all unit tests; run before every commit
cargo build --release --no-default-features   # the build the plugin uses
cargo test --release --features cuda --target-dir target/cuda   # needs an NVIDIA card, docs/training.md
cargo fmt -p sp-midi             # format the crate, not vendor/
```

The plugin uses the patched nice-plug in `vendor/`, so it builds anywhere with the
Linux packages listed in `.github/workflows/plugin.yml`:
`cargo test --release --manifest-path plugin/sp-midi-vst3/Cargo.toml`, then
`scripts/bundle-plugin.sh` for bundles. `scripts/host-test.sh` runs
the built plugin in a small VST3 host (`examples/vst3_host/`) that does what
Reaper does when routing changes; run it after touching `process` or
`activate`. Nobody can try it in a DAW from a cloud session, so say so when
plugin behaviour changes.

The wasm crate tests natively (`cargo test --release --manifest-path
wasm/Cargo.toml`). Building it for the browser needs the
`wasm32-unknown-unknown` target, which a cloud session may not be able to
download; the Web workflow builds it on every push, so check that run.

Data for quick experiments: unzip `data-preserve/sample-midi.zip` into
`data/lmd-sample/`, then `sp-midi extract --channels drums` and
`split-validation`. On 2 cores a 10,000-step candle run of the default shape
(64 dim, 4 layers, 4 heads) takes about 12 minutes; femtoGPT is about 8 times
slower.

## Things that have bitten before

- candle_nn's `LayerNorm` and `softmax_last_dim` use fused kernels with no
  backward pass. They silently stop gradients. `src/nn/candle.rs` uses its own
  versions, and a test checks every parameter trains.
- Scripts run a plain `cargo build --release`. Anything a run needs must be in
  the default build, or the script's build replaces your binary.
- Grammar gaps show up as degenerate samples (`<BOS> <BOS> ...`, endless
  one-bar rests). When samples look odd, check what the grammar allows and
  whether the encoder can ever write that sequence.
- candle_nn's `rotary_emb::rope` has no backward pass either, so until
  2026-12-19 no transformer's queries or keys trained. Check any fused candle
  op with `every_part_of_attention_gets_a_gradient` in mind: a parameter
  that still has its starting spread after training is a sign.
- The default repetition penalty (1.08) suppresses the repetition grooves
  need. Use 1.0 for drums.
- The plugin checkpoints in `plugin/sp-midi-vst3/assets/` must match the
  vocabulary; tests in `src/runtime.rs` and `src/nn/embedded.rs` load them.
- A transformer whose key-value cache slides past the training context gets much
  worse, and windowed held-out loss doesn't show it. Wrap it in
  `nn::Refreshed`, and check long streams with `examples/window_eval.rs`.
- `sp-midi train --steps` counts steps from the checkpoint on. To resume a run,
  use the `train-*.sh` scripts, which work out what is left.
- The plugin's note ring has one writer, the generator thread, and one reader,
  the audio thread. A host can activate the plugin twice without deactivating,
  or drop it while active, so `SpMidiVst3::stop_worker` runs in `activate`,
  `deactivate` and `Drop`. Before that, a second activation left two workers
  writing to the ring.
- `process` in the plugin must never wait without a limit. Reaper computes
  playback ahead in bursts, which looks like an offline render, and the wait
  for the generator could last forever if the stream restarted during it.
- Stacked voices generate the same number of tokens per chunk, which can be
  bars apart in time. The note ring is read in order, so a voice far ahead
  used to hold back the others' notes and they came out late in clumps. The
  worker now only generates voices behind the target and holds events past
  the slowest voice until every voice has reached them.
- nice-plug's VST3 `process` panicked ("already mutably borrowed") when the
  host called `setActive` on another thread at the same moment, which aborts
  the host. The race host scenario hit it about one run in five; it can pass
  several times in a row, so run it more than once after touching the wrapper.
- The piano transformer can repeat its longest time shift for minutes. `play.rs`
  stops at three in a row; `sp-midi generate` doesn't. Look at empty bars in
  4,096-token samples, since 896 tokens can hide it.
- A new or renamed plugin parameter needs a `trn:parameter` entry in
  `plugin/sp-midi-vst3/profile.ttl`; `profile_lists_every_parameter` fails
  until it has one.
- awk and printf follow the locale. Danny's PC uses a decimal comma, so scripts
  that do sums need `export LC_ALL=C`.

## Git

Work on a branch (currently `drums-vocab-v3`, PR #1 on `danja/sp-midi`).
Commit messages follow danify level 1 too: a short subject, then what changed
and why, with the numbers if it was an experiment. Push when a piece of work is
tested and documented.
