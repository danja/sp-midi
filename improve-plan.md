# Improvement plan: sp-midi model for MIDI

Goal: better grooves and phrases from a model small enough to run in a plugin,
reached through small, separately testable modules rather than one rewrite.

## Where we started (9 December 2026)

[docs/model.md](docs/model.md) describes the models as they are now.

- femtoGPT (vendored): pre-norm transformer, fixed sinusoidal positions, causal
  attention, GELU MLP, AdamW, CPU-only.
- Inference reruns the full window for every new token (no KV cache) and shifts
  the window once it is full.
- Context is 64 tokens. In the v3 event format a note costs 3-4 tokens, so the
  model sees about 16-21 notes. A plain 16th-hat rock bar is about 22 hits and
  70 tokens, so the drum model sees less than one bar.
- Beat position is implicit (a running sum of durations). The model never sees
  a bar line.
- Quality is judged only by cross-entropy loss.

## Principles

- **Pluggable tokenizers ("codecs").** A codec owns its vocabulary, encoding,
  decoding, grammar and streaming decoder. Training, generation, the plugin and
  metrics depend only on the codec interface.
- **Pluggable model core.** Training and inference go through one
  `SequenceModel` interface, so femtoGPT and a new core can run side by side and
  be compared on the same data before switching.
- **Self-describing artifacts.** Token directories carry `codec.json`, and
  checkpoints record their codec, so a mismatch fails loudly instead of training
  on the wrong symbols.
- **Measure musically.** Every change is judged by musical metrics against the
  reference data, not only by loss.
- **Keep the plugin building** at every step. Old APIs stay as thin wrappers
  until the plugin moves over.

## Phase 0: foundations

- [x] `src/codec/`: `Codec`, `Grammar` (stateful sampling mask) and
      `StreamDecoder` traits; `Vocab` helper; `CodecSpec` (serde-tagged) to
      build a codec from config.
- [x] `EventCodec`: the existing v3 format behind the trait (no behaviour change).
- [x] `ModelConfig.codec` (defaults to event v3, so existing checkpoints load);
      validation checks vocab size and version against the codec.
- [x] Sampler takes a grammar mask, not just the last token. `sample_next_token`
      and `token_allowed` stay as event-codec wrappers for the plugin.
- [x] `extract --codec`, with `codec.json` written next to tokens; `train`,
      `evaluate` and `generate` read the codec from it or from the checkpoint.
- [x] `sp-midi metrics`: notes per bar, share of onsets on a 16th grid,
      polyphony, bar self-similarity at lags 1 and 4, and the pitch or drum
      histogram. Run on reference tokens and on generated samples.

## Phase 1: metric codec (bar and position tokens)

- [x] Vocabulary: `Bar`, position on a configurable grid (default 12 per
      quarter = 8 ticks: 16ths, 16th triplets, 8th triplets), `N`, `V`, `D` as
      in v3. Two position styles: `flat` (`P0..P47`) and `beat_sub` (`B0..B3`
      when the beat changes, then `S0..S11`). Beat/sub is the default: flat
      failed on synthetic data (the model can't learn "next slot" over 48
      unrelated symbols).
- [x] Grammar: `<BOS> Bar (P (N V [D])+)* Bar ...`. Positions strictly increase
      within a bar and pitches strictly increase within a position, so
      duplicate hits and time reversal can't be sampled.
- [x] Drum mode: no `D` (fixed short hits).
- [x] `PitchMap` component: identity, or a GM drum → ~9 classes reduction
      (kick, snare, closed hat, open hat, low/mid/high tom, crash, ride), with a
      fixed playback note per class.
- [x] Meter: parse time-signature meta events. Start with 4/4 only: files with
      other meters are skipped and counted. Variable meters are a later item.
- [x] Compare event and metric codecs at an equal training budget on synthetic
      drums (`docs/codecs.md`). Beat/sub was 20% better per note at 600 steps,
      but event was 12% better at 2000 steps and generated more repetitive
      grooves. Event stays the default.
- [x] The same comparison on the Lakh sample (`docs/codecs.md`): event
      generates far more repetitive, groove-like output (lag-1 repetition 0.56
      vs 0.18). Metric stays experimental; event is the drum format.
- [x] Merge drum tracks of one song before encoding (`--merge-tracks`,
      `docs/model-core.md`): one-drum samples from the LSTM fell from 64% to
      20%, and density and repetition now match the data. Not yet tried with
      the metric codec.
- [x] Beat tracking: beat/sub models still skip beats at 2000 steps. Fixed
      with `beat_sub_dense` (now the default): `B` at every beat, consecutive,
      bars close after the last beat. Generated notes per bar went from 10.6 to
      17.8 (data 20.7) and polyphony matches the data. Event still has lower
      loss per note (2.18 vs 2.42), so the LMD comparison decides.
- [ ] Bar-position embedding in the new core (Phase 2), as an alternative to
      position tokens.
- [ ] Plugin: codec-generic generator; bar position synced to host transport.

## Phase 2: new model core (`src/nn/`)

Decision: build on **candle** (Hugging Face's Rust ML crate: CPU,
autograd, safetensors, maintained) rather than extending femtoGPT's
hand-written graph. Every new op in femtoGPT (rotary positions, multi-head
outputs, a KV cache) needs hand-written forward and backward code, while candle
supplies these. Fallback if candle is too heavy for the plugin: keep training in
candle and write a small inference-only forward pass with a KV cache by hand.

- [x] Model interface (`src/nn/`): `LanguageModel::next_logits` and
      `IncrementalModel::{reset, push}`; `generate` and `evaluate` load either
      core from the checkpoint config. Training stays per core: femtoGPT's loop
      versus `nn::candle::train`.
- [x] femtoGPT adapter (`Windowed<FemtoModel>`), same behaviour as before.
- [x] candle transformer behind `--features candle`: pre-norm, RoPE,
      weight-tied embeddings, GPT-2 init, KV cache (sliding window), the same
      `ModelConfig` shape. Own LayerNorm/softmax because candle_nn's fused
      kernels have no backward pass.
- [x] Parity run (`docs/model-core.md`): on the same data and budget, candle
      is 8× faster per step, 23% lower held-out loss, and 14× faster
      generation (1453 vs 100 tokens/s).
- [x] Checkpoints as safetensors plus the JSON config and a step file.
- [ ] Save AdamW moments so resumed runs continue exactly.
- [x] Parity on the Lakh sample: candle 23% lower loss at 2000 steps.
- [x] Context 128-256 with candle at equal tokens per step
      (`docs/model-core.md`): 128 ties with 64; 256 at batch 2 is unstable
      and drifts into long silences.
- [ ] Context 256 at batch 8 (4× tokens per step) or with a lower learning
      rate, to separate the context effect from gradient noise.
- [ ] More samples per comparison (8 × 896 tokens gives about ±0.05 noise on
      repetition), or several seeds per model.
- [x] Plugin: embed candle checkpoints and stream with the cache
      (`nn::transformer_cpu`, `nn::Refreshed`).
- [ ] Redo the context, capacity and phase comparisons' generated samples: they
      were made with the sliding-cache bug (`docs/model-core.md`).
- [x] Melodic models, and a Part menu in the plugin and the browser version.
- [x] Bigger transformers (128 dim, 6 layers) on merged drums and melodic
      parts: lower loss, similar output, 8 times the cost. Melodic LSTM with
      context 128: closer to the data at the same cost (`docs/model-core.md`).
- [x] LSTM core (`--core lstm`, `docs/model-core.md`): candle training through
      a shared `CandleTrainable` loop, plain-Rust inference (`LstmCpu`) with
      no candle. At 210k parameters it beats the transformer on held-out loss
      (1.264 against 1.290, two seeds each) and gets close to the data's
      density, at about 85 µs per token.
- [x] LSTM and transformers on 20,000 Lakh files (`docs/model-core.md`): LSTM
      1.000 held-out loss, 1.2M transformer 1.050, small transformer 1.129.
      The LSTM holds a groove but 39% of its samples are sparse loops.
- [x] `scripts/sample-stats.py`: medians per sample against reference data cut
      to the sample length, so density compares fairly.
- [ ] Running: LSTMs on merged drums from all of Lakh, 300,000 steps
      (`scripts/train-drums-full.sh`): the plugin's shape with two seeds,
      context 128, and 256 hidden units.
- [x] LSTM trained on merged drums (20,000 files) in the plugin and the
      browser version. `examples/plugin_eval.rs` measures models through the
      plugin's chunked loop.
- [ ] `train --steps` counts extra steps when resuming, so rerunning an
      interrupted command trains too long. Make it a total, or add a flag.
- [x] Plugin: embed an `LstmCpu` checkpoint (`from_bytes`, no candle)
      next to femtoGPT, with a Model menu to switch (`nn::embedded`). Not yet
      compiled against nice-plug.
- [x] Plugin LSTM: keep the state across chunks instead of re-feeding the
      prompt (Keep State, 2026-12-19).
- [x] Switch the default core once it matches or beats femtoGPT (2026-12-31).
      femtoGPT stays available as `--core femto`, not behind a feature flag.

## Phase 2b: periodic inductive bias (research needed)

Drums are strongly periodic (beat, bar, 2- and 4-bar phrases), but GELU
feed-forward layers have no periodic bias: off the data they extrapolate
roughly linearly. Try "transfer functions" (activations) and positions that
suit periodic data. The candle core makes each a contained change in
`src/nn/candle.rs`. Read the papers first; findings are mixed.

- [ ] **Literature pass.** Starting points:
  - Liu Ziyin et al., *Neural Networks Fail to Learn Periodic Functions and
    How to Fix It* (NeurIPS 2020, arXiv:2006.08195). Proposes Snake,
    `x + sin²(a·x)/a`: periodic, but monotonic like ReLU so it still trains
    well; `a` sets the frequency.
  - Belcák & Wattenhofer, *Periodic Extrapolative Generalisation in Neural
    Networks* (arXiv:2209.10280). Counter-evidence: Snake and sin activations
    failed their periodic *extrapolation* tests, with trainable frequencies
    too. Check whether their tasks resemble ours (we interpolate within a
    groove style more than we extrapolate).
  - Dong et al., *FAN: Fourier Analysis Networks* (arXiv:2410.02675) and
    *FANformer* (arXiv:2502.21309). Part of each layer's hidden units are
    `[cos(Wx), sin(Wx)]` next to the usual GELU branch; FANformer puts this
    into the attention projections and reports better learning efficiency
    than a standard transformer on language modelling.
  - Positional side: Music Transformer (Huang et al., ICLR 2019,
    arXiv:1809.04281) on relative attention for repetition and timing grids,
    and recent work on musically informed positional encodings for symbolic
    music (F-StrIPE, arXiv:2502.10491; Télécom Paris thesis 2026).
- [x] **Snake** (`--activation snake`): worse by 0.05 loss on the Lakh sample,
      no repetition gain. See `docs/model-core.md`.
- [x] **Phase features** (`--phase`, a simpler first step towards musical-time
      RoPE): -0.009 loss (within seed noise), slightly denser bars, no
      repetition gain. They exposed a rest-loop grammar gap, now fixed.
- [ ] **Activation swap**, MLP only, all else fixed (remaining variants):
  1. GELU (baseline)
  2. ~~Snake with a per-channel learnable `a`~~ (done, see above)
  3. A FAN-style MLP: a quarter of the hidden units are cos/sin, the rest
     GELU
  4. FANformer-style attention projections, if 3 helps
- [x] Bigger model on the sample (1.2M params): overfits (held-out loss 1.318
      vs 1.29), matches the data's density and polyphony but loses repetition.
- [x] Optional CUDA training for the candle cores (`--features cuda`,
      `train --device cuda`, `docs/training.md`).
- [x] Checked on the RTX 5070: CPU and GPU losses match; transformers train
      6-45 times faster, the LSTM only at batch 64 and up (`docs/training.md`).
- [x] Drum transformers on full Lakh on the card (`scripts/train-gpu-drums.sh`):
      11% lower loss, output closer to the data (`docs/model-core.md`).
- [x] Queries and keys never trained: candle's fused rope kernel has no
      backward pass. Fixed; the small drum transformer's loss on tokens
      129-512 goes from 0.818 to 0.640 (`docs/model-core.md`).
- [x] Time heads (`--time-heads`, rotary positions on song time): 0.640 to
      0.598, past the context-128 LSTM, and fewer stuck samples.
- [x] Contexts 256 and 512 for drums, 1.2M with time heads: loss on tokens
      129-512 0.569 to 0.332 and 0.320, style p8 AUC 0.89 to 0.96, but bars
      repeat more than in real parts (0.90 against 0.65).
- [ ] The same without time heads, and melodic at context 256
      (`RUNS=` in `scripts/train-gpu-attention.sh`).
- [ ] Sampling for the long-context drum models, to bring bar repetition
      back towards the data's.
- [x] Plugin: keep the model state across chunks (Keep State, off by
      default; `nn::embedded::Carry`), so a long context doesn't cost a full
      replay for every 64 tokens. Same output within noise except the drum
      LSTM, which repeats less (`docs/model-core.md`).
- [ ] Use the card further: longer contexts, a learning rate tuned for batch
      64, and a full Lakh melodic corpus.
- [x] Drum LSTMs (112 units) on full Lakh: 12% lower loss on music not in
      training, more repetitive output (`docs/model-core.md`).
- [ ] Remove copies of the same song before splitting: 35% of the full Lakh
      held-out drum streams are also in training.
- [ ] Dropout in the candle core (config field exists, currently ignored),
      then the big model again.
- [ ] Re-test phase features and Snake on full Lakh with a bigger model:
      at this data size the model's uncertainty, not periodic bias, limits
      density and repetition.
- [ ] **Musical-time RoPE**: rotate by the decoded tick (the codec's stream
      decoder already tracks it) instead of the token index, with some
      frequencies fixed at the beat and bar periods. A hit four beats back
      would then sit at a fixed phase whatever the token count in between.
      Directly targets bar repetition.
- [ ] **Protocol**: Lakh sample, event format, best context from the context
      run, 10k steps, 3 seeds each (the differences may be small). Report
      held-out loss per note, bar repetition at lags 1/4 against the data, and
      grid share, with sampling fixed at penalty 1.0 and temperature 0.8.
      Keep a change only if repetition improves without losing loss.

## Phase 3: compound tokens

- [ ] One model step per note: the embedding is the sum of field embeddings
      (type, position, pitch, velocity, duration).
- [ ] Output heads per field, with sampling in field order and the grammar
      applied per field.
- [ ] Expect about 3× the musical context for the same compute. Re-check the
      metrics.

## Phase 4: training and data

- [ ] Drum sampling defaults: repetition penalty 1.0, temperature 0.8 (doubles
      bar repetition on Lakh drums vs the 1.08 / 0.95 defaults).
- [ ] Augmentation: transposition for melodic data; for drums, velocity and
      tempo jitter and kit-piece swaps (ride ↔ closed hat, tom permutations).
- [ ] Conditioning prefix tokens: busyness bucket, fill or groove, style
      cluster, computed from each training track.
- [ ] Longer contexts (128-256) once the cache exists.
- [ ] Track metrics during training alongside validation loss.

## Phase 4b: piano from MAESTRO (`docs/piano.md`)

- [x] `performance` codec: time shifts, overlapping notes, 32 velocities.
- [x] `extract --sustain` and `--variants`, `scripts/prepare-maestro.sh`.
- [x] Train a transformer and an LSTM (`scripts/train-maestro.sh`, needs the GPU).
- [ ] The same transformer started from Lakh melodic parts in this format.
- [x] Plugin and `session.rs` through the `Codec` interface, then a Piano part.
- [x] Piano checkpoints in the repo as `piano-*`, CC BY-NC-SA 4.0 (README).

## Phase 4c: accompaniment (`docs/accompany.md`)

- [x] `src/parts/`: roles, input modes (live, loop), the `Accompanist` interface.
- [x] Accompanist by rules on the melodic LSTM, as a baseline.
- [x] Lakh songs with bass, chords and melody, and the `frames` codec.
- [x] Trained model (`scripts/train-parts.sh`). The right input lowers the loss by
      1-2% live and 6-13% in a loop, but it plays worse than the rules. Left out.
- [x] In the plugin by rules, live and loop.
- [ ] Try it in Reaper and listen.
- [ ] Why the trained model goes quiet (39-52% empty bars live).
- [ ] Drums as a fourth role.

## Phase 5: plugin

- [ ] Fix the Reaper crash (open: needs the panic log; editor `unwrap` on
      reopen is a suspect).
- [ ] Generator uses the codec and core interfaces; KV-cache streaming.
- [x] Density infill replaced (`docs/infill.md`): Euclidean fills on the
      line's own grid, passing tones in its own pitch set, drum ghosts on
      channel 10, one infill per voice. The plugin code is updated but not
      compiled here (needs nice-plug).
- [x] Density moved into sampling (`docs/density.md`): a length cap
      (recommended, now the plugin's Density) and a logit tilt, measured
      against the rule-based infill. The cap gives a smooth knob that keeps
      the model's style; infill stays in the library.
- [ ] Density conditioning tokens at training time (Phase 4), then compare
      with the cap.
- [ ] Drum mode UI: class → note mapping, busyness and fill knobs.
- [x] CI builds for Linux, Windows and macOS (`.github/workflows/plugin.yml`,
      `scripts/bundle-plugin.sh`), with nice-plug from crates.io. Windows and
      macOS not yet tried in a DAW.
- [x] Browser version (`wasm/`, `web/`): both plugin models in WebAssembly,
      synthesized kit, Web MIDI out, MIDI download, Pages from main.
- [ ] Plugin worker to use `session::Voice` instead of its own loop.
- [x] Follow Input (`docs/style.md`, `src/follow.rs`): the last bars played
      in become the prompt, kept in front of each chunk. Measured with
      `examples/style_eval.rs`: the one-note trigger follows the input's style
      at AUC 0.59-0.63, real input bars at 0.79-0.92. Not yet tried in a DAW.

## Order of work

1. Phase 0, then the Phase 1 codec, extraction and metrics (started on branch
   `drums-vocab-v3`).
2. Synthetic comparison, then an LMD drum run on Danny's PC.
3. Phase 2 core with a parity run.
4. Compound tokens and conditioning.
5. Plugin migration.

## Progress log

- 2026-12-09: plan written. Phase 0 done: codec interface, event codec,
  `codec.json`, grammar-mask sampler, `metrics` command. Phase 1: metric codec
  (flat and beat/sub positions, GM kit classes, 4/4 filter),
  `CODEC=metric` in `prepare-drums.sh`, `scripts/compare-codecs.sh`.
  Synthetic comparison in `docs/codecs.md`: metric beat/sub leads early,
  event leads at 2000 steps.
- 2026-12-09 (later): dense beats for the metric codec. Fixes beat skipping in
  generation; event still has the lower loss per note.
- 2026-12-09 (later): Phase 2 core. Model interface plus a candle transformer;
  synthetic parity run: 8× faster training, 23% lower loss, 14× faster
  generation than femtoGPT.
- 2026-12-09 (afternoon): Lakh sample runs. candle keeps its 23% loss lead;
  event beats metric on real drums; the repetition penalty was suppressing
  grooves.
- 2026-12-09 (evening): context runs. 128 = 64 within noise, 256 unstable at
  batch 2. Event grammar now restricts `<BOS>`/`<EOS>` to stream boundaries.
  Phase 2b (periodic activations, musical-time RoPE) added to the plan.
- 2026-12-09 (night): Snake and phase features tested; neither is a clear
  win at this scale. The event grammar now requires consecutive rests to
  shrink, which fixed one-bar-rest loops. Robust metrics: density per active
  bar and empty-bar share.
- 2026-12-09 (late): new density infill (Euclidean, grid phase, empirical
  pitch set, drum ghosts by role) replaces the pentatonic filler. 1.2M-param
  model overfits the Lakh sample.
- 2026-12-10: LSTM core. Same size as the transformer, lower held-out loss in
  both seeds, near-data density, 8 times faster per token than the cached
  transformer and 100 times faster than femtoGPT. Inference is plain Rust, so
  it fits the plugin without candle.
- 2026-12-10 (afternoon): plugin Model menu (Transformer or LSTM), both
  through `nn::embedded::EmbeddedModel`. Library tests pass; the plugin is
  uncompiled here.
- 2026-12-10 (evening): nice-plug from crates.io, so the plugin builds and
  its tests run in the cloud. CI bundles for three platforms; a browser
  version on wasm with a shared `session::Voice`.
- 2026-12-11: new PC. Training on 20,000 Lakh files, two seeds each: the LSTM
  has the lowest held-out loss, and the 1.2M transformer stops overfitting.
  All models play sparser than the data. Validation can now be split by song;
  37% of the old split's validation streams had a sibling track in training.
  `compare-codecs.sh` no longer breaks in locales with a decimal comma.
- 2026-12-11 (later): drum tracks merged per song. The LSTM retrained on them
  has the data's bar repetition (0.67) and close to its density (12.0 against
  13.5 notes per active bar), with the same held-out loss as before.
- 2026-12-11 (afternoon): the plugin is called Stochastic Parrot (vendor
  danja) and embeds the LSTM trained on 20,000 merged files. Full Lakh gives
  111,705 merged drum streams with 185M notes. Training holds tokens as `u16`
  and skips song time when unused, so 642M tokens take 1.3 GB.
- 2026-12-11 (later still): four models in the plugin and browser, drums and
  melodic, transformer and LSTM. Found that the transformer's cache degraded
  past 64 tokens; with that fixed the drum transformer's bar repetition went
  from 0.06 to 0.41 at the plugin's defaults, level with the LSTM.
- 2026-12-11 (evening): optional GPU training through candle's CUDA backend,
  written but not yet run on a card, since the CUDA toolkit isn't installed.
- 2026-12-11 (evening): the first full Lakh drum LSTMs beat the plugin's by 12%
  on held-out music that isn't in training, but repeat more. Found that 35% of
  the full Lakh validation streams are exact copies of training streams.
- 2026-12-11 (later that evening): the 20,000-file runs finished. A melodic
  LSTM with context 128 is the best candidate to replace the plugin's.
- 2026-12-12: the last full Lakh drum LSTMs (context 128, 256 units) predict
  best of all, but repeat more than the data and use fewer drums.
- 2026-12-12: the plugin and browser version use the full Lakh drum LSTM.
- 2026-12-12 (morning): GPU training checked on the RTX 5070 with CUDA 13.4.
  The 1.2M transformer trains 12 times faster at batch 8 and 45 times at 256.
- 2026-12-12: drum transformers trained on full Lakh on the GPU in 8 and 18
  minutes. The plugin-sized one has 11% lower loss than the one in the plugin.
- 2026-12-12: both drum models in the plugin and browser version are now
  trained on full Lakh.
- 2026-12-12: Density goes below 0 to play sparser, by a floor on note and
  rest lengths (`docs/density.md`). A How it works page joins the browser
  version (`web/about.html`).
- 2026-12-12: the plugin plays the model's velocities, scaled by Velocity
  (default now 1); Model Velocity off restores fixed velocities.
- 2026-12-12: plugin crash hunt. A second activation without a deactivation
  started a second generator thread writing to the single-writer note ring,
  and dropping the plugin never stopped its thread. Both fixed, and the audio
  thread now skips out-of-range events. The editor has three columns.
- 2026-12-15: Reaper crashed when a send was connected to the plugin. A small
  VST3 test host reproduced a hang (the audio thread waited forever for the
  generator after a position jump) and aborts in nice-plug when the host sends
  more, fewer or missing channels. Both fixed. The slowest call in bursts is
  25 ms, and 54 ms on one core shared with seven busy loops. Not yet
  confirmed in Reaper.
- 2026-12-17: a trn: profile for the plugin (plugin/sp-midi-vst3/profile.ttl, the
  downspout pattern), README.agents.md, and the profile served on the GitHub page.
  A test keeps its parameter list the same as the plugin's.
- 2026-12-18: style following measured (examples/style_eval.rs, docs/style.md).
  One input bar lifts the AUC from about 0.62 (one-note trigger) to 0.79-0.90;
  anchoring the input helps the LSTMs over 16 bars; penalty 1.0 helps every
  model. Follow Input added to the plugin, off by default, with a host-test
  scenario.
- 2026-12-18: stacked voices no longer drift apart. A voice that ran bars ahead
  held back the other voice's notes in the ring; the worker now waits for the
  slowest voice. The host render scenario sends 842 events against 405.
- 2026-12-18: nice-plug's VST3 process no longer panics when the host
  activates the plugin on another thread at the same time (vendor patch). The
  race host scenario aborted 4 runs in 20 before, 0 in 40 after.
- 2026-12-19: candle transformers' queries and keys had never trained (fused
  rope kernel without a backward pass). Fixed, and `--time-heads` added.
  Small drum transformer on full Lakh: loss on tokens 129-512 0.818 to 0.640,
  0.598 with time heads; style AUC (p1, penalty 1.0) 0.848 to 0.888.
- 2026-12-19: Keep State: each voice can carry its model state between chunks
  instead of replaying the context. 35% less generation time at context 64,
  same output within noise except the drum LSTM (bar repetition 0.71 to 0.59).
- 2026-12-19: longer context for drums (1.2M, time heads): loss on tokens
  129-512 0.569 at context 64, 0.332 at 256, 0.320 at 512; style p8 AUC 0.89
  to 0.96; bar repetition 0.90 against 0.65 in the data. With Keep State a
  context 512 chunk takes 63 ms instead of 390 ms. 1.2M melodic with time
  heads 0.909 against 0.973 for the small one.
- 2026-12-19: plugin and browser now use the 1.2M drum transformer with time
  heads at context 256 and the 1.2M melodic one with time heads (melodic
  notes per active bar 11.8 to 8.2, data 7.3). LSTMs unchanged.
- 2026-12-19: Keep State on by default; the browser always keeps state and
  fetches models from `web/models/` on demand instead of embedding all four
  (wasm 4.1 MB to 0.8 MB). Both transformers play in headless Chromium at 72
  times real time or more.
- 2026-12-29: MAESTRO prepared for a piano part, with a `performance` codec. In
  the event format 0.87 notes sound at once on its validation files, in the new
  one 4.74, against 4.97 in the source with the pedal. No model trained yet.
- 2026-12-29 (later): piano transformer and LSTM trained for 60,000 steps, test
  loss 2.013 and 2.264 a token, and a Piano part in the plugin. The transformer
  fell silent for minutes (60% empty bars in long samples), so live sampling now
  allows three time shifts in a row (2%). Piano wants Repetition Penalty 1.0.
- 2026-12-29 (evening): Piano on the browser page, both models, checked in
  headless Chromium at 25 times real time or more. Notes handed over just before
  Stop or a part change no longer hang in the saved MIDI or on a MIDI port.
- 2026-12-30: Accompany in the plugin, live and loop, by rules on the melodic models
  (fit 0.42-0.57 live and 0.46-0.62 in a loop, another song's parts 0.24-0.32). A
  transformer trained on 19,400 Lakh songs hears the input but fits less well
  (0.30-0.35 and 0.40-0.45) and falls silent, so its weights are left out.
- 2026-12-31: `sp-midi train` and `train-dev.sh` make a candle transformer by
  default. Existing femtoGPT checkpoints resume as before. `--keep-checkpoints` keeps
  numbered copies for the candle cores, so `train-dev.sh` can still pick the best one.
- 2026-12-31 (later): the plugin's melodic LSTM is now the context 128 one, same size
  and speed: polyphony 2.33 to 1.99 (data 1.34), and Accompany's live chords 14.6-15.4 to
  10.9-11.7 notes a bar (real 10.8) with fit within 0.01.
