# Improvement plan: sp-midi model for MIDI

Goal: better grooves and phrases from a model small enough to run in a plugin,
reached through small, separately testable modules rather than one rewrite.

## Where we are (December 2026)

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
- [ ] Merge drum tracks of one song before encoding: Lakh often splits the
      kit (snare-only tracks), which the metric model latched onto.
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
- [ ] Context 128-256 with candle: 64 tokens is about one bar of Lakh drums,
      too little to learn bar repetition.
- [ ] Plugin: embed a candle checkpoint and stream with the cache.
- [ ] Switch the default core once it matches or beats femtoGPT; keep femtoGPT
      behind a feature flag for one release.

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

## Phase 5: plugin

- [ ] Fix the Reaper crash (open: needs the panic log; editor `unwrap` on
      reopen is a suspect).
- [ ] Generator uses the codec and core interfaces; KV-cache streaming.
- [ ] Drum mode UI: class → note mapping, busyness and fill knobs, density off.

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
  grooves. Next: longer context.
