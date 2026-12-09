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

- [ ] `src/codec/`: `Codec`, `Grammar` (stateful sampling mask) and
      `StreamDecoder` traits; `Vocab` helper; `CodecSpec` (serde-tagged) to
      build a codec from config.
- [ ] `EventCodec`: the existing v3 format behind the trait (no behaviour change).
- [ ] `ModelConfig.codec` (defaults to event v3, so existing checkpoints load);
      validation checks vocab size and version against the codec.
- [ ] Sampler takes a grammar mask, not just the last token. `sample_next_token`
      and `token_allowed` stay as event-codec wrappers for the plugin.
- [ ] `extract --codec`, with `codec.json` written next to tokens; `train`,
      `evaluate` and `generate` read the codec from it or from the checkpoint.
- [ ] `sp-midi metrics`: notes per bar, share of onsets on a 16th grid,
      polyphony, bar self-similarity at lags 1 and 4, and the pitch or drum
      histogram. Run on reference tokens and on generated samples.

## Phase 1: metric codec (bar and position tokens)

- [ ] Vocabulary: `Bar`, `P0..P{n-1}` (position in bar on a configurable grid,
      default 12 per quarter = 8 ticks: 16ths, 16th triplets, 8th triplets),
      `N`, `V`, `D` as in v3.
- [ ] Grammar: `<BOS> Bar (P (N V [D])+)* Bar ...`. Positions strictly increase
      within a bar and pitches strictly increase within a position, so
      duplicate hits and time reversal can't be sampled.
- [ ] Drum mode: no `D` (fixed short hits).
- [ ] `PitchMap` component: identity, or a GM drum → ~9 classes reduction
      (kick, snare, closed hat, open hat, low/mid/high tom, crash, ride), with a
      fixed playback note per class.
- [ ] Meter: parse time-signature meta events. Start with 4/4 only: files with
      other meters are skipped and counted. Variable meters are a later item.
- [ ] Compare event and metric codecs at an equal training budget on synthetic
      drums, then on LMD drums.
- [ ] Plugin: codec-generic generator; bar position synced to host transport.

## Phase 2: new model core (`src/nn/`)

Decision: build on **candle** (Hugging Face's Rust ML crate: CPU,
autograd, safetensors, maintained) rather than extending femtoGPT's
hand-written graph. Every new op in femtoGPT (rotary positions, multi-head
outputs, a KV cache) needs hand-written forward and backward code, while candle
supplies these. Fallback if candle is too heavy for the plugin: keep training in
candle and write a small inference-only forward pass with a KV cache by hand.

- [ ] `SequenceModel` trait: `logits(&tokens)`, `train_step(batch, lr)`, `save`,
      `load`, and an incremental `step(token) -> logits` with a cache.
- [ ] femtoGPT adapter implementing the trait (current behaviour).
- [ ] candle transformer: pre-norm, RoPE, weight-tied embeddings, KV cache, the
      same hyperparameters as `ModelConfig`.
- [ ] Parity run: the same data and budget on both cores; compare loss,
      metrics, train steps per second and plugin tokens per second.
- [ ] Checkpoints as safetensors plus the JSON config. Drop the bincode
      optimizer blob from inference assets.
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

- 2026-12-09: plan written; Phase 0 and Phase 1 started.
