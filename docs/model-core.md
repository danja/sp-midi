# Model cores

`src/nn/` puts model implementations behind one interface:

```rust
pub trait LanguageModel {
    fn config(&self) -> &ModelConfig;
    fn next_logits(&mut self, tokens: &[usize]) -> Result<Vec<f32>>;
}
pub trait IncrementalModel: LanguageModel {   // token-by-token, for streaming
    fn reset(&mut self);
    fn push(&mut self, token: usize) -> Result<Vec<f32>>;
}
```

`generate` and `evaluate` load either core from the checkpoint's config
(`"core": "femto" | "candle"`). `Windowed<M>` turns any `LanguageModel` into an
`IncrementalModel` by recomputing the last window. That's how femtoGPT runs.

## femto (default)

The vendored femtoGPT: fixed sinusoidal positions, `.bin` checkpoints. No
cache, so every token recomputes the whole window.

## candle (`--features candle`)

`src/nn/candle.rs`, on Hugging Face's candle crate:

- Pre-norm transformer blocks with rotary positions (RoPE), GELU MLP,
  weight-tied input/output embeddings, GPT-2 initialisation.
- A key-value cache: each new token costs one position. Past the context the
  cache keeps the last `num_tokens` keys (sliding-window attention: deeper
  layers still carry some information from older tokens).
- The same `ModelConfig` shape as femtoGPT (context, embedding, layers, heads,
  head size), the same random-window batches and the same LR schedule, so runs
  compare directly.
- Checkpoints: `model.safetensors`, `model.json` (config, `"core": "candle"`),
  `model.train.json` (step). Resuming restores weights and step; AdamW moments
  restart.

```sh
cargo build --release --features candle
target/release/sp-midi train --core candle --tokens-dir data/drums/train-tokens \
  --checkpoint data/drums/candle/model.safetensors --steps 15000
```

Two candle pitfalls this code avoids (see comments): candle_nn's `LayerNorm`
and `softmax_last_dim` use fused kernels without a backward pass, which
silently stopped every gradient except the embeddings'. LayerNorm and softmax
are written from plain tensor ops here. The tests check that every parameter
trains.

## Parity run (synthetic drums, event format)

Same data, the same 64-token × 64-dim × 4-layer × 4-head shape, batch 8,
2000 steps, the same schedule.

| core | ms/step | held-out loss/token | loss/note | gen notes/bar | polyphony | repeat lag 1 | generation |
|---|---|---|---|---|---|---|---|
| femtoGPT | ~460 | 0.644 | 2.17 | 14.0 | 1.60 | 0.49 | 100 tokens/s |
| candle | **~57** | **0.498** | **1.68** | **19.8** | 1.44 | 0.51 | **1453 tokens/s** |
| data | | | | 20.7 | 1.59 | 0.92 | |

candle trains 8× faster per step, reaches 23% lower held-out loss at the same
step count, and generates 14× faster thanks to the cache.

## Lakh sample (405 files, event format)

`data-preserve/sample-midi.zip`: 541 drum tracks (32+ hits), 4.4M training
tokens and 0.48M validation tokens; the same shape and schedule as above.

| run | held-out loss/token | loss/note | gen notes/bar | polyphony | repeat lag 1 / 4 |
|---|---|---|---|---|---|
| femtoGPT, 2000 steps | 1.938 | 6.90 | 25.3 | 1.94 | 0.06 / 0.04 |
| candle, 2000 steps | **1.497** | **5.33** | 14.5 | 1.75 | 0.06 / 0.01 |
| candle, 10000 steps | **1.308** | **4.66** | 10.5 | 1.38 | 0.26 / 0.19 |
| candle, 10000, sampled at rep. penalty 1.0, temp 0.8 | | | 13.2 | 1.28 | **0.56 / 0.47** |
| data | | | 16.8 | 1.96 | 0.68 / 0.70 |

- candle's 23% loss advantage holds on real drums.
- **Sample drums with `--repetition-penalty 1.0 --temperature 0.8`.** The
  default penalty (1.08) suppresses exactly the repetition that grooves need;
  turning it off roughly doubles bar repetition.
- Generated bars are still sparser and less polyphonic than the data. A
  64-token context holds about one bar of Lakh drums (3.6 tokens per note,
  ~17 notes per bar), so the model can barely see the bar it should repeat.
  With the cache, longer contexts are now affordable; that's the next run.

### Longer context (Lakh sample, event format, candle, 10000 steps)

Equal tokens per step (512), so a longer context means a smaller batch.
Sampled at penalty 1.0 and temperature 0.8; 8 samples × 896 tokens each.

| context × batch | held-out loss/token | gen notes/bar | repeat lag 1 / 4 | rests > 2.5 bars |
|---|---|---|---|---|
| 64 × 8 | 1.308 | 13.2 | 0.56 / 0.47 | 0% |
| 128 × 4 | 1.327 | 12.8-13.9 | 0.52-0.60 / 0.38-0.51 | 0% |
| 256 × 2 | 1.397 | 0.8 | 0.33 / 0.20 | 25% |
| data | | 16.8 | 0.68 / 0.70 | 3.6% |

- 64 and 128 are tied: two samplings of the 128 model differ by about
  ±0.05 in repetition, as much as the gap between the models.
- 256 at batch 2 is badly calibrated: training loss bounced between 1.05 and
  1.53, and samples drift into long silences (25% of rests over 2.5 bars vs
  3.6% in the data). Batch 2 is too noisy. A fair 256 test needs batch 8 (4×
  the tokens per step) or a lower learning rate, so longer context isn't free
  with this data volume.
- These samples exposed a grammar gap: the event grammar allowed `<BOS>`
  almost anywhere, and models sampled `<BOS> <BOS> <EOS> <BOS> ...`. Fixed:
  `<BOS>` only after `<EOS>`, `<EOS>` never straight after `<BOS>`. The plugin
  uses the same grammar. Not yet done: the
plugin still embeds femtoGPT, and dropout is ignored (it's 0 in all runs).
