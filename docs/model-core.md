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
step count, and generates 14× faster thanks to the cache. Not yet done: the
plugin still embeds femtoGPT, and dropout is ignored (it's 0 in all runs).
