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

## candle (default cargo feature `candle`)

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
cargo build --release            # candle is a default feature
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

## Periodic inductive bias (Lakh sample, event format, candle, 10000 steps)

Two additions, each tested at the 64-token context, batch 8:

- `--activation snake`: Snake, `x + sin²(a·x)/a`, in the MLP, with a
  learnable per-channel `a`.
- `--phase`: sin/cos of song time at periods of a 16th, 8th, beat, half bar,
  bar, 2 and 4 bars, projected and added to each token's embedding. Song time
  comes from the codec's stream decoder; streaming tracks it incrementally.

Two seeds each (one for phase+Snake). Sampled at penalty 1.0, temperature
0.8; 16 samples × 896 tokens. `notes/abar` is notes per bar that has any
notes.

| variant | held-out loss/token (per seed) | mean | notes/abar | empty bars | polyphony | repeat lag 1 / 4 |
|---|---|---|---|---|---|---|
| GELU | 1.281, 1.299 | 1.290 | 9.0, 5.7 | 0.10, 0.06 | 1.24 | 0.61 / 0.53 |
| Snake | 1.335, 1.341 | 1.338 | 6.6, 11.8 | 0.08 | 1.19 | 0.62 / 0.59 |
| GELU + phase | 1.268, 1.295 | **1.281** | 10.6, 10.1 | 0.01, 0.29 | 1.35 | 0.60 / 0.55 |
| Snake + phase | 1.310 | 1.310 | 11.6 | 0.10 | 1.26 | 0.59 / 0.53 |
| data | | | 18.8 | 0.11 | 1.96 | 0.68 / 0.70 |

- **Snake alone hurts** (+0.05 loss, more than twice the seed spread). Its
  periodicity acts on feature values, not on time, and the event format gives
  the MLP no periodic input.
- **Phase features help a little at most**: -0.009 loss (within seed noise),
  slightly denser bars. They also cut Snake's deficit in half, consistent with
  Snake needing a periodic input, but phase+Snake still trails plain GELU.
- **Neither clearly improves repetition.** All variants sit around 0.6 / 0.55
  against 0.68 / 0.70 in the data.
- **Grammar fix found on the way:** phase models looped on one-bar rests
  (`R D16 R D16 ...`), which leave every phase feature unchanged. The encoder
  never writes such chains (silences are largest bucket first; 4360 rest pairs
  in the data, no exceptions), so the event grammar now requires consecutive
  rests to shrink. Empty bars dropped from 72-88% to 1-29% for phase models;
  for all models they now sit near the data's 11%.
- **Generated bars are still about half the data's density** (5.7-11.8 against
  18.8 notes per active bar) with few simultaneous hits. Loosening the sampler
  (top-k/top-p off, temperature 1.0) raises density to 13 and polyphony to
  1.53, but repetition collapses (lag 1: 0.66 → 0.08). The model itself is
  uncertain: about 200k parameters after roughly one pass over 4.4M tokens.
  More data and training (full Lakh) and a larger model are the likely fix.

## Capacity (Lakh sample, event format, candle, 10000 steps)

| model | parameters | held-out loss/token | notes/abar | polyphony | repeat lag 1 / 4 |
|---|---|---|---|---|---|
| 64 dim × 4 layers × 4 heads (2 seeds) | 0.21M | 1.281, 1.299 | 9.0, 5.7 | 1.24 | 0.61 / 0.53 |
| 128 dim × 6 layers × 8 heads | 1.20M | 1.318 | **20.2** | **1.81** | 0.07 / 0.01 |
| data | | | 18.8 | 1.96 | 0.68 / 0.70 |

The bigger model **overfits** the 4.4M-token sample: training loss fell to
about 1.1-1.2 while held-out loss ended worse than the small model's. Its
samples have the data's density and polyphony but no repeating groove. Bigger
models need more data (full Lakh) or regularisation; the candle core ignores
`dropout` so far.
