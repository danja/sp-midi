# Model cores

Generated samples from the candle transformer in the sections before "A
streaming bug in the transformer" were made with that bug, so their density,
polyphony and repetition figures undersell it. Losses weren't affected.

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

`generate` and `evaluate` load any of the three cores from the checkpoint's config
(`"core": "femto" | "candle" | "lstm"`). `Windowed<M>` turns any `LanguageModel` into an
`IncrementalModel` by recomputing the last window. That's how femtoGPT runs.

## femto (`--core femto`)

The vendored femtoGPT, the first core. The plugin used it until 11 December 2026,
and it was the default for `sp-midi train` until 31 December.
Fixed sinusoidal positions, `.bin` checkpoints. No
cache, so every token recomputes the whole window.

## candle (the default core, cargo feature `candle`)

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
  uses the same grammar. Dropout is
  ignored (it's 0 in all runs).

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

## lstm (`--core lstm`)

A plain LSTM language model, added to see whether a recurrent core suits the
plugin better than a transformer. Training is in `src/nn/lstm.rs` on candle,
sharing the loop in `src/nn/candle_train.rs` with the transformer (the
`CandleTrainable` trait: same random windows, AdamW, LR schedule, checkpoint
files and `Step:` output). Inference is in `src/nn/lstm_cpu.rs`, plain Rust
with no candle, so it runs in the `--no-default-features` build the plugin
uses. `LstmCpu::step` allocates nothing and costs the same for every token;
the whole state is `2 × layers × hidden` floats.

The model is a token embedding, `--layers` LSTM layers of `--hidden` units
(0 means twice the embedding) and a linear head. The forget-gate bias starts
at +1, embeddings at N(0, 1) and the head at 1/sqrt(hidden). With the small
init values first tried (0.1 and 0.02) it didn't learn a toy bigram at all;
the gradients were checked by finite differences and were right, the signal
was just too small. Training uses windows of `--context` tokens from a zero
state, so the state is only trained over that span, but at generation time it
runs on without a limit. `--phase` and `--activation` aren't supported.

```sh
target/release/sp-midi train --core lstm --hidden 112 --layers 2 \
  --tokens-dir data/drums/train-tokens --checkpoint data/drums/lstm/model.safetensors \
  --steps 10000 --batch-size 8 --warmup 200 --decay 10000
```

### Against the transformer (Lakh sample, event format, 10000 steps)

Both at about 210k parameters: the transformer is the usual 64 dim, 4 layers,
4 heads; the LSTM is 64-dim embedding, 2 layers of 112 units (209,488
parameters). Batch 8, context 64, warmup 200, decay 10000, two seeds each.
16 samples of 896 tokens per model at temperature 0.8 and repetition penalty
1.0.

| model | seed | loss/token | loss/note | notes/abar | empty | poly | rep1 | rep4 |
|---|---|---|---|---|---|---|---|---|
| transformer | 42 | 1.2807 | 4.559 | 9.0 | 0.10 | 1.23 | 0.66 | 0.63 |
| transformer | 7 | 1.2985 | 4.622 | 5.7 | 0.06 | 1.25 | 0.56 | 0.42 |
| LSTM | 42 | 1.2693 | 4.518 | 14.7 | 0.00 | 1.61 | 0.63 | 0.60 |
| LSTM | 7 | 1.2594 | 4.483 | 19.0 | 0.06 | 1.52 | 0.60 | 0.54 |
| data | | | | 18.8 | 0.11 | 1.96 | 0.68 | 0.70 |

The LSTM has lower held-out loss in both seeds (mean 1.264 against 1.290; the
gap between transformer seeds is 0.018, so this is past the noise floor). The
bigger difference is musical: LSTM samples are close to the data's density
(14.7 and 19.0 notes per active bar against 18.8) and have more simultaneous
hits, where the transformer at this size plays about half as many notes.
Repetition is about the same. Training is slower per step on 2 cores, about
75-105 ms against 70 ms, because the recurrence runs token by token.

This is one small corpus and one size. The transformer may pull ahead with
more data, longer context or a bigger model, where attention has more to work
with; the full-Lakh run should include an LSTM to check.

### 20,000 Lakh files (event format, 30000 steps)

The same question on about 50 times more data: 17,006 drum streams with 20.5M
notes, split by song (`SPLIT_BY=song`, see [data-prep.md](data-prep.md)) into
16,185 training and 821 validation streams. Batch 8, context 64, warmup 300,
decay 30000, seeds 42 and 43. `small` and `LSTM` are the 0.21M-parameter
shapes above, `big` is the 1.20M transformer from the capacity run. Loss is
the mean over 2000 windows, the same ones for every model. Losses here can't
be compared with the sample runs above, which have different validation data.

| model | held-out loss/token (per seed) | loss/note | loss on training data |
|---|---|---|---|
| small transformer | 1.130, 1.127 | 4.01 | 1.073, 1.070 |
| big transformer | 1.050, 1.050 | 3.73 | 0.979, 0.979 |
| LSTM | **0.997, 1.003** | **3.55** | 0.939, 0.947 |

The seeds differ by 0.006 at most, so both gaps are real. The LSTM beats a
transformer with nearly six times its parameters. The big transformer no
longer overfits: its gap between training and held-out loss is 0.070, against
0.057 for the small one, and it now beats the small one.

Lower loss didn't give better drum parts. These are 32 samples of 896 tokens
per model and seed, at temperature 0.8 and repetition penalty 1.0, with the two
seeds pooled. The table gives the median sample, with quartiles for density.
The data row is the 648 validation streams of at least 896 tokens, cut to that
length.

| model | notes/abar (quartiles) | poly | rep1 | samples with 5 notes/abar or fewer |
|---|---|---|---|---|
| small transformer | 10.8 (7.6-12.9) | 1.33 | 0.22 | 16% |
| big transformer | 7.0 (5.1-8.8) | 1.37 | 0.18 | 23% |
| LSTM | 7.5 (4.0-13.5) | 1.00 | 0.77 | 39% |
| data | 12.6 (8.9-17.5) | 1.55 | 0.70 | 7% |

The LSTM is the only one that repeats bars like the data does, but too many of
its samples lock into one drum on a plain pulse, such as a snare on every beat.
At least half of them never play two drums together. The transformers rarely
get stuck like that, and rarely hold a groove either. Sampling at temperature
0.9 or 1.0 didn't fix the density of any model. One suspect is the data: Lakh
often splits a kit over several tracks, and those single-drum streams are easy
to predict. The next section tests that.

The length-matched data row matters. Samples have a fixed number of tokens, so
sparse ones cover more bars and pull a pooled average down. Pooled, the whole
validation set has 15.0 notes per active bar, but only 10.4 when cut to 896
tokens. `scripts/compare-codecs.sh` prints the first kind, which makes models
look sparser than they are, and the sample-run tables above share that bias.
`scripts/sample-stats.py` does the length-matched comparison.

### Merged drum tracks (20,000 Lakh files, LSTM)

In the corpus above, 4,387 of the 17,006 streams (26%) have 90% or more of
their notes on one drum, and 94% of those come from songs with several drum
streams. They are only 7% of the notes, so they hardly affect the loss. But
every generated sample starts at `<BOS>`, and a quarter of the streams that
follow a `<BOS>` in training are one-drum parts.

`extract --merge-tracks` (`MERGE_TRACKS=1` with `prepare-drums.sh`) writes one
stream per file with all its drum tracks on one timeline. When tracks double a
hit, the loudest is kept. On the same 20,000 files this gives 12,478 streams,
1,727 of them merged, and 2% of the training streams are one-drum. The LSTM was
retrained with everything else the same, two seeds each:

| training data | loss/token, merged validation | loss/token, separate validation |
|---|---|---|
| separate tracks | 1.004, 1.011 | 0.997, 1.003 |
| merged tracks | 1.011, 1.007 | 1.017, 1.012 |

Samples as before (64 per row, two seeds pooled, medians). "Stuck" is the share
of samples with 90% or more of the notes on one drum. The data is the merged
validation set, cut to 896 tokens.

| training data, temperature | notes/abar (quartiles) | poly | rep1 | rep4 | stuck |
|---|---|---|---|---|---|
| separate, 0.8 | 7.5 (4.0-13.5) | 1.00 | 0.77 | 0.72 | 64% |
| merged, 0.8 | 12.0 (8.2-16.2) | 1.49 | 0.67 | 0.60 | 20% |
| merged, 0.9 | 13.4 (9.4-19.4) | 1.65 | 0.45 | 0.33 | 8% |
| merged, 1.0 | 13.2 (9.9-20.2) | 1.49 | 0.40 | 0.31 | 6% |
| data | 13.5 (10.8-18.4) | 1.62 | 0.67 | 0.60 | 1% |

Merging fixes most of the problem. At temperature 0.8 the median sample has
the data's bar repetition and nearly its density and polyphony. The loss on
merged validation data is the same within seed noise, so held-out loss didn't
show the improvement at all.

It isn't a full cure. 20% of samples still get stuck (4 of 32 for one seed, 9
of 32 for the other, too few to call the seeds different). Some of these open
with two drums and then lose one. Raising the temperature gets samples out of
that state but costs a good part of the repetition. The LSTM is trained on
64-token windows from a zero state and then runs on for hundreds of tokens, so
a longer training context is worth trying next.

### Cost per token

`examples/core_latency.rs` times `IncrementalModel::push` over 1000 tokens
after a reset, and `LstmCpu::step` for LSTM checkpoints. 2-core cloud
machine, release build, all models 64 dim:

| core | tokens/s | mean µs | p99 µs |
|---|---|---|---|
| femtoGPT, windowed (4 layers) | 96 | 10368 | 14605 |
| candle transformer, KV cache (4 layers) | 1619 | 618 | 1061 |
| candle transformer, 1 thread | 5283 | 189 | 379 |
| LSTM via `push` (2 × 112) | 12522 | 80 | 101 |
| LSTM `LstmCpu::step` | 10398-11830 | 85-96 | 155-210 |

```sh
cargo run --release --example core_latency -- \
  data/lmd-sample/event/femto-2000/model.bin \
  data/lmd-sample/event/candle-10000/model.safetensors \
  data/lmd-sample/event/lstm-s42/model.safetensors --tokens 1000
```

`push` and `step` are the same code (push wraps step); the spread between
their rows is timing noise. The LSTM is about 8 times faster than the cached
candle transformer and 100 times faster than the windowed femtoGPT the plugin
ran then. Its cost doesn't grow with position, and candle's multithreading
makes the transformer slower at this size, which matters in a plugin. The
stripped femtoGPT file in `plugin/sp-midi-vst3/assets/` can't be timed this
way because `FemtoModel::load` expects a full training checkpoint; a 2000-step
femto checkpoint of the same shape stands in for it.

### For the plugin

This was written while the plugin still ran femtoGPT. "Four models for the plugin"
below is where that ended.

An LSTM looked like the easiest route off femtoGPT. `LstmCpu::from_bytes`
takes the safetensors bytes and the config, so the plugin can embed a
checkpoint with `include_bytes!` as it does now, without pulling candle in.
At about 85 µs a token, a bar at the data's density (about 3.6 tokens per
note, so about 65 tokens) costs about 6 ms of one core, and the cost per token is fixed, so it could run on demand
rather than ahead in a buffer. The state is a few KB, so saving it to branch
or rewind is cheap.

The plugin got a Model menu with Transformer (the femtoGPT file) and LSTM
(`assets/lstm.safetensors`, the seed-42 run on merged drums, 840 KB). Both go through
`nn::embedded::EmbeddedModel`, which loads either from bytes and gives them
femtoGPT's `infer_with_sampler` conventions, so the worker loop, sampler and
decoder are shared. Switching restarts the voices. The LSTM got its
last 64 tokens as a prompt each chunk from a zero state, like femtoGPT. Since
19 December Keep State carries the state across chunks instead.

That makes the plugin's output differ from `sp-midi generate`, which lets the
LSTM state run on. `examples/plugin_eval.rs` measures models through
`session::Voice`, the plugin's chunked loop, at the plugin's default sampling
(temperature 0.9, repetition penalty 1.08) and at the drum settings (0.8 and
1.0). Medians over 64 samples of 896 tokens, 32 for femtoGPT:

| model | sampling | notes/abar | poly | rep1 | stuck |
|---|---|---|---|---|---|
| femtoGPT (Transformer in the menu) | default | 7.9 | 1.12 | 0.40 | 19% |
| femtoGPT | drums | 7.8 | 1.09 | 0.64 | 41% |
| LSTM, 405 files (embedded until 11 December) | default | 21.4 | 1.80 | 0.27 | 12% |
| LSTM, 405 files | drums | 27.7 | 2.13 | 0.39 | 9% |
| LSTM, 20,000 files merged, seed 42 (embedded now) | default | 11.7 | 1.58 | 0.42 | 2% |
| same | drums | 13.0 | 1.60 | 0.64 | 12% |
| LSTM, 20,000 files merged, seed 43 | default | 12.6 | 1.55 | 0.44 | 2% |
| same | drums | 11.1 | 1.25 | 0.77 | 34% |
| data | | 13.5 | 1.62 | 0.67 | 1% |

The new LSTM is closer to the data than the old one at both settings, except
for stuck samples at the drum settings, where 12% and 9% are too close to
separate. The old one played about twice as many notes as the data. For a
steadier groove in the plugin, turn Repetition Penalty down to 1.0 and
Temperature to 0.8, at the cost of getting stuck a little more often.

## A streaming bug in the transformer (11 December 2026)

The candle transformer's key-value cache slid: past 64 tokens it dropped the
oldest entry and carried on. The entries that stayed had been computed from
tokens no longer in the window, which training on 64-token windows never
showed the model. `examples/window_eval.rs` measures the loss on 60 held-out
streams by position in the stream, with no sampling involved:

| model | state | tokens 1-64 | 65-128 | 129-512 |
|---|---|---|---|---|
| drum transformer | cache slides | 1.297 | 1.394 | 1.644 |
| | rebuilt from the last 32 | 1.297 | 0.902 | **0.845** |
| | recomputed for every token | 1.297 | 0.938 | 0.858 |
| melodic transformer | cache slides | 1.437 | 2.027 | 2.951 |
| | rebuilt from the last 32 | 1.437 | 1.337 | **1.281** |
| | recomputed for every token | 1.437 | 1.360 | 1.327 |
| drum LSTM (seed 42) | state runs on | 1.183 | 0.839 | 0.778 |
| | rebuilt from the last 32 | 1.183 | 0.838 | 0.779 |
| melodic LSTM | state runs on | 1.263 | 1.136 | 1.098 |
| | rebuilt from the last 32 | 1.263 | 1.155 | 1.114 |

`nn::Refreshed` wraps any incremental model and, when the context is full,
clears it and feeds the last half again. That costs about one extra token of
work per token. Transformers now use it everywhere. The LSTMs don't need it.
Held-out loss from `sp-midi evaluate` uses windows of 64, so it never showed
the problem. Checkpoints with phase features still slide, because only the
candle core tracks song time.

## Four models for the plugin: drums and melodic, transformer and LSTM

The plugin has a Part menu (Drums or Melodic) next to Model, and the browser
version has the same four models. `src/nn/transformer_cpu.rs` runs candle
transformer checkpoints in plain Rust, as `lstm_cpu.rs` does for the LSTM, and
a test checks it against candle. It takes about 80 µs a token, or 150 µs with
the rebuilds, against 5,300 µs for femtoGPT, which the plugin no longer embeds.

The melodic corpus is every track but drums from the same 20,000 files, one
instrument per stream (`scripts/train-melodic.sh` has the command): 79,278
streams with 51.9M notes. All four have about 0.21M parameters and context 64.
The drum LSTM had 30,000 steps and the others 100,000, so the drum comparison
isn't at equal training.

| model | held-out loss/token |
|---|---|
| drums, transformer | 1.051 |
| drums, LSTM | 1.011 |
| melodic, transformer | 1.398 |
| melodic, LSTM | 1.283 |

Output measured with `examples/plugin_eval.rs`, medians over 128 samples of 896
tokens. "Default" is the plugin's sampling (temperature 0.9, repetition penalty
1.08) and "steady" is 0.8 and 1.0. "Key" is the share of notes in the
best-fitting major scale.

| model | sampling | notes/abar | poly | rep1 | stuck | pitches | key |
|---|---|---|---|---|---|---|---|
| drums, transformer, cache sliding | default | 11.9 | 1.59 | 0.06 | 0% | 29 | |
| drums, transformer | default | 13.6 | 1.66 | 0.41 | 2% | 11 | |
| | steady | 13.2 | 1.72 | 0.60 | 7% | 6 | |
| drums, LSTM | default | 13.9 | 1.74 | 0.46 | 3% | 11 | |
| | steady | 12.6 | 1.75 | 0.67 | 16% | 7 | |
| drums, data | | 13.5 | 1.62 | 0.67 | 1% | 7 | |
| melodic, transformer | default | 11.8 | 2.40 | 0.07 | 1% | 30 | 0.86 |
| | steady | 19.4 | 3.09 | 0.47 | 27% | 15 | 1.00 |
| melodic, LSTM | default | 8.9 | 2.34 | 0.17 | 0% | 20 | 0.89 |
| | steady | 11.6 | 2.98 | 0.44 | 6% | 14 | 0.97 |
| melodic, data | | 7.3 | 1.34 | 0.08 | 1% | 15 | 0.97 |

The two drum models are now about equal, and both are close to the data. The
melodic ones are less finished: both play more chords than real parts, and at
the default sampling they wander out of key more. The LSTM is the closer of
the two. At the steady setting 27% of the melodic transformer's samples lock
onto one note, so it needs the default setting. One seed each, so small
differences here mean little.

New phrases also no longer open with a rest
(`DensityShaping::opening_with_note`). Melodic tracks in Lakh often have bars
of silence before they come in, and the models had learned to do the same.

## Full Lakh and bigger LSTMs, first results (11 December 2026)

Two drum LSTMs (112 units, context 64, two seeds) trained for 300,000 steps on
all of Lakh's merged drum parts: 109,484 streams. The plugin's drum LSTM had
30,000 steps on 11,850 streams, so this compares data and training length
together.

The full Lakh split leaks. It keeps all tracks of a file on one side, but Lakh
has many copies of the same song in different files, and 35% of the held-out
streams are exact copies of a training stream. (In the 20,000-file sets it is
7% for drums and 4% for melodic parts.) So the held-out streams were also
checked by passage: 12 passages of 48 tokens from each, looked up in the
training streams of both corpora. "Clean" streams have at most 2 of the 12 in
training (966 streams), "leaked" ones 9 or more (1,117). Copies that differ
slightly, in velocity for example, can still be among the clean ones.

| drum LSTM | all | clean | leaked |
|---|---|---|---|
| 20,000 files, seed 42 (in the plugin) | 1.016 | 1.070 | 0.981 |
| 20,000 files, seed 43 | 1.010 | 1.065 | 0.976 |
| full Lakh, seed 42 | 0.881 | 0.940 | 0.837 |
| full Lakh, seed 43 | 0.879 | 0.939 | 0.836 |

The full Lakh models are about 12% better on clean streams, far outside the gap
between seeds. Their output isn't clearly better, though (`plugin_eval`, 128
samples, plugin defaults):

| drum LSTM | notes/abar | poly | rep1 | stuck | pitches |
|---|---|---|---|---|---|
| 20,000 files, seed 42 | 13.9 | 1.74 | 0.46 | 3% | 11 |
| 20,000 files, seed 43 | 12.6 | 1.54 | 0.47 | 2% | 11 |
| full Lakh, seed 42 | 12.5 | 1.75 | 0.71 | 9% | 6 |
| full Lakh, seed 43 | 12.1 | 1.64 | 0.84 | 6% | 5 |
| data | 13.6 | 1.62 | 0.67 | 1% | 7 |

They hold a groove at the plugin's default settings, where the current model
wanders, but repeat as much as the data or more and stick to one drum more
often. At temperature 0.8 and penalty 1.0 they are too repetitive (rep1 0.90
and 0.95). Whether that is better is a question for the ear, so the plugin
keeps its model for now.

A melodic LSTM with 192 units instead of 112 (100,000 steps, 20,000 files) has
held-out loss 1.234 against 1.285. Output is similar: notes per active bar 8.4
against 8.9, bar repetition 0.22 against 0.17, key 0.91 against 0.89, and it
still plays more chords than the data (2.51 against 1.34). It takes 172 µs a
token against 70.

### Longer context, and bigger transformers

Two more melodic LSTMs and two 1.2M-parameter transformers (128 dim, 6 layers)
finished 100,000 steps on the 20,000-file sets, one seed each. Windowed
held-out loss isn't comparable between contexts of 64 and 128, so this table
uses the loss on tokens 129-512 of 60 held-out streams
(`examples/window_eval.rs`), with the transformers' cache rebuilt from the
last 32 tokens.

| model | loss, tokens 129-512 | notes/abar | poly | rep1 | pitches | µs/token |
|---|---|---|---|---|---|---|
| melodic LSTM, 112 units, context 64 (in the plugin) | 1.098 | 8.9 | 2.34 | 0.17 | 20 | 70 |
| melodic LSTM, 192 units, context 64 | 1.033 | 8.4 | 2.51 | 0.22 | 20 | 172 |
| melodic LSTM, 112 units, context 128 | 1.064 | 7.4 | 1.99 | 0.19 | 19 | 70 |
| melodic transformer, 0.21M (in the plugin) | 1.281 | 11.8 | 2.40 | 0.07 | 30 | 146 |
| melodic transformer, 1.2M | 1.149 | 12.2 | 2.42 | 0.10 | 28 | 1139 |
| melodic data | | 7.3 | 1.34 | 0.08 | 15 | |
| drum LSTM, 112 units (in the plugin) | 0.778 | 13.9 | 1.74 | 0.46 | 11 | 63 |
| drum transformer, 0.21M (in the plugin) | 0.845 | 13.6 | 1.66 | 0.41 | 11 | 146 |
| drum transformer, 1.2M | 0.754 | 14.8 | 1.72 | 0.47 | 10 | 1139 |
| drum data | | 13.5 | 1.62 | 0.67 | 7 | |

Output is at the plugin's default sampling, 128 samples. The bigger
transformers predict better, but what they play measures about the same as the
small ones, at 8 times the cost per token. They aren't worth embedding as they
are. Context 128 is the more useful change for melodic parts: at the same size
and speed as the LSTM in the plugin, density and polyphony are closer to the
data, though it still plays too many chords.

### Full Lakh: context 128 and 256 units

Two more drum LSTMs finished 300,000 steps on full Lakh, one seed each. Loss is
on the 966 clean held-out streams from above, by position in the stream, and
output at the plugin's default sampling over 128 samples.

| drum LSTM | loss, tokens 129-512 | notes/abar | poly | rep1 | stuck | pitches | µs/token |
|---|---|---|---|---|---|---|---|
| 20,000 files, 112 units (in the plugin) | 0.890 | 13.9 | 1.74 | 0.46 | 3% | 11 | 63 |
| full Lakh, 112 units | 0.701 | 12.5 | 1.75 | 0.71 | 9% | 6 | 63 |
| full Lakh, 112 units, context 128 | 0.607 | 10.0 | 1.71 | 0.83 | 7% | 4 | 63 |
| full Lakh, 256 units | 0.601 | 13.2 | 1.66 | 0.83 | 9% | 5 | 343 |
| data | | 13.6 | 1.62 | 0.67 | 1% | 7 | |

Both predict much better again, and both play even more repetitively, with
fewer drums than real parts use. Lower loss keeps coming with more repetition
here. The 256-unit model keeps the data's density, where context 128 plays
sparser. Neither replaces the plugin's model until it has been listened to,
probably at a higher temperature than 0.9.

The plugin and the browser version now use the full Lakh 112-unit LSTM (seed
42) for drums: at the default sampling it holds a groove, with repetition
close to the data's, at the same size and cost as before. The browser
version's defaults changed from temperature 0.8 and penalty 1.0 to the
plugin's 0.9 and 1.08, since at the old ones 23% of this model's samples stick
on one drum.

### Drum transformers on full Lakh, trained on the GPU

`scripts/train-gpu-drums.sh` trained the plugin's transformer shape (two
seeds) and the 1.2M shape on full Lakh drums on the RTX 5070: 60,000 steps at
batch 64, so about 246M tokens, 2.5 times what the 100,000 steps at batch 8
saw before. That took 8 and 18 minutes. The learning rate wasn't retuned for
the bigger batch. Loss is on tokens 129-512 of the clean held-out streams, with
the cache rebuilt from the last 32 tokens; output at the plugin's default
sampling, 128 samples.

| drum model | loss, tokens 129-512 | notes/abar | poly | rep1 | stuck | pitches |
|---|---|---|---|---|---|---|
| transformer 0.21M, 20,000 files (in the plugin) | 0.953 | 13.6 | 1.66 | 0.41 | 2% | 11 |
| transformer 0.21M, full Lakh, seed 42 | 0.848 | 16.4 | 1.76 | 0.50 | 1% | 12 |
| transformer 0.21M, full Lakh, seed 43 | 0.847 | 14.4 | 1.66 | 0.51 | 4% | 8 |
| transformer 1.2M, full Lakh | 0.717 | 15.0 | 1.71 | 0.58 | 3% | 8 |
| LSTM 0.21M, full Lakh (in the plugin) | 0.701 | 12.5 | 1.75 | 0.71 | 9% | 6 |
| data | | 13.6 | 1.62 | 0.67 | 1% | 7 |

More data helps the small transformer by 11%, about as much as it helped the
LSTM, and its output moves towards the data: more bar repetition, still rarely
stuck. The two seeds agree on loss but differ in density (16.4 and 14.4), so
density differences of that size here are noise. The LSTM of the same size
still predicts better than the 1.2M transformer, at a sixth of its cost per
token. Between the two plugin models, the transformer now plays a little more
freely and the LSTM holds a groove harder, which may be a useful pair.

The plugin and the browser version now use the full Lakh transformer, seed 43,
for drums.

## Attention that trains, and time heads (19 December 2026)

candle_nn's `rotary_emb::rope` runs a fused kernel with no backward pass
(`apply_op3_no_bwd`), the same trap as its LayerNorm. Every candle transformer
before this date trained with the gradient stopped at the rotation, so the
query and key weights never moved from their random start. In the plugin's
drum transformer their spread is 0.015 in every layer (0.02 at the start, less
weight decay), against 0.09-0.13 for the values. Attention was a fixed random
mix of the tokens before. All the transformer results above have this bug,
including the sliding cache problem, which mostly goes away once attention
trains. `rope` in `src/nn/candle.rs` is now plain tensor ops with the same
forward pass, so old checkpoints play exactly as before. The test
`every_part_of_attention_gets_a_gradient` fails with the old kernel.

`--time-heads N` is the first change aimed at periodicity in time rather than
in feature values (`src/nn/time_rope.rs`). The first N heads rotate their
queries and keys by song time instead of token position, with pairs turning
once every 16th, 8th, beat, half bar, bar, 2, 4 and 8 bars. Their attention
scores then depend on how far apart two events are in time, so "the same place
one bar ago" looks the same to the head however many notes came between. The
phase features tried before only added song time to the input. Song time is
tracked as if after a `<BOS>`, so a window replayed from the middle of a
stream still advances (before, phase models replayed with every tick at 0).
The plain-Rust transformer supports it, at no measurable cost per token.

`scripts/train-gpu-attention.sh` retrains the full Lakh drum transformers with
the fix, 60,000 steps at batch 64 as before. Loss is by position on the 888
clean held-out streams with at least 1025 tokens (`examples/window_eval.rs`,
which now runs streams in parallel and takes `--streams` and `--length`).
"Slides" is the cache running on past the context; "rebuild R" is
`nn::Refreshed` keeping the last R tokens, which the plugin uses.

| drum model, full Lakh, context 64 | cache | 1-64 | 65-128 | 129-512 | 513-1024 |
|---|---|---|---|---|---|
| transformer 0.21M, attention not trained | slides | 1.270 | 1.836 | 3.154 | 3.153 |
| | rebuild 32 | 1.270 | 0.873 | 0.818 | 0.828 |
| transformer 0.21M | slides | 1.046 | 0.667 | 0.613 | 0.619 |
| | rebuild 32 | 1.046 | 0.678 | 0.640 | 0.650 |
| | rebuild 48 | 1.046 | 0.658 | 0.612 | 0.620 |
| transformer 0.21M, 2 of 4 heads on time | slides | 1.010 | 0.603 | **0.555** | 0.562 |
| | rebuild 32 | 1.010 | 0.632 | 0.598 | 0.611 |
| | rebuild 48 | 1.010 | 0.604 | 0.563 | 0.572 |
| transformer 1.2M, attention not trained | rebuild 32 | 1.094 | 0.733 | 0.692 | 0.702 |
| LSTM 0.21M (in the plugin) | runs on | 1.055 | 0.717 | 0.681 | 0.707 |
| LSTM 0.21M, context 128 | runs on | 1.045 | 0.660 | 0.588 | 0.600 |

The fix alone takes the small transformer from 0.818 to 0.640, past the LSTM
of the same size and the old 1.2M transformer. Time heads take it to 0.598,
or 0.555 with the cache sliding, past the LSTM with twice the context. One
seed each; the two seeds of this shape differed by 0.001 before. With
attention trained, a sliding cache is better than rebuilding from 32 tokens,
the opposite of before.

Output at the plugin's default sampling and at the drum setting (temperature
0.8, penalty 1.0), 128 samples (`examples/plugin_eval.rs`):

| drum model | sampling | notes/abar | poly | rep1 | rep4 | stuck | pitches |
|---|---|---|---|---|---|---|---|
| transformer, attention not trained | default | 16.4 | 1.76 | 0.50 | 0.36 | 1% | 12 |
| | drums | 14.3 | 1.98 | 0.73 | 0.62 | 5% | 5 |
| transformer | default | 12.3 | 1.62 | 0.69 | 0.56 | 6% | 6 |
| | drums | 7.7 | 1.44 | 0.96 | 0.95 | 45% | 3 |
| transformer, time heads | default | 13.2 | 1.64 | 0.76 | 0.59 | 3% | 7 |
| | drums | 12.6 | 1.68 | 0.93 | 0.87 | 23% | 4 |
| LSTM (in the plugin) | default | 12.5 | 1.75 | 0.71 | 0.61 | 9% | 6 |
| | drums | 9.8 | 1.72 | 0.90 | 0.85 | 23% | 4 |
| data | | 13.6 | 1.63 | 0.65 | 0.58 | 1% | 8 |

As with the LSTMs on full Lakh, better prediction brings more repetition. At
the default sampling both fixed transformers are about as close to the data as
the plugin's LSTM, and the one with time heads gets stuck least. At the drum
setting the one without time heads locks up in nearly half its samples.

Style, as in [style.md](style.md): AUC over 200 held-out songs, two seeds, 8
bars out.

| drum transformer | p1, penalty 1.08 | p8-anchor, 1.08 | p1, penalty 1.0 | p8-anchor, 1.0 |
|---|---|---|---|---|
| attention not trained | 0.818 | 0.836 | 0.848 | 0.862 |
| attention trained | 0.852 | 0.851 | 0.888 | 0.891 |
| with time heads | 0.848 | 0.846 | 0.893 | 0.897 |

Training attention follows the input's style better by about 0.04, more than
the seeds differ (0.01-0.02). Time heads make no difference here.

The 1.2M shape (128 dim, 6 layers, 8 heads), same data and steps:

| drum model, full Lakh, context 64 | cache | 1-64 | 65-128 | 129-512 | 513-1024 |
|---|---|---|---|---|---|
| transformer 1.2M | slides | 0.977 | 0.607 | 0.560 | 0.565 |
| | rebuild 32 | 0.977 | 0.623 | 0.591 | 0.602 |
| transformer 1.2M, 4 of 8 heads on time | slides | 0.960 | 0.566 | **0.520** | 0.528 |
| | rebuild 32 | 0.960 | 0.597 | 0.569 | 0.582 |

| drum model | sampling | notes/abar | poly | rep1 | rep4 | stuck | pitches | style p1, penalty 1.0 |
|---|---|---|---|---|---|---|---|---|
| transformer 1.2M | default | 13.8 | 1.65 | 0.77 | 0.63 | 5% | 6 | 0.902 |
| | drums | 12.6 | 1.65 | 0.92 | 0.87 | 19% | 4 | |
| transformer 1.2M, time heads | default | 13.2 | 1.66 | 0.77 | 0.62 | 2% | 7 | 0.907 |
| | drums | 12.1 | 1.62 | 0.93 | 0.86 | 20% | 3 | |

Time heads help the bigger model too (0.591 to 0.569), but the 0.21M model
with time heads already predicts about as well as the 1.2M one without, at an
eighth of the cost per token. What the 1.2M models play measures about the
same as the small one with time heads, and they follow the input's style
better by 0.01-0.015, inside the gap between seeds.

Melodic parts, 20,000-file set, the plugin's shape with 2 of 4 heads on time,
trained the same way (60,000 steps at batch 64 on the card). The plugin's
melodic models had 100,000 steps at batch 8 on the CPU, about an eighth of
the tokens, so this compares the training as well as the fix. Loss on the 888
clean melodic streams with at least 1025 tokens:

| melodic model | cache | 1-64 | 65-128 | 129-512 | 513-1024 |
|---|---|---|---|---|---|
| transformer (in the plugin), attention not trained | rebuild 32 | 1.426 | 1.280 | 1.271 | 1.273 |
| transformer, time heads | slides | 1.156 | 0.945 | **0.953** | 0.957 |
| | rebuild 32 | 1.156 | 0.976 | 0.973 | 0.976 |
| LSTM (in the plugin) | runs on | 1.257 | 1.108 | 1.096 | 1.095 |
| LSTM, context 128 | runs on | 1.244 | 1.076 | 1.060 | 1.059 |

| melodic model | sampling | notes/abar | poly | rep1 | stuck | pitches | key |
|---|---|---|---|---|---|---|---|
| transformer (in the plugin) | default | 11.8 | 2.40 | 0.07 | 1% | 30 | 0.86 |
| | steady | 19.4 | 3.09 | 0.47 | 27% | 15 | 1.00 |
| transformer, time heads | default | 12.5 | 2.62 | 0.13 | 0% | 26 | 0.88 |
| | steady | 16.6 | 2.98 | 0.65 | 6% | 10 | 1.00 |
| LSTM (in the plugin) | default | 8.9 | 2.34 | 0.17 | 0% | 20 | 0.89 |
| data | | 7.3 | 1.34 | 0.08 | 1% | 15 | 0.97 |

Loss drops by a quarter, far past both LSTMs, and at the steady setting it
locks onto one note in 6% of samples instead of 27%. But what it plays at the
default sampling is no closer to real parts: still too dense and too many
chords (2.62 notes at once against 1.34), and only a little more in key. That
looks like a sampling problem more than a model one, and is the next thing to
look at for melodic parts.

The 1.2M melodic model with time heads (same training) gets 0.882 slides and
0.909 rebuild 32 on tokens 129-512, against 0.973 for the small one: a
smaller gain than more context gives drums, below.

### Longer context

The 1.2M drum shape with 4 of 8 heads on time, at context 256 (batch 16) and
512 (batch 8), so every run sees the same tokens per step; 60,000 steps each,
63 ms and 110 ms a step on the card. A cache that rebuilds keeps half or three
quarters of the context.

| drum model, time heads | cache | 1-64 | 65-128 | 129-512 | 513-1024 |
|---|---|---|---|---|---|
| 1.2M, context 64 | rebuild 32 | 0.960 | 0.597 | 0.569 | 0.582 |
| 1.2M, context 256 | slides | 0.942 | 0.479 | 0.338 | 0.330 |
| | rebuild 192 | 0.942 | 0.479 | **0.332** | 0.323 |
| 1.2M, context 512 | slides | 0.963 | 0.481 | 0.320 | 0.328 |
| | rebuild 384 | 0.963 | 0.481 | **0.320** | **0.293** |

| drum model | sampling | notes/abar | poly | rep1 | rep4 | stuck | pitches | style p1 | style p8 |
|---|---|---|---|---|---|---|---|---|---|
| 1.2M, context 64 | default | 13.2 | 1.66 | 0.77 | 0.62 | 2% | 7 | 0.907 | 0.891 |
| 1.2M, context 256 | default | 13.6 | 1.70 | 0.90 | 0.90 | 5% | 5 | 0.951 | 0.960 |
| | drums | 12.6 | 1.60 | 0.96 | 0.96 | 23% | 3 | | |
| 1.2M, context 512 | default | 12.4 | 1.60 | 0.91 | 0.92 | 13% | 4 | 0.945 | 0.966 |
| | drums | 11.6 | 1.62 | 0.97 | 0.97 | 34% | 3 | | |
| data | | 13.6 | 1.63 | 0.65 | 0.58 | 1% | | | |

This is the biggest gain so far. Context 64 is about a bar of drums, so the
model never saw a part repeat; at 256 it sees several bars, and the loss
past the first 128 tokens falls by 40%. Context 512 adds a little more,
mostly late in a stream. Output follows the input's style clearly better
(p8 AUC 0.89 to 0.96, the gap between seeds is under 0.01). The cost is that
it repeats bars much more than real parts do (0.90 against 0.65 a bar apart),
and at context 512 it gets stuck on one drum more often. Sampling with a
little repetition penalty, or a higher temperature, may pull that back; not
tried yet.

Time per 64-token chunk on this PC (`examples/embedded_latency.rs`), the
plugin's way (replay the context, then generate) and with Keep State:

| model | context | per token from `<BOS>` | chunk, replayed | chunk, Keep State |
|---|---|---|---|---|
| drum transformer in the plugin, 0.21M | 64 | 115 µs | 11.7 ms | 7.8 ms |
| 0.21M, time heads | 64 | 153 µs | 12.6 ms | 8.2 ms |
| 1.2M, time heads | 64 | 718 µs | 73 ms | 49 ms |
| 1.2M, time heads | 256 | 624 µs | 187 ms | 55 ms |
| 1.2M, time heads | 512 | 426 µs | 390 ms | 63 ms |

(Per token from `<BOS>` covers 256 tokens, which is less than one context
for the long models, so they never rebuild their cache in it; that is why it
falls as context grows.) A 64-token chunk of drums is about a bar and a half,
3 s at 120 bpm, so even the replayed context 512 chunk fits, but with Keep
State it costs a sixth as much. Each stacked voice adds the same again, and
Danny's Reaper machine is slower than this one.

### In the plugin

The plugin and the browser version now use the 1.2M drum transformer with time
heads at context 256, and the 1.2M melodic transformer with time heads at
context 64. The LSTMs stay as they were. Context 256 rather than 512 for drums,
because 512 gets stuck on one drum more often (13% against 5%) for little
better loss. Each checkpoint is 4.8 MB instead of 0.84 MB, and the browser
version embeds both.

The melodic 1.2M model, `plugin_eval`, 128 samples:

| melodic model | sampling | notes/abar | poly | rep1 | stuck | pitches | key |
|---|---|---|---|---|---|---|---|
| transformer 0.21M (was in the plugin) | default | 11.8 | 2.40 | 0.07 | 1% | 30 | 0.86 |
| transformer 0.21M, time heads | default | 12.5 | 2.62 | 0.13 | 0% | 26 | 0.88 |
| transformer 1.2M, time heads | default | 8.2 | 2.07 | 0.15 | 0% | 25 | 0.86 |
| | steady | 9.1 | 2.36 | 0.70 | 13% | 7 | 1.00 |
| data | | 7.3 | 1.34 | 0.08 | 1% | 15 | 0.97 |

The bigger melodic model is the first to come close to real parts' density,
though it still plays more chords than they do.

In the test host every scenario passes. Over the seven seeds of the `keep`
scenario the plugin sent 2,335 events with Keep State on and about the same
off (2,923 with the old models, a difference of content, not speed: in a
render the notes arrive evenly). With Keep State off the slowest `process`
call in an announced render rose from about 30 ms to 264 ms, still far inside
the 10 s limit. Not yet tried in a DAW.

Keep State is now on by default in the plugin, and always on in the browser.
The browser page no longer compiles the models into its wasm module (4.1 MB
down to 0.8 MB); `worker.js` fetches each from `web/models/` when it is first
chosen, which `scripts/build-web.sh` fills from the plugin's assets. In
headless Chromium on this PC, with both transformers playing, the drum part
generated at 72-158 times real time and the melodic one at 658 times; in Node
a 96-token chunk takes 110 ms (drums, about 4 bars) and 80 ms (melodic).
Phones will be slower; not tried on one.

### Keeping the state between chunks

The plugin starts every 64-token chunk from a fresh model state and replays the
last `num_tokens` tokens first, so each chunk costs a whole context of extra
work. At context 512 that would be 9 times the work of the new tokens.
`nn::embedded::Carry` gives a voice its own copy of the model and, when the
prompt is just the replay of that voice's last tokens, carries on from the
state instead. Any other prompt (a new phrase, Follow Input, a seed note)
replays as before. The plugin's Keep State switch (off by default) and
`plugin_eval --keep-state` turn it on. A test checks that carried chunks give
the same tokens as one long run.

`plugin_eval`, 128 samples each, plugin default sampling, replaying against
carrying the state:

| model | notes/abar | poly | rep1 | rep4 | stuck |
|---|---|---|---|---|---|
| drum LSTM (plugin) | 12.5 / 12.9 | 1.75 / 1.80 | 0.71 / 0.59 | 0.61 / 0.46 | 9% / 7% |
| drum transformer (plugin) | 14.4 / 15.4 | 1.66 / 1.70 | 0.51 / 0.51 | 0.35 / 0.37 | 4% / 2% |
| melodic LSTM (plugin) | 8.9 / 8.7 | 2.34 / 2.35 | 0.17 / 0.16 | 0.08 / 0.07 | 0% / 1% |
| melodic transformer (plugin) | 11.8 / 12.5 | 2.40 / 2.41 | 0.07 / 0.06 | 0.02 / 0.02 | 1% / 1% |
| drum transformer with time heads | 13.2 / 13.6 | 1.64 / 1.65 | 0.76 / 0.73 | 0.59 / 0.58 | 3% / 4% |

Most differences are within sampling noise (about 0.05 in repetition). The
drum LSTM is the exception: with its state running on it repeats bars less
(0.59 against 0.71, the data has 0.65). The whole comparison took 11 s carried
against 17 s replayed at context 64. In the test host (`keep` scenario, seven
seeds) the plugin sent 2,923 notes with Keep State on and 2,962 with it off,
each seed going either way. Not yet tried in a DAW.

## The melodic LSTM with context 128 (31 December 2026)

The plugin and the browser version now use the 112-unit melodic LSTM trained at context
128 instead of 64 (`data/melodic20k/lstm112-c128`, 100,000 steps, one seed each). It has the
same size and speed. The loss on tokens 129-512 was already 1.064 against 1.098, see "Longer
context, and bigger transformers". `plugin_eval`, 256 samples each with Keep State on:

| melodic LSTM | sampling | notes/abar | poly | rep1 | stuck | pitches | key |
|---|---|---|---|---|---|---|---|
| context 64 (was in the plugin) | default | 8.4 | 2.33 | 0.17 | 1% | 21 | 0.91 |
| context 128 | default | 6.6 | 1.99 | 0.18 | 1% | 20 | 0.92 |
| context 64 | steady | 11.4 | 2.97 | 0.45 | 6% | 14 | 0.97 |
| context 128 | steady | 7.3 | 2.63 | 0.49 | 6% | 12 | 0.99 |
| data | | 7.3 | 1.34 | 0.08 | 1% | 15 | 0.97 |

It plays fewer notes at once, though still more than real parts. At the default sampling it is
a little sparser than the data where the old one was busier.

The rules behind Accompany use this model too. Over 200 songs (`accompany_eval --lstm`) its
chords strike 10.9-11.7 notes a bar live against 14.6-15.4 before and 10.8 in real songs, and
8.7-9.2 against 11.9-13.6 in a loop. Fit is the same or 0.01 lower, and AUC 0.01-0.03 lower.
Bass is closer to real parts (5.4-5.7 notes a bar from 5.9-6.1, real 4.3). Melody over
a bass goes up live, 6.4 to 7.4, and over chords in a loop, 6.3 to 8.1. Nobody has compared
them by ear yet.
