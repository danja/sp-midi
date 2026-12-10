# Generative Harness

## Purpose

Turn a trained checkpoint into audible output, and later into something a VST
plugin can call at runtime. The near-term goal is a CLI; the hypothetical long
term goal is real-time generation inside a plugin, as stated in
[init.md](init.md).

## Interface

`sp-midi generate` takes:

* `--checkpoint`: a trained checkpoint of either core. The matching `.json`
  sidecar supplies the hyperparameters, token format and core.
* `--prompt`: a canonical token string from [tokenizer.md](tokenizer.md)
  (default `<BOS>`).
* `--count`, `--temperature`, `--top-k`, `--top-p`, `--repetition-penalty`,
  `--seed`: controls for the grammar-aware sampler in `sp_midi::runtime`,
  the same one the plugin uses. `--density` caps note and rest lengths while
  sampling (see [density.md](density.md)).

Output: a MIDI file written with `midly`'s `Smf` writer (the same crate used
for parsing in [data-prep.md](data-prep.md)) plus a plain token stream for
debugging. Fixed seeds must produce identical output so regressions can be
compared.

## Flow

1. Load and validate checkpoint metadata: hyperparameter and vocabulary
   versions must match.
2. Encode the prompt into `Vec<usize>`; reject unknown symbols.
3. Call `infer_with_sampler` with a grammar-aware top-k/top-p sampler. The
   sampler masks tokens that would break the `N V D` / `R D` grammar and applies
   a repetition penalty. Streaming at this boundary is deliberate: the same
   callback can later feed a plugin or audio thread rather than a file writer.
4. Repair the raw token IDs into valid `N V D` / `R D` events as a safety net,
   decode to event arrays, map quantized ticks/velocities back to MIDI, and write
   the file.

## Quality checks

* Round-trip a known source file: tokens → events → tokens must be stable.
* Generate with a fixed seed after each training checkpoint and keep the
  outputs as regression fixtures.
* Manually listen to samples; check for malformed MIDI, stuck notes, and
  runaway repetition.

## Real-time / VST considerations

The hypothetical objective is a small, performant model wrapped in a VST
plugin and used live. Generation is token-by-token with a fixed context, which
is a good fit for incremental output, but fixed context also means bounded
musical memory. Before attempting a plugin:

* benchmark tokens/second on the target hardware;
* decide how the plugin supplies a prompt (live notes, preset, or silence);
* decide how generation keeps up with playback (background thread, buffer, or
  scheduled note events);
* choose a plugin framework and confirm it can host the Rust model.

This is explicitly a later phase: get the CLI path working first.

## Current implementation

```sh
cargo run --release -- generate --checkpoint data/dev/model.bin \
  --count 100 --temperature 0.95 --top-k 40 --top-p 0.92 \
  --repetition-penalty 1.08 --output data/dev/sample.tok
```

This writes both `sample.tok` and `sample.mid`. The MIDI is a single track at
96 PPQ, built with `midly`'s `Smf` writer and verified by re-parsing it in a
unit test.

Both the CLI and the live plugin use the vendored femtoGPT fork's
`infer_with_sampler` with the same grammar mask, top-k/top-p, and repetition
penalty. `repair_tokens` remains as a safety net, but the grammar mask makes
most invalid pairs impossible.

## Evaluation of the `dev-1500` samples

Generating 100 tokens at temperatures `0.3`, `0.5`, and `0.8` from the
1,500-step checkpoint produced 102 repaired tokens (50 note/rest pairs) each.
None of the generations printed a “Dropped …” message, so every emitted event
already formed a valid pair. All three streams decoded and validated; the
rendered MIDI files contain 13, 29, and 35 notes respectively.

| Temperature | Notes | Rests | Distinct pitches | Distinct durations | Longest exact repeat |
| --- | --- | --- | --- | --- | --- |
| 0.3 | 13 | 37 | 2 | 3 | 4 |
| 0.5 | 29 | 21 | 9 | 5 | 3 |
| 0.8 | 35 | 15 | 21 | 8 | 1 |

The samples are structurally valid but not musically convincing: pitches
cluster around N38/N42/N60/N62, durations around D8/D10, and low-temperature
output still has long runs of identical rests. Higher temperature increases
variety at the cost of occasional tiny durations (`D0`). This supports the
conclusion that the model learned the token grammar and common values, but it
does not address phrasing or harmony.

The held-out retrain (`dev-1500-holdout`) produced even more rest-heavy output:

| Temperature | Notes | Rests | Distinct pitches | Longest exact repeat |
| --- | --- | --- | --- | --- |
| 0.3 | 0 | 50 | 0 | 19 |
| 0.5 | 10 | 40 | 3 | 4 |
| 0.8 | 27 | 23 | 17 | 2 |

No generation in either run dropped malformed tokens, but at temperature 0.3
the held-out model emitted nothing but rests. That is grammatically valid and
musically useless, and it reinforces that loss alone is a poor selection
metric.

Selecting the best checkpoint by held-out loss (`dev-1500-holdout-best`, step
1491) changed the numbers only slightly:

| Temperature | Notes | Rests | Distinct pitches | Longest exact repeat |
| --- | --- | --- | --- | --- |
| 0.3 | 0 | 50 | 0 | 21 |
| 0.5 | 14 | 36 | 6 | 4 |
| 0.8 | 37 | 13 | 19 | 2 |

The best checkpoint still collapses to pure rests at temperature 0.3. Grammar
constraints, a larger model, or a different tokenisation are needed before
trusting low-temperature output; held-out loss alone does not fix it.

## Legacy note: temperature used to be a CDF cutoff

Inspecting femtoGPT's `select` reveals that `--temperature` was the upper bound
of a uniform draw used against the *cumulative* probability distribution after
sorting tokens by `(probability * 1000) as usize`. It is not the usual
logits-dividing temperature. Values below 1 truncated the distribution: at
`0.3` only the very top token(s) could win, which is why earlier trained models
emitted nothing but rests. Values above 1 could exceed the total probability mass
and trigger an upstream `panic!()`.

The CLI and training in-run samples now use normal softmax temperature with
grammar-aware top-k/top-p sampling via `infer_with_sampler`. The historical
sections below keep their original CDF-cutoff results for comparison.

From the `dev5-7500` best checkpoint (step 7,482), raising temperature fixes
the rest collapse:

| Temperature | Notes | Rests | Distinct pitches | Distinct durations | Longest exact repeat |
| --- | --- | --- | --- | --- | --- |
| 0.3 | 0 | 50 | 0 | 2 | 19 |
| 0.5 | 35 | 15 | 9 | 5 | 2 |
| 0.8 | 34 | 16 | 17 | 7 | 2 |
| 0.9 | 46 | 4 | 26 | 6 | 1 |
| 1.0 | 45 | 5 | 28 | 9 | 2 |

These are still short, repetitive fragments rather than music, but the low-
temperature pathology was largely a parameter-interpretation mistake. Proper
top-k/top-p or grammar-constrained sampling requires access to raw logits;
that is now available through the local `infer_with_sampler` fork used by the
plugin.

The 10k-file model (`dev10-15000`, best checkpoint) kept the higher-temperature
note density while improving variety:

| Temperature | Notes | Rests | Distinct pitches | Distinct durations | Longest exact repeat |
| --- | --- | --- | --- | --- | --- |
| 0.8 | 36 | 14 | 17 | 5 | 2 |
| 0.95 | 36 | 14 | 24 | 10 | 1 |
| 1.0 | 47 | 3 | 23 | 6 | 1 |

The temperature-1.0 sample is 47 notes over 23 pitches with no repeated pair,
which was the most varied output at the 10k stage, though still a short
fragment.

The 25k-file model (`dev25-37000`, best checkpoint) kept that diversity at high
temperature but introduced a new failure mode at `0.8`:

| Temperature | Notes | Rests | Distinct pitches | Distinct durations | Longest exact repeat |
| --- | --- | --- | --- | --- | --- |
| 0.8 | 50 | 0 | 11 | 2 | 16 |
| 0.95 | 39 | 11 | 19 | 8 | 1 |
| 1.0 | 42 | 8 | 23 | 9 | 1 |

At `0.8` the model collapsed into a long run of one pitch (`N59` appeared 24
times) with no rests and only two durations. With a lower held-out loss comes a
sharper distribution, so the CDF cutoff at `0.8` now traps sampling in the top
token(s). At `0.95`/`1.0` the output remains varied (23 pitches, nine durations,
no repeated pair), reinforcing that upstream temperature interpretation matters
as much as model quality. All samples still decode to valid MIDI.

## Samples from the `dev50-75000` checkpoint

The 50k model has the lowest held-out loss so far (`1.6332`), but the three
fixed-seed samples are not uniformly better musically:

| Temperature | Notes | Rests | Distinct pitches | Distinct durations | Longest exact repeat |
| --- | --- | --- | --- | --- | --- |
| 0.8 | 49 | 1 | 5 | 1 | 33 |
| 0.95 | 48 | 2 | 18 | 6 | 1 |
| 1.0 | 48 | 2 | 20 | 5 | 3 |

At `0.8` the model collapses into 33 identical `N85 D10` pairs. `0.95` avoids
exact repeats and is comparable to the 25k sample, but its pitches stay in a
narrower range (37-70 versus 30-82). `1.0` has 20 pitches but several repeated
pairs. A three-seed probe at the plugin's default `0.95` was similarly mixed:
distinct-pitch counts were 5/11/2 for the 50k model versus 16/22/5 for the 25k
model, with the 50k model producing one 40-pitch run. In short, cross-entropy
improved reliably, but sample diversity did not.

For that reason the live plugin in [runtime.md](runtime.md) still embeds the
25k checkpoint. To swap it, export the 50k weights with
`sp-midi strip-checkpoint` and rebuild; the transport is checkpoint-independent.
The plugin now also offers `Density` and `Voice Stack` as post-processing /
layering controls, which make the output perceptibly fuller without changing the
model; they do not create new pitches or fix repetition. Grammar-constrained
sampling or a different loss remains the real fix for collapse, not simply more
data. The plugin now uses grammar-masked top-k/top-p sampling with a modest
repetition penalty; the CLI's legacy CDF-cutoff results below remain unchanged.

## Size and real-time performance

The small production model (all dev runs) has **218,259 parameters**: ~0.83 MB
of f32 weights, a 2.6 MB checkpoint because AdamW's momentum/velocity tensors
are serialized with it, and a 2.4 MB release binary. Generation peaks at
**~19 MB RSS**; the model is tiny by modern standards.

Measured on this 8-core CPU with the `dev25-37000` best checkpoint:

| Requested tokens | Wall time | Tokens/s | Music at 120 BPM | Real-time factor |
| --- | --- | --- | --- | --- |
| 100 | 1.53 s | ~67 | 3.1 s | 2.0× |
| 1,000 | 15.07 s | ~66 | 41.5 s | 2.8× |
| 5,000 | 74.73 s | ~67 | 516.5 s | **6.9×** |

Throughput is stable at ~15 ms/token; the longer sample shifts toward longer
duration buckets, which is why its real-time factor is higher. An abandoned
larger checkpoint (context 128, embedding 128, 6 layers) managed only ~7.6
tokens/s and 102 MB RSS, so the small model is the only viable CPU option here.

Conclusion: **generation is fast enough for real-time use** on this hardware,
with roughly 2-7× headroom depending on note density. `GPT::infer` has a
per-token callback, which the live plugin uses to stream tokens into the decoder
on a background thread; the CLI still collects the whole sequence before
writing `.tok`/`.mid`. Throughput is no longer the obstacle to a live
instrument: remaining work is musical quality and the new sampler's musical
effect; engine optimisation options are catalogued in [runtime.md](runtime.md).

## Open questions

* Whether multiple tracks/instruments are written to the output file.
* Stop conditions: `<EOS>`, token count, or both.
* Whether the shared grammar-aware sampler settings should be tuned per
  checkpoint, or exposed as presets.
* Whether the repetition penalty and nucleus settings improve musicality enough
  to justify replacing the 25k checkpoint.
* Real-time delivery via an RTP-MIDI server and VST3 client. See the
  investigation note in [runtime.md](runtime.md).
