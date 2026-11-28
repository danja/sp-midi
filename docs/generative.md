# Generative Harness

## Purpose

Turn a trained checkpoint into audible output, and later into something a VST
plugin can call at runtime. The near-term goal is a CLI; the hypothetical long
term goal is real-time generation inside a plugin, as stated in
[init.md](init.md).

## Interface

`sp-midi generate` takes:

* `--checkpoint` — trained `TrainingState`; the matching `model.json` sidecar
  supplies hyperparameters and vocabulary version.
* `--prompt` — canonical token string from [tokenizer.md](tokenizer.md)
  (default `<BOS>`).
* `--count`, `--temperature`, `--seed` — generation controls passed to
  femtoGPT's `infer`.

Output: a MIDI file written with `midly`'s `Smf` writer (the same crate used
for parsing in [data-prep.md](data-prep.md)) plus a plain token stream for
debugging. Fixed seeds must produce identical output so regressions can be
compared.

## Flow

1. Load and validate checkpoint metadata: hyperparameter and vocabulary
   versions must match.
2. Encode the prompt into `Vec<usize>`; reject unknown symbols.
3. Call `infer` with a callback that forwards each generated token immediately
   to the decoder. Streaming at this boundary is deliberate: the same callback
   can later feed a plugin or audio thread rather than a file writer.
4. Repair the raw token IDs into valid `(note|rest, duration)` pairs, decode to
   event arrays, map quantized ticks back to MIDI timing, and write the file.
   A truly grammar-constrained sampler would make this repair unnecessary; see
   below.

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
  --count 100 --temperature 0.5 --output data/dev/sample.tok
```

This writes both `sample.tok` and `sample.mid`. The MIDI is a single track at
96 PPQ, built with `midly`'s `Smf` writer and verified by re-parsing it in a
unit test.

Raw femtoGPT sampling is **not grammar-aware**: an untrained 5-step model
produced 20 tokens of which 8 had to be dropped before decoding. `repair_tokens`
keeps only complete pairs, so output is always valid but musically degraded
until the model learns the grammar. Constrained/logit-masked sampling remains
future work and may require patching femtoGPT.

## Open questions

* Whether multiple tracks/instruments are written to the output file.
* Stop conditions: `<EOS>`, token count, or both.
* Acceptable temperature range for musical output, and whether to expose
  top-k/top-p sampling (femtoGPT currently offers temperature only).
* Grammar-constrained sampling to avoid the repair pass.
