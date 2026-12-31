# Tokenizer

## Purpose

Define the grammar that converts extracted track arrays into a flat token
sequence and back. The model works on integer token IDs, but the canonical on-disk
and human-readable representation is a **string** of tokens built from the
construction in [init.md](init.md):

```
((note, duration)(silence, duration))+
```

## Decisions

* Use an **explicit, versioned vocabulary** rather than inferring one from the
  corpus (as femtoGPT's `SimpleTokenizer` does). Token IDs must stay identical
  across runs, checkpoints, prompts, and generated output; a corpus-derived
  vocabulary would drift when the dataset changes.
* The tokenizer must be **invertible**: generated IDs decode to event arrays
  that can be rendered as MIDI by the [generative harness](generative.md).
* Each structural element is a single symbol from a small alphabet. Duration
  values are **quantized into named buckets**, not emitted as arbitrary
  numbers, so the vocabulary stays small enough for a tiny model.
* Normalize all timing to **96 ticks per quarter note** during data
  preparation. The duration table is the tick multiples
  `1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768,
  1024, 1536, 2048, 3072, 4096, 6144, 8192` (from a 96th note to ~85 quarter
  notes); values outside the table round to the nearest bucket, with overflow
  logged.
* Keep the full MIDI pitch range 0..127 and quantize MIDI velocity 1..127 into
  8 bins (`V0..V7`). With 128 notes, 8 velocities, 26 duration buckets, rest,
  the same-onset prefix `S` and three specials, the vocabulary is 167 symbols,
  small enough for a tiny model's embedding table.
* Emit **one stream per non-empty track**, not one merged stream per song.
  Tracks with no notes are dropped. This keeps polyphony within a track
  well-defined; merging across instruments remains an open question.

## Proposed alphabet

| Symbol class | Example | Notes |
| --- | --- | --- |
| Note | `N60` | MIDI pitch 0..127. |
| Velocity | `V6` | Quantized velocity bin 0..7 from MIDI velocity 1..127. |
| Duration | `D12` | Index into the fixed tick-duration table. |
| Rest | `R` | Begins a rest/run of silence; followed by a duration. |
| Same onset | `S` | Prefix: the following note starts at the cursor but does not advance it. |
| Special | `<BOS>`, `<EOS>`, `<PAD>` | Boundary and fixed-context padding; IDs reserved. |

A canonical stream therefore looks like
`<BOS> S N36 V6 D8 N42 V5 D8 R D8 N64 V5 D10 <EOS>`. Notes are encoded as
`N V D` triples; rests are encoded as `R D` pairs; both advance the cursor by
`D`. Notes sharing an onset are written as `S`-prefixed triples followed by one
plain triple (lowest pitch first), so they decode at exactly the same tick. The
ID order is defined in `src/tokens.rs` (specials, rest, notes 0..127,
velocities 0..7, duration buckets 0..25, then `S` as ID 166, so v2 IDs keep
their positions).

### Why v3

V2 had no way to say "at the same time": the encoder emitted chord notes one
after another, each advancing the decoder by its duration, and then reset its
own cursor to the true onset. Encoder and decoder disagreed from the first
chord onwards, so every simultaneous note pushed the rest of the track later.
A kick+hat / hat / kick+hat pattern at ticks 0, 0, 48, 96, 96 decoded as 0, 24,
72, 120, 144. V3 adds `S` and makes the encoder track the decoder's cursor
exactly. Rests are written exactly, as several `R D` pairs if needed
(72 = `R D11 R D5`), so quantization error in note lengths cannot accumulate
and long silences are no longer clamped. A
serialized, versioned config must accompany checkpoints before training starts;
a checkpoint will be invalid if the vocabulary/config version differs.

## Serialization rules

* Sort simultaneous events by onset, then by pitch (and channel/drum status if
  retained), so a polyphonic track has exactly one canonical string.
* Represent gaps between onsets as `(silence, duration)` events.
* Clamp or merge durations outside the bucket table; define and document the
  rounding rule. Never emit a symbol outside the vocabulary.
* Insert `<BOS>` at the start of each track stream and `<EOS>` at the end.
  Sequences longer than the model context are split for training (see
  [training.md](training.md)); that splitting is a harness concern, not a
  tokenization concern.

## Integration with femtoGPT

This is how the event format was fitted to femtoGPT, the first model core. The token
formats now sit behind the `Codec` trait ([codecs.md](codecs.md)), which every core
uses.

femtoGPT's `Tokenizer` trait is `vocab_size()`, `tokenize(&str) -> Vec<usize>`,
`untokenize(&[usize]) -> String`. Its `SimpleTokenizer` derives the vocabulary
from corpus characters, so it is unsuitable here. Implement a local
`MidiTokenizer` that satisfies the same shape using the fixed symbol table
instead. Note that the model APIs only need `Vec<usize>`: `train_cpu` takes a
`&[usize]` dataset and `infer` takes `&[usize]` prompt tokens, so the
`Tokenizer` trait is convenience, not a hard requirement.

Invariants to test:

* `untokenize(tokenize(s)) == s` for every canonical string.
* Every emitted ID is `< vocab_size()`; ID 0 is reserved and never generated
  as arbitrary data.
* Decoding a generated stream never yields an unknown symbol or an unterminated
  `(note|silence, duration)` pair.

## Current implementation

`src/tokens.rs` provides `encode_stream(&[Note])` and `decode_stream(&str)`, the
167-symbol `vocabulary()`, velocity quantization, and `quantize_duration()`.
`VOCAB_VERSION` is 3 in `src/model.rs`. V1 wrote notes as `N D`, v2 as `N V D`, and
v3 added the same-onset prefix `S`. Checkpoints and token streams from different
versions can't be mixed.

`cargo run --release -- validate` decodes every emitted stream. Decoded timing
and velocity are approximate because durations and velocities were quantized, so
exact note-for-note round trips are not expected. Grammatical validity is.

## Open questions

* Drums currently share the pitch range (GM drum map on channel 10) and are
  trained as a separate corpus (`extract --channels drums`); a shared model
  would need a drum/melodic marker token.
* Should tracks be merged into one song-level stream for generation?
* Is 8 velocity bins enough, or should dynamics get a finer/coarser table after
  listening tests?
