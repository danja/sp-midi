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
  preparation. The initial duration table is the tick multiples
  `1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192` (from a 96th note
  to two whole notes); values outside the table round to the nearest bucket,
  with overflow logged. Revise the table once the extraction histograms exist.
* Keep the full MIDI pitch range 0..127 initially. With 15 shared duration
  buckets plus rest and three specials, the vocabulary is exactly 147 symbols —
  small enough for femtoGPT's embedding table.
* Emit **one stream per non-empty track**, not one merged stream per song.
  Tracks with no notes are dropped. This keeps polyphony within a track
  well-defined; merging across instruments remains an open question.

## Proposed alphabet

| Symbol class | Example | Notes |
| --- | --- | --- |
| Note | `N60` | MIDI pitch 0..127; range may be narrowed after statistics. |
| Note duration | `D3` | Index into a fixed table of tick durations. |
| Silence | `R` | Begins a rest/run of silence. |
| Silence duration | `D2` | Uses the same duration bucket table as notes, pending evaluation. |
| Special | `<BOS>`, `<EOS>`, `<PAD>` | Boundary and fixed-context padding; IDs reserved. |

A canonical stream therefore looks like
`<BOS> N60 D3 R D1 N64 D2 <EOS>`. The ID order is currently defined in
`src/tokens.rs` (specials, rest, notes 0..127, duration buckets 0..14). A
serialized, versioned config must accompany checkpoints before training starts;
a checkpoint will be invalid if the vocabulary version differs.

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
147-symbol `vocabulary()`, and `quantize_duration()`. `cargo run --release --
validate` decodes every emitted stream; all 5,039 dev streams passed. Decoded
timing is approximate because durations were quantized, so exact note-for-note
round trips are not expected — grammatical validity is.

## Open questions

* Is velocity worth a small set of dynamic symbols, or does it stay discarded?
* Do we need separate drum/note symbols, or is one unified pitch range enough?
* Should tracks be merged into one song-level stream for generation?
