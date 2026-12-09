# Token formats (codecs)

All token layouts sit behind one interface in `src/codec/`. Training,
generation, validation and metrics use only this interface. The plugin still
uses the event format directly (see `improve-plan.md`, Phase 5).

## Interface

```rust
pub trait Codec {
    fn spec(&self) -> CodecSpec;          // serializable description
    fn vocab(&self) -> &Vocab;            // <BOS>=0, <EOS>=1, <PAD>=2, then codec symbols
    fn encode(&self, notes: &[Note]) -> Vec<usize>;
    fn grammar(&self) -> Box<dyn Grammar>;             // stateful sampling mask
    fn stream_decoder(&self) -> Box<dyn StreamDecoder>; // tokens -> timed events
    // derived: validate(), decode(), render(), parse()
}
```

`validate` and `decode` are built from the grammar and the stream decoder, so
"valid" means the same thing at extraction, at sampling and at playback.

### Where the codec is recorded

- `extract --codec ...` writes `codec.json` into the token directory.
  `split-validation` copies it to the train and validation directories.
- `train` builds the model config from the tokens' `codec.json` and stores it
  in the checkpoint's `.json` (`"codec": {...}`).
- `train`/`evaluate` refuse tokens whose layout differs from the checkpoint's.
  `extract` refuses to add a different layout to a directory that already has
  tokens.
- Directories and checkpoints from before codecs existed have no `codec` and
  read as the event codec.

## `event` (vocab v3)

`[S] N V D` notes and exact `R D` rests; `S` marks a note that starts with the
next one. Time advances by durations. See `tokenizer.md`. With
`--channels drums`, a hit's `D` is the time to the next hit.

## `metric` (layout v1)

```text
<BOS> Bar B0 S0 Kick V6 HatClosed V4 S6 HatClosed V3 B1 S0 Snare V6 ... Bar ... <EOS>
```

- `Bar` starts a bar (fixed `beats_per_bar` quarters; extraction skips files
  whose time signatures differ and counts them in `files_wrong_meter`).
- Position style `beat_sub` (default): `B{beat}` when the beat changes, then
  `S{slot}` within the beat on a grid of `positions_per_quarter` (default 12:
  16ths, 16th triplets, 8th triplets). Style `flat` uses one `P{k}` per slot
  in the bar instead.
- Notes at a slot are `N V [D]`, with pitch indices strictly ascending, so
  simultaneous hits are explicit and duplicates are impossible.
- Drums (`--channels drums --codec metric`): GM kit reduced to 9 classes
  (`Kick Snare HatClosed HatOpen TomLow TomMid TomHigh Crash Ride`), no `D`,
  fixed 16th hit length. Other percussion is dropped.
- Melodic (`--codec metric` without drums): pitches `N0..N127` with `D`.
- The grammar enforces increasing beats and slots in a bar, so sampled output
  can't go back in time. `<EOS>` restarts on the next bar line.

## Comparison on synthetic drums

300 synthetic two-track files (four groove families plus fills, drums on
channel 10), the same 64×4×4 model, 600 steps, batch 8.

| format | tokens/note | held-out loss/token | loss/note | generated notes/bar | polyphony |
|---|---|---|---|---|---|
| event (drum lengths) | 3.38 | 1.30 | 4.40 | 15.0 | 1.34 |
| metric, flat `P0..P47` | 2.68 | 1.69 | 4.53 | 3.7 | 1.56 |
| metric, beat/sub | 2.88 | 1.22 | **3.52** | 8.9 | **1.66** |
| data | | | | 20.7 | 1.59 |

- Loss per note is the comparable number (formats differ in tokens per note).
  Beat/sub is about 20% better than event at equal budget.
- Flat positions fail: the model has to learn "next slot" as arithmetic over
  48 unrelated symbols, and generates bars that jump from `P0` to `P47`.
- At 600 steps (about one pass over the data) every format under-fills bars:
  the beat/sub model still loses track of the beat and skips beats 2-3.

Reproduce with `scripts/compare-codecs.sh`.
