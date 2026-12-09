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
- Position styles (`extract --positions`):
  - `beat-sub-dense` (default): `B{beat}` for every beat, even empty ones,
    then `S{slot}` within the beat on a grid of `positions_per_quarter`
    (default 12: 16ths, 16th triplets, 8th triplets). Beats must be
    consecutive and a bar closes only after its last beat, so beats can't be
    skipped.
  - `beat-sub`: `B{beat}` only when a beat has notes.
  - `flat`: one `P{k}` per slot in the bar.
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
channel 10), the same 64×4×4 model, batch 8. Loss per note is the comparable
number, because the formats use different numbers of tokens per note.

| format | steps | loss/token | tokens/note | loss/note | gen notes/bar | polyphony | repeat lag 1 |
|---|---|---|---|---|---|---|---|
| event (drum lengths) | 600 | 1.30 | 3.38 | 4.40 | 15.0 | 1.34 | 0.35 |
| metric, flat `P0..P47` | 600 | 1.69 | 2.68 | 4.53 | 3.7 | 1.56 | 0.09 |
| metric, beat/sub | 600 | 1.22 | 2.88 | 3.52 | 8.9 | 1.66 | 0.24 |
| event (drum lengths) | 2000 | 0.64 | 3.38 | **2.16** | **12.8** | 1.60 | **0.53** |
| metric, beat/sub | 2000 | 0.86 | 2.88 | 2.46 | 10.6 | 1.69 | 0.33 |
| metric, beat/sub **dense** | 2000 | 0.84 | 2.88 | 2.42 | **17.8** | **1.57** | 0.49 |
| data | | | | | 20.7 | 1.59 | 0.92 |

- **Beat/sub learns faster early but loses by 2000 steps.** At 600 steps it
  was about 20% better per note. At 2000 steps the event format is about 12%
  better and generates fuller, more repetitive bars.
- Flat positions fail outright: the model has to learn "next slot" as
  arithmetic over 48 unrelated symbols, and jumps from `P0` to `P47`.
- Beat/sub models keep skipping beats (`B0 ... B2`) even at 2000 steps. Beat
  tokens are written only when a beat has notes, so the model has to work out
  which beat it is in from the last `B` token, possibly many tokens back.
- **Dense beats fix the skipping.** Every synthetic beat has notes, so dense
  and sparse beats give identical tokens and the same trained model; the dense
  row is the beat/sub weights sampled under the dense grammar. Notes per bar
  go from 10.6 to 17.8 (event 12.8, data 20.7), polyphony matches the data,
  and repetition is level with event. Event still predicts better per note.
- These are synthetic grooves: four patterns, very regular. LMD drums are more
  varied and may favour either format differently; the LMD comparison is
  still to run.

### On the Lakh sample

The formats see different data: `metric` skips non-4/4 files (80 of 405) and
folds the kit into 9 pieces, dropping other percussion (tambourine alone is 9%
of event-format notes). So loss per note isn't comparable across the formats
here; each model's output is compared with its own reference data
(candle core, 10000 steps, best sampling settings of a small sweep):

| format | gen notes/bar (data) | polyphony (data) | repeat lag 1 / 4 (data) |
|---|---|---|---|
| event | 13.2 (16.8) | 1.28 (1.96) | **0.56 / 0.47** (0.68 / 0.70) |
| metric, dense beats | 10.1 (12.6) | 1.71 (1.49) | 0.18 / 0.10 (0.78 / 0.82) |

On real drums the event format generates much more convincing grooves. The
metric samples often lock onto single-instrument patterns (snare only), which
are common in Lakh because many songs split the kit across tracks.

Reproduce with `scripts/compare-codecs.sh`. For now `event` stays the
default; `metric` is experimental.
