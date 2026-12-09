# Density infill

The plugin's **Density** control makes generated lines denser. It used to fill
gaps with short notes on a fixed pentatonic offset sequence. That's replaced by
`src/infill.rs` (`sp_midi::infill::Infill`), one instance per stacked voice.

## What it does

- **Timing: Euclidean rhythms on the line's own grid.** A gap with `n` free
  16th slots gets `k = round(strength · n)` onsets spread as evenly as possible
  (slot `i` is an onset when `(i + r)·k mod n < k`). The rotation `r` is the one
  whose onsets carry the most metric weight (bar 4, half bar 3, beat 2, 8th 1,
  16th 0). The grid follows the line's phase, estimated from a slowly decaying
  histogram of onsets modulo a 16th, so a stream that starts a few ticks late
  is filled on *its* grid. Deterministic: identical gaps get identical fills.
- **Pitch: passing tones in the line's own pitch set.** The j-th of m fills
  aims at `p0 + (p1 − p0)·j/(m+1)`, linear between the notes either side of
  the gap, snapped to the nearest pitch whose class is in the line's empirical
  scale: an exponentially decayed pitch-class histogram, classes above 15% of
  the strongest. Ties go to the smaller move. No key or scale is assumed.
- **Drums** (a voice on MIDI channel 10): ghost hits at 0.6× the piece's
  usual velocity, chosen by role: the most used timekeeper (hats, ride,
  shakers), else a snare (classic ghost notes), else any non-kick piece;
  never a kick. Gaps are measured between onsets, since drum note lengths
  carry no meaning.
- **Velocity:** fills at 0.6× their neighbours' mean (ghost level); split
  repeats keep the original velocity.
- **Long notes** (melodic) repeat at power-of-two grid lengths, from a quarter
  at low strength down to a 16th.
- Strength 0 passes everything through unchanged.

## Old vs new on real tracks

`cargo run --release --example infill_eval -- DIR [--drums]` runs both on
Lakh-sample tracks. "On grid" is the share of added notes on the track's own
16th grid; "in set" is the share whose pitch class (melodic) or pitch (drums)
is among the track's 7 (melodic) or 3 (drum) most used ones; "clamped" is the
share at the old filler's pitch limits (36 or 84).

300 melodic tracks (source: grid 0.51, repetition 0.13 / 0.23):

| infill | strength | notes added | on grid | in set | clamped | mean jump | result grid | rep. lag 1 / 4 |
|---|---|---|---|---|---|---|---|---|
| old | 0.5 | 78% | 0.24 | 0.80 | **0.51** | 5.4 st | 0.41 | 0.07 / 0.11 |
| new | 0.5 | 102% | **0.67** | **0.90** | 0.02 | **4.6 st** | **0.67** | 0.35 / 0.31 |

54 drum tracks (source: grid 0.86, repetition 0.68 / 0.70):

| infill | strength | notes added | on grid | in set | result grid | rep. lag 1 / 4 |
|---|---|---|---|---|---|---|
| old | 0.5 | 26% | 0.31 | 0.40 | 0.75 | 0.48 / 0.49 |
| new | 0.5 | 26% | **0.89** | **0.88** | **0.87** | **0.74 / 0.75** |

16 generated drum samples (candle + phase, seed 42, 10k steps; source 10.6 notes per
active bar against 18.8 in the data, repetition 0.66 / 0.58):

| infill | strength | notes added | on grid | in set | result grid | rep. lag 1 / 4 |
|---|---|---|---|---|---|---|
| old | 0.5 | 24% | 0.17 | 0.64 | 0.76 | 0.59 / 0.51 |
| new | 0.5 | 29% | **0.99** | **0.87** | **0.92** | **0.67 / 0.57** |

- The old filler added each offset to the previous *filler*, so pitch climbed
  until clamped: half its melodic fills sat on note 84 or 36. On drums it
  wandered across the kit (only 40% of fills on the track's main pieces) and
  broke the groove's repetition (0.68 → 0.48).
- The new infill keeps fills on the track's grid and in its pitch set, makes
  smaller melodic moves, and keeps drum repetition intact.
- The first drum version ghosted the most used piece. In one model's samples
  that was the kick (44% of notes; other models sit at 13-17%, data 15% for
  notes 35+36), and ghost kicks sound wrong. Hence the role order.
- New melodic fills raise repetition (0.13 → 0.35): identical gaps get
  identical fills. That's the intended regularity, but at high strength it
  can sound mechanical. A small seeded rotation per bar is an option if so.
- Melodic tracks in Lakh are often unquantized (source grid 0.51), which caps
  the achievable grid share.
