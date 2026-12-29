//! Performance codec: free timing and overlapping notes, for played music.
//!
//! ```text
//! <BOS> N60 V20 D14 N64 V18 D14 T3 N67 V22 D12 T96 T12 N72 V25 D16 <EOS>
//! ```
//!
//! * `T{k}` moves time on by `k` grid steps. It is the only thing that does, so
//!   a note can last past the next onset, which the event codec can't write.
//! * `N V D` is a note at the current time: pitch, velocity, length.
//! * A gap longer than the longest shift is written as longest shifts first,
//!   then the remainder. The grammar only allows a shift after the longest one,
//!   so every gap has a single spelling.
//! * Notes at the same time are in increasing pitch, so there are no doubles.
//!
//! There are no bars or beats. Files like MAESTRO's record when keys were
//! struck at a nominal 120 BPM, where a tick is about 5.2 ms.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::ops::Range;

use super::{
    Codec, CodecSpec, Grammar, MusicEvent, MusicEventKind, StreamDecoder, Vocab, BOS_ID, EOS_ID,
    PAD_ID,
};
use crate::midi::Note;
use crate::tokens::{duration_token, quantize_duration, DURATION_TICKS, NOTE_COUNT};

/// Layout version for checkpoints using this codec.
pub const VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PerformanceSpec {
    /// Normalized ticks per time step.
    pub grid_ticks: u32,
    /// Longest single shift, in steps.
    pub max_shift: u32,
    pub velocity_bins: u32,
}

impl PerformanceSpec {
    /// About 10 ms steps, shifts up to a second and 32 velocities at 120 BPM.
    pub fn piano() -> Self {
        Self {
            grid_ticks: 2,
            max_shift: 96,
            velocity_bins: 32,
        }
    }

    fn velocity_bin(&self, velocity: u8) -> usize {
        (u32::from(velocity.clamp(1, 127) - 1) * self.velocity_bins / 127) as usize
    }

    /// The middle of a bin.
    fn velocity_value(&self, bin: usize) -> u8 {
        let value = 1 + (bin as u32 * 2 + 1) * 127 / (2 * self.velocity_bins);
        value.min(127) as u8
    }
}

/// ID ranges of each token family.
#[derive(Clone, Debug)]
struct Layout {
    /// `T1..=T{max}`.
    shifts: Range<usize>,
    notes: Range<usize>,
    velocities: Range<usize>,
    durations: Range<usize>,
}

pub struct PerformanceCodec {
    spec: PerformanceSpec,
    vocab: Vocab,
    layout: Layout,
}

impl PerformanceCodec {
    pub fn new(spec: PerformanceSpec) -> Result<Self> {
        if spec.grid_ticks == 0 || spec.max_shift == 0 {
            bail!("grid_ticks and max_shift must be at least 1");
        }
        if !(1..=127).contains(&spec.velocity_bins) {
            bail!("velocity_bins must be 1-127");
        }
        let mut builder = Vocab::builder();
        let layout = Layout {
            shifts: builder.section((1..=spec.max_shift).map(|k| format!("T{k}"))),
            notes: builder.section((0..NOTE_COUNT).map(|n| format!("N{n}"))),
            velocities: builder.section((0..spec.velocity_bins).map(|v| format!("V{v}"))),
            durations: builder.section((0..DURATION_TICKS.len()).map(duration_token)),
        };
        Ok(Self {
            spec,
            vocab: builder.build(),
            layout,
        })
    }

    /// Length bucket for a note, kept short enough to end by the time the same
    /// key is struck again.
    fn length_bucket(ticks: u32, until_repeat: Option<u32>) -> usize {
        let (nearest, _, _) = quantize_duration(ticks.max(1));
        match until_repeat {
            Some(limit) if DURATION_TICKS[nearest] > limit => DURATION_TICKS
                .iter()
                .rposition(|&bucket| bucket <= limit)
                .unwrap_or(0),
            _ => nearest,
        }
    }
}

impl Codec for PerformanceCodec {
    fn spec(&self) -> CodecSpec {
        CodecSpec::Performance(self.spec.clone())
    }

    fn vocab(&self) -> &Vocab {
        &self.vocab
    }

    fn encode(&self, notes: &[Note]) -> Vec<usize> {
        let grid = self.spec.grid_ticks;
        // (step, note), one per pitch and step, the loudest if there are more.
        let mut sorted: Vec<(u32, Note)> = notes
            .iter()
            .filter(|note| note.duration > 0 && usize::from(note.pitch) < NOTE_COUNT)
            .map(|note| ((note.onset + grid / 2) / grid, *note))
            .collect();
        sorted.sort_by_key(|(step, note)| (*step, note.pitch, std::cmp::Reverse(note.velocity)));
        sorted.dedup_by_key(|(step, note)| (*step, note.pitch));

        // Ticks from each note to the next one on the same key.
        let mut until_repeat = vec![None; sorted.len()];
        let mut next_on_key = [None; NOTE_COUNT];
        for (index, (step, note)) in sorted.iter().enumerate().rev() {
            let next: &mut Option<u32> = &mut next_on_key[usize::from(note.pitch)];
            until_repeat[index] = next.map(|next| (next - step) * grid);
            *next = Some(*step);
        }

        let mut tokens = vec![BOS_ID];
        let mut cursor = 0u32;
        for ((step, note), until_repeat) in sorted.iter().zip(until_repeat) {
            while cursor < *step {
                let shift = (step - cursor).min(self.spec.max_shift);
                tokens.push(self.layout.shifts.start + shift as usize - 1);
                cursor += shift;
            }
            tokens.push(self.layout.notes.start + usize::from(note.pitch));
            tokens.push(self.layout.velocities.start + self.spec.velocity_bin(note.velocity));
            tokens.push(
                self.layout.durations.start + Self::length_bucket(note.duration, until_repeat),
            );
        }
        tokens.push(EOS_ID);
        tokens
    }

    fn grammar(&self) -> Box<dyn Grammar> {
        Box::new(PerformanceGrammar {
            layout: self.layout.clone(),
            state: State::Ended,
            lowest: 0,
        })
    }

    fn stream_decoder(&self) -> Box<dyn StreamDecoder> {
        Box::new(PerformanceDecoder {
            spec: self.spec.clone(),
            layout: self.layout.clone(),
            tick: 0,
            pending: None,
        })
    }

    fn time_shift(&self, token: usize) -> Option<u32> {
        let shifts = &self.layout.shifts;
        shifts
            .contains(&token)
            .then(|| (token - shifts.start + 1) as u32 * self.spec.grid_ticks)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// Before a stream, or after `<EOS>`.
    Ended,
    Started,
    /// After a shift; `longest` if another may follow.
    Shifted {
        longest: bool,
    },
    Pitch,
    Velocity,
    /// After a complete note.
    Note,
}

struct PerformanceGrammar {
    layout: Layout,
    state: State,
    /// Lowest pitch still allowed at the current time.
    lowest: usize,
}

impl Grammar for PerformanceGrammar {
    fn allowed(&self, token: usize) -> bool {
        let layout = &self.layout;
        let shift = layout.shifts.contains(&token);
        let note = layout.notes.contains(&token) && token - layout.notes.start >= self.lowest;
        match self.state {
            State::Ended => token == BOS_ID,
            State::Started => shift || note,
            State::Shifted { longest } => note || (longest && shift),
            State::Pitch => layout.velocities.contains(&token),
            State::Velocity => layout.durations.contains(&token),
            State::Note => shift || note || token == EOS_ID,
        }
    }

    // Follows any token, allowed or not, because a replayed context can start
    // in the middle of a note.
    fn push(&mut self, token: usize) {
        let layout = &self.layout;
        self.state = match token {
            BOS_ID => {
                self.lowest = 0;
                State::Started
            }
            EOS_ID => {
                self.lowest = 0;
                State::Ended
            }
            PAD_ID => return,
            _ if layout.shifts.contains(&token) => {
                self.lowest = 0;
                State::Shifted {
                    longest: token + 1 == layout.shifts.end,
                }
            }
            _ if layout.notes.contains(&token) => {
                self.lowest = token - layout.notes.start + 1;
                State::Pitch
            }
            _ if layout.velocities.contains(&token) => State::Velocity,
            _ if layout.durations.contains(&token) => State::Note,
            _ => return,
        };
    }
}

struct PerformanceDecoder {
    spec: PerformanceSpec,
    layout: Layout,
    tick: u64,
    /// Pitch and, once read, velocity of the note being spelled.
    pending: Option<(u8, Option<u8>)>,
}

impl StreamDecoder for PerformanceDecoder {
    fn push(&mut self, token: usize, out: &mut Vec<MusicEvent>) {
        let layout = &self.layout;
        let pending = self.pending.take();
        if token == BOS_ID {
            self.tick = 0;
        } else if token == EOS_ID {
            out.push(MusicEvent {
                tick: self.tick,
                kind: MusicEventKind::Restart,
            });
            self.tick = 0;
        } else if layout.shifts.contains(&token) {
            let steps = (token - layout.shifts.start + 1) as u64;
            self.tick += steps * u64::from(self.spec.grid_ticks);
        } else if layout.notes.contains(&token) {
            self.pending = Some(((token - layout.notes.start) as u8, None));
        } else if layout.velocities.contains(&token) {
            if let Some((pitch, None)) = pending {
                let velocity = self.spec.velocity_value(token - layout.velocities.start);
                self.pending = Some((pitch, Some(velocity)));
            }
        } else if layout.durations.contains(&token) {
            if let Some((pitch, Some(velocity))) = pending {
                let ticks = DURATION_TICKS[token - layout.durations.start];
                out.push(MusicEvent {
                    tick: self.tick,
                    kind: MusicEventKind::NoteOn {
                        pitch,
                        velocity: f32::from(velocity) / 127.0,
                    },
                });
                out.push(MusicEvent {
                    tick: self.tick + u64::from(ticks),
                    kind: MusicEventKind::NoteOff { pitch },
                });
            }
        }
    }

    fn tick(&self) -> u64 {
        self.tick
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn codec() -> PerformanceCodec {
        PerformanceCodec::new(PerformanceSpec::piano()).unwrap()
    }

    fn note(onset: u32, pitch: u8, duration: u32, velocity: u8) -> Note {
        Note {
            onset,
            pitch,
            duration,
            velocity,
        }
    }

    #[test]
    fn overlapping_notes_keep_their_lengths() {
        let codec = codec();
        // A held bass note under a moving line.
        let notes = [
            note(0, 36, 384, 80),
            note(0, 60, 48, 70),
            note(48, 62, 48, 72),
            note(96, 64, 48, 74),
        ];
        let tokens = codec.encode(&notes);
        codec.validate(&tokens).unwrap();
        let back = codec.decode(&tokens);
        assert_eq!(back.len(), notes.len());
        for (a, b) in notes.iter().zip(&back) {
            assert_eq!(
                (a.onset, a.pitch, a.duration),
                (b.onset, b.pitch, b.duration)
            );
            assert!(a.velocity.abs_diff(b.velocity) <= 2);
        }
    }

    #[test]
    fn long_gaps_have_one_spelling() {
        let codec = codec();
        let tokens = codec.encode(&[note(0, 60, 24, 64), note(2 * 200, 60, 24, 64)]);
        assert_eq!(
            codec.render(&tokens),
            "<BOS> N60 V15 D8 T96 T96 T8 N60 V15 D8 <EOS>"
        );
        codec.validate(&tokens).unwrap();
        for bad in [
            "<BOS> N60 V15 D8 T8 T96 N60 V15 D8 <EOS>", // short shift first
            "<BOS> N60 V15 D8 N60 V15 D8 <EOS>",        // same key twice
            "<BOS> N64 V15 D8 N60 V15 D8 <EOS>",        // pitches going down
            "<BOS> N60 V15 D8 T8 <EOS>",                // time after the last note
            "<BOS> <EOS>",
        ] {
            let tokens = codec.parse(bad).unwrap();
            assert!(codec.validate(&tokens).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_repeated_key_is_released_before_it_is_struck_again() {
        let codec = codec();
        // 44 ticks is nearest to 48, which would run past the repeat at 46.
        let back = codec.decode(&codec.encode(&[note(0, 60, 44, 64), note(46, 60, 44, 64)]));
        assert_eq!(back[1].onset, 46);
        assert!(back[0].onset + back[0].duration <= back[1].onset);
    }

    #[test]
    fn every_reachable_state_allows_something() {
        let codec = codec();
        // The highest key leaves no higher note at the same time.
        let tokens = codec.parse("<BOS> N127 V0 D0 T96").unwrap();
        let mut grammar = codec.grammar();
        for token in tokens {
            assert!(grammar.allowed(token));
            grammar.push(token);
            assert!((0..codec.vocab().len()).any(|next| grammar.allowed(next)));
        }
    }

    #[test]
    fn velocities_round_trip_within_a_bin() {
        let spec = PerformanceSpec::piano();
        for velocity in 1..=127u8 {
            let bin = spec.velocity_bin(velocity);
            assert!(bin < 32);
            let value = spec.velocity_value(bin);
            assert!(value.abs_diff(velocity) <= 3, "{velocity} -> {value}");
            assert_eq!(spec.velocity_bin(value), bin);
        }
    }

    #[test]
    fn spec_round_trips_and_is_not_compatible_with_event() {
        let spec = codec().spec();
        let json = serde_json::to_string(&spec).unwrap();
        assert_eq!(serde_json::from_str::<CodecSpec>(&json).unwrap(), spec);
        assert!(spec.same_layout(&spec.clone()));
        assert!(!spec.same_layout(&CodecSpec::default()));
    }
}
