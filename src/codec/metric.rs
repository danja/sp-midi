//! Metric codec: bar lines and in-bar positions instead of running durations.
//!
//! ```text
//! beat_sub: <BOS> Bar B0 S0 Kick V6 HatClosed V4 S6 HatClosed V3 B1 S0 Snare V6 ... Bar ... <EOS>
//! flat:     <BOS> Bar P0 Kick V6 HatClosed V4 P6 HatClosed V3 P12 Snare V6 ... Bar ... <EOS>
//! ```
//!
//! * `Bar` starts the next bar. Time only moves through bar and position
//!   tokens, so the model always knows where it is in the bar.
//! * Position is either one `P{k}` token per grid slot in the bar (`flat`), or
//!   a beat `B{j}` (written when the beat changes) plus a slot within the beat
//!   `S{k}` (`beat_sub`). The beat/sub split repeats the same small pattern
//!   every beat, which a small model learns much faster than 48 unrelated
//!   position symbols. Positions strictly increase within a bar.
//! * Each position holds one or more notes `N V [D]` with strictly increasing
//!   pitch index, so simultaneous hits are explicit and a duplicate hit can't
//!   be written or sampled.
//! * `D` (note length) is only present when `durations` is on; drum hits get a
//!   fixed length.
//!
//! Meter is fixed per codec (`beats_per_bar` quarter notes); extraction skips
//! files whose time signatures don't match.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::ops::Range;

use super::{
    Codec, CodecSpec, Grammar, MusicEvent, MusicEventKind, PitchMap, StreamDecoder, Vocab, BOS_ID,
    EOS_ID,
};
use crate::midi::Note;
use crate::tokens::{
    duration_token, quantize_duration, quantize_velocity, velocity_bin_value, DURATION_TICKS,
    TICKS_PER_QUARTER, VELOCITY_BINS,
};

/// Layout version for checkpoints using this codec.
pub const VERSION: u32 = 1;

/// Length of a drum hit when the codec has no durations.
const HIT_TICKS: u64 = (TICKS_PER_QUARTER / 4) as u64;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetricSpec {
    /// Grid positions per quarter note; must divide 96. 12 gives 16ths,
    /// 16th triplets and 8th triplets.
    pub positions_per_quarter: u32,
    /// Quarter notes per bar (4 for 4/4).
    pub beats_per_bar: u32,
    /// Encode note lengths (`D` tokens). Off for drums.
    pub durations: bool,
    pub pitch_map: PitchMap,
    /// How a position in the bar is written.
    #[serde(default)]
    pub positions: PositionStyle,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum PositionStyle {
    /// One `P{k}` token per grid slot in the bar.
    #[default]
    Flat,
    /// `B{beat}` when the beat changes, then `S{slot in beat}`.
    BeatSub,
    /// Like `BeatSub`, but every beat gets its `B` token, even when empty, and
    /// a bar only closes after its last beat. The current beat is then always
    /// the most recent `B`, and beats can't be skipped.
    BeatSubDense,
}

impl PositionStyle {
    fn has_beats(self) -> bool {
        !matches!(self, Self::Flat)
    }
}

impl MetricSpec {
    /// Drum default: 4/4, 12 positions per quarter, GM kit classes, no lengths.
    pub fn drums() -> Self {
        Self {
            positions_per_quarter: 12,
            beats_per_bar: 4,
            durations: false,
            pitch_map: PitchMap::GmDrums,
            positions: PositionStyle::BeatSub,
        }
    }

    /// Melodic default: 4/4, 12 positions per quarter, all pitches, lengths.
    pub fn melodic() -> Self {
        Self {
            positions_per_quarter: 12,
            beats_per_bar: 4,
            durations: true,
            pitch_map: PitchMap::Identity,
            positions: PositionStyle::BeatSub,
        }
    }

    pub fn grid_ticks(&self) -> u32 {
        TICKS_PER_QUARTER / self.positions_per_quarter
    }

    pub fn positions_per_bar(&self) -> usize {
        (self.positions_per_quarter * self.beats_per_bar) as usize
    }

    pub fn bar_ticks(&self) -> u32 {
        TICKS_PER_QUARTER * self.beats_per_bar
    }

    /// (beat, slot) of a tick within its bar, in this spec's position style.
    fn locate(&self, tick_in_bar: u32) -> (usize, usize) {
        match self.positions {
            PositionStyle::Flat => (0, (tick_in_bar / self.grid_ticks()) as usize),
            PositionStyle::BeatSub | PositionStyle::BeatSubDense => (
                (tick_in_bar / TICKS_PER_QUARTER) as usize,
                ((tick_in_bar % TICKS_PER_QUARTER) / self.grid_ticks()) as usize,
            ),
        }
    }

    /// Tick within the bar of a (beat, slot).
    fn tick_of(&self, beat: usize, slot: usize) -> u64 {
        let slot_ticks = slot as u64 * u64::from(self.grid_ticks());
        match self.positions {
            PositionStyle::Flat => slot_ticks,
            PositionStyle::BeatSub | PositionStyle::BeatSubDense => {
                beat as u64 * u64::from(TICKS_PER_QUARTER) + slot_ticks
            }
        }
    }
}

/// ID ranges of each token family.
#[derive(Clone, Debug)]
struct Layout {
    bar: usize,
    /// `B{j}` tokens; empty for flat positions.
    beats: Range<usize>,
    /// `P{k}` (flat) or `S{k}` (beat_sub) tokens.
    positions: Range<usize>,
    notes: Range<usize>,
    velocities: Range<usize>,
    durations: Range<usize>,
}

pub struct MetricCodec {
    spec: MetricSpec,
    vocab: Vocab,
    layout: Layout,
}

impl MetricCodec {
    pub fn new(spec: MetricSpec) -> Result<Self> {
        if spec.positions_per_quarter == 0
            || !TICKS_PER_QUARTER.is_multiple_of(spec.positions_per_quarter)
        {
            bail!("positions_per_quarter must divide {TICKS_PER_QUARTER}");
        }
        if !(1..=16).contains(&spec.beats_per_bar) {
            bail!("beats_per_bar must be 1..=16");
        }
        let mut builder = Vocab::builder();
        let bar = builder.section(["Bar".to_string()]).start;
        let (beats, positions) = match spec.positions {
            PositionStyle::Flat => {
                let at = bar + 1;
                let positions =
                    builder.section((0..spec.positions_per_bar()).map(|k| format!("P{k}")));
                (at..at, positions)
            }
            PositionStyle::BeatSub | PositionStyle::BeatSubDense => (
                builder.section((0..spec.beats_per_bar).map(|j| format!("B{j}"))),
                builder.section((0..spec.positions_per_quarter).map(|k| format!("S{k}"))),
            ),
        };
        let notes = builder.section(spec.pitch_map.symbols());
        let velocities = builder.section((0..VELOCITY_BINS).map(|v| format!("V{v}")));
        let durations = if spec.durations {
            builder.section((0..DURATION_TICKS.len()).map(duration_token))
        } else {
            velocities.end..velocities.end
        };
        Ok(Self {
            spec,
            vocab: builder.build(),
            layout: Layout {
                bar,
                beats,
                positions,
                notes,
                velocities,
                durations,
            },
        })
    }

    pub fn metric_spec(&self) -> &MetricSpec {
        &self.spec
    }
}

impl Codec for MetricCodec {
    fn spec(&self) -> CodecSpec {
        CodecSpec::Metric(self.spec.clone())
    }

    fn vocab(&self) -> &Vocab {
        &self.vocab
    }

    fn encode(&self, notes: &[Note]) -> Vec<usize> {
        let grid = self.spec.grid_ticks();
        let bar_ticks = self.spec.bar_ticks();
        // (onset on grid, pitch index, velocity bin, duration bucket)
        let mut events: Vec<(u32, usize, usize, usize)> = notes
            .iter()
            .filter_map(|note| {
                let index = self.spec.pitch_map.index(note.pitch)?;
                let onset = (note.onset + grid / 2) / grid * grid;
                let (duration, _, _) = quantize_duration(note.duration.max(1));
                Some((onset, index, quantize_velocity(note.velocity), duration))
            })
            .collect();
        // Loudest hit wins when two map to the same slot.
        events.sort_by(|a, b| (a.0, a.1, b.2).cmp(&(b.0, b.1, a.2)));
        events.dedup_by_key(|event| (event.0, event.1));

        let mut tokens = vec![BOS_ID];
        // Start at the first bar with content rather than silent bars.
        let first_bar = events.first().map_or(0, |event| event.0 / bar_ticks);
        let beat_tokens = self.spec.positions.has_beats();
        let dense = self.spec.positions == PositionStyle::BeatSubDense;
        let last_beat = self.spec.beats_per_bar as usize - 1;
        let beats = self.layout.beats.clone();
        // Dense: write the beats from after `from` up to `to` inclusive.
        let walk_beats = |tokens: &mut Vec<usize>, from: Option<usize>, to: usize| {
            for j in from.map_or(0, |b| b + 1)..=to {
                tokens.push(beats.start + j);
            }
        };
        let mut bar: Option<u32> = None;
        let mut beat: Option<usize> = None;
        let mut slot: Option<usize> = None;
        for (onset, index, velocity, duration) in events {
            let event_bar = onset / bar_ticks - first_bar;
            while bar.is_none_or(|current| current < event_bar) {
                if dense && bar.is_some() {
                    walk_beats(&mut tokens, beat, last_beat);
                }
                tokens.push(self.layout.bar);
                bar = Some(bar.map_or(0, |current| current + 1));
                beat = None;
                slot = None;
            }
            let (event_beat, event_slot) = self.spec.locate(onset % bar_ticks);
            if beat_tokens && beat != Some(event_beat) {
                if dense {
                    walk_beats(&mut tokens, beat, event_beat);
                } else {
                    tokens.push(self.layout.beats.start + event_beat);
                }
                beat = Some(event_beat);
                slot = None;
            }
            if slot != Some(event_slot) {
                tokens.push(self.layout.positions.start + event_slot);
                slot = Some(event_slot);
            }
            tokens.push(self.layout.notes.start + index);
            tokens.push(self.layout.velocities.start + velocity);
            if self.spec.durations {
                tokens.push(self.layout.durations.start + duration);
            }
        }
        if dense && bar.is_some() {
            walk_beats(&mut tokens, beat, last_beat);
        }
        tokens.push(EOS_ID);
        tokens
    }

    fn grammar(&self) -> Box<dyn Grammar> {
        Box::new(MetricGrammar::new(self.layout.clone(), &self.spec))
    }

    fn stream_decoder(&self) -> Box<dyn StreamDecoder> {
        Box::new(MetricStreamDecoder {
            grammar: MetricGrammar::new(self.layout.clone(), &self.spec),
            spec: self.spec.clone(),
            bar: None,
            pending: None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// Before `<BOS>` or after `<EOS>`.
    Outside,
    /// After `<BOS>`: a bar must start.
    Start,
    /// In a bar, at a point where a new position, bar or end may come.
    /// `beat`/`slot` are the last ones used (flat bars sit in beat 0), and
    /// `pitch` the last pitch index at that slot.
    Open {
        beat: Option<usize>,
        slot: Option<usize>,
        pitch: Option<usize>,
    },
    /// After `B`: a slot must follow.
    AtBeat { beat: usize },
    /// After a slot token: a note must follow.
    AtSlot { beat: usize, slot: usize },
    AfterNote {
        beat: usize,
        slot: usize,
        pitch: usize,
    },
    AfterVelocity {
        beat: usize,
        slot: usize,
        pitch: usize,
    },
}

struct MetricGrammar {
    layout: Layout,
    durations: bool,
    /// Every beat is written; see [`PositionStyle::BeatSubDense`].
    dense: bool,
    state: State,
}

impl MetricGrammar {
    fn new(layout: Layout, spec: &MetricSpec) -> Self {
        Self {
            layout,
            durations: spec.durations,
            dense: spec.positions == PositionStyle::BeatSubDense,
            state: State::Outside,
        }
    }

    fn last_beat(&self) -> usize {
        self.layout.beats.len().saturating_sub(1)
    }

    /// Dense bars may only close (or end) after their last beat.
    fn may_close(&self, beat: Option<usize>) -> bool {
        !self.dense || beat == Some(self.last_beat())
    }

    /// Which beat token may come next, if `beat` is the current one.
    fn beat_allowed(&self, beat: Option<usize>, j: usize) -> bool {
        if self.dense {
            j == beat.map_or(0, |b| b + 1)
        } else {
            beat.is_none_or(|last| j > last)
        }
    }

    fn bar_start(&self) -> State {
        State::Open {
            // Flat positions have no beat tokens: the whole bar is beat 0.
            beat: self.layout.beats.is_empty().then_some(0),
            slot: None,
            pitch: None,
        }
    }

    /// Where time stands, as (beat, slot), for the decoder.
    fn position(&self) -> (usize, usize) {
        match self.state {
            State::Open { beat, slot, .. } => (beat.unwrap_or(0), slot.unwrap_or(0)),
            State::AtBeat { beat } => (beat, 0),
            State::AtSlot { beat, slot }
            | State::AfterNote { beat, slot, .. }
            | State::AfterVelocity { beat, slot, .. } => (beat, slot),
            State::Outside | State::Start => (0, 0),
        }
    }
}

impl Grammar for MetricGrammar {
    fn allowed(&self, token: usize) -> bool {
        let layout = &self.layout;
        match self.state {
            State::Outside => token == BOS_ID,
            State::Start => token == layout.bar || token == EOS_ID,
            State::Open { beat, slot, pitch } => {
                if token == layout.bar || token == EOS_ID {
                    return self.may_close(beat);
                }
                if layout.beats.contains(&token) {
                    return self.beat_allowed(beat, token - layout.beats.start);
                }
                if layout.positions.contains(&token) {
                    let k = token - layout.positions.start;
                    return beat.is_some() && slot.is_none_or(|last| k > last);
                }
                if layout.notes.contains(&token) {
                    // Another hit at the same slot, higher pitch only.
                    let p = token - layout.notes.start;
                    return slot.is_some() && matches!(pitch, Some(last) if p > last);
                }
                false
            }
            // A dense beat may be empty: the next beat (or the bar end) may
            // follow straight away.
            State::AtBeat { beat } => {
                layout.positions.contains(&token)
                    || (self.dense
                        && (if layout.beats.contains(&token) {
                            self.beat_allowed(Some(beat), token - layout.beats.start)
                        } else {
                            (token == layout.bar || token == EOS_ID) && self.may_close(Some(beat))
                        }))
            }
            State::AtSlot { .. } => layout.notes.contains(&token),
            State::AfterNote { .. } => layout.velocities.contains(&token),
            State::AfterVelocity { .. } => self.durations && layout.durations.contains(&token),
        }
    }

    fn push(&mut self, token: usize) {
        let layout = &self.layout;
        self.state = match self.state {
            _ if token == EOS_ID => State::Outside,
            _ if token == BOS_ID => State::Start,
            _ if token == layout.bar => self.bar_start(),
            _ if layout.beats.contains(&token) => State::AtBeat {
                beat: token - layout.beats.start,
            },
            State::AtBeat { beat }
            | State::Open {
                beat: Some(beat), ..
            } if layout.positions.contains(&token) => State::AtSlot {
                beat,
                slot: token - layout.positions.start,
            },
            State::AtSlot { beat, slot }
            | State::Open {
                beat: Some(beat),
                slot: Some(slot),
                ..
            } if layout.notes.contains(&token) => State::AfterNote {
                beat,
                slot,
                pitch: token - layout.notes.start,
            },
            State::AfterNote { beat, slot, pitch } if layout.velocities.contains(&token) => {
                if self.durations {
                    State::AfterVelocity { beat, slot, pitch }
                } else {
                    State::Open {
                        beat: Some(beat),
                        slot: Some(slot),
                        pitch: Some(pitch),
                    }
                }
            }
            State::AfterVelocity { beat, slot, pitch } if layout.durations.contains(&token) => {
                State::Open {
                    beat: Some(beat),
                    slot: Some(slot),
                    pitch: Some(pitch),
                }
            }
            state => state,
        };
    }
}

struct MetricStreamDecoder {
    grammar: MetricGrammar,
    spec: MetricSpec,
    /// Index of the current bar; `None` before the first `Bar`.
    bar: Option<u64>,
    /// Pitch and velocity bin waiting for `V`/`D`.
    pending: Option<(usize, Option<usize>)>,
}

impl MetricStreamDecoder {
    fn onset(&self) -> u64 {
        let (beat, slot) = self.grammar.position();
        self.bar.unwrap_or(0) * u64::from(self.spec.bar_ticks()) + self.spec.tick_of(beat, slot)
    }

    fn emit(&self, index: usize, velocity: usize, ticks: u64, out: &mut Vec<MusicEvent>) {
        let pitch = self.spec.pitch_map.pitch(index);
        let tick = self.onset();
        out.push(MusicEvent {
            tick,
            kind: MusicEventKind::NoteOn {
                pitch,
                velocity: f32::from(velocity_bin_value(velocity)) / 127.0,
            },
        });
        out.push(MusicEvent {
            tick: tick + ticks.max(1),
            kind: MusicEventKind::NoteOff { pitch },
        });
    }
}

impl StreamDecoder for MetricStreamDecoder {
    fn push(&mut self, token: usize, out: &mut Vec<MusicEvent>) {
        if !self.grammar.allowed(token) {
            return;
        }
        self.grammar.push(token);
        let layout = &self.grammar.layout;
        if token == EOS_ID {
            // Restart on the next bar line, so a stream that ends mid-bar
            // keeps the following one in time with the bars.
            let next_bar = self.bar.map_or(0, |bar| bar + 1);
            out.push(MusicEvent {
                tick: next_bar * u64::from(self.spec.bar_ticks()),
                kind: MusicEventKind::Restart,
            });
            self.bar = None;
            self.pending = None;
        } else if token == BOS_ID {
            self.bar = None;
        } else if token == layout.bar {
            self.bar = Some(self.bar.map_or(0, |bar| bar + 1));
        } else if layout.notes.contains(&token) {
            self.pending = Some((token - layout.notes.start, None));
        } else if layout.velocities.contains(&token) {
            let velocity = token - layout.velocities.start;
            if let Some((index, _)) = self.pending {
                if self.spec.durations {
                    self.pending = Some((index, Some(velocity)));
                } else {
                    self.pending = None;
                    self.emit(index, velocity, HIT_TICKS, out);
                }
            }
        } else if layout.durations.contains(&token) {
            if let Some((index, Some(velocity))) = self.pending.take() {
                let ticks = u64::from(DURATION_TICKS[token - layout.durations.start]);
                self.emit(index, velocity, ticks, out);
            }
        }
    }

    fn tick(&self) -> u64 {
        self.onset()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hit(onset: u32, pitch: u8, velocity: u8) -> Note {
        Note {
            onset,
            pitch,
            duration: 10,
            velocity,
        }
    }

    fn drums() -> MetricCodec {
        MetricCodec::new(MetricSpec::drums()).unwrap()
    }

    fn flat_drums() -> MetricCodec {
        MetricCodec::new(MetricSpec {
            positions: PositionStyle::Flat,
            ..MetricSpec::drums()
        })
        .unwrap()
    }

    /// Kick+hat on 1, hat on the "and", snare+hat on 2, then a kick in bar 2.
    fn groove() -> Vec<Note> {
        vec![
            hit(0, 42, 64),
            hit(0, 36, 120),
            hit(48, 42, 64),
            hit(96, 38, 120),
            hit(96, 42, 64),
            hit(384, 36, 120),
        ]
    }

    fn onsets(codec: &dyn Codec, tokens: &[usize]) -> Vec<(u32, u8)> {
        codec
            .decode(tokens)
            .iter()
            .map(|note| (note.onset, note.pitch))
            .collect()
    }

    const GROOVE_ONSETS: [(u32, u8); 6] =
        [(0, 36), (0, 42), (48, 42), (96, 38), (96, 42), (384, 36)];

    #[test]
    fn beat_sub_encodes_bars_beats_slots_and_chords() {
        let codec = drums();
        let tokens = codec.encode(&groove());
        assert_eq!(
            codec.render(&tokens),
            "<BOS> Bar B0 S0 Kick V7 HatClosed V3 S6 HatClosed V3 B1 S0 Snare V7 HatClosed V3 \
             Bar B0 S0 Kick V7 <EOS>"
        );
        codec.validate(&tokens).expect("valid");
        assert_eq!(onsets(&codec, &tokens), GROOVE_ONSETS);
    }

    #[test]
    fn flat_encodes_one_position_token_per_slot() {
        let codec = flat_drums();
        let tokens = codec.encode(&groove());
        assert_eq!(
            codec.render(&tokens),
            "<BOS> Bar P0 Kick V7 HatClosed V3 P6 HatClosed V3 P12 Snare V7 HatClosed V3 \
             Bar P0 Kick V7 <EOS>"
        );
        codec.validate(&tokens).expect("valid");
        assert_eq!(onsets(&codec, &tokens), GROOVE_ONSETS);
    }

    #[test]
    fn snaps_to_grid_merges_duplicates_and_skips_leading_silence() {
        let codec = drums();
        // Starts in bar 3; two kicks land in the same slot after snapping;
        // the pedal hat and closed hat fold into one class (louder wins).
        let notes = [
            hit(3 * 384 + 1, 36, 50),
            hit(3 * 384 + 2, 36, 120),
            hit(3 * 384 + 24, 44, 30),
            hit(3 * 384 + 23, 42, 90),
            hit(3 * 384 + 30, 56, 90), // cowbell: dropped
        ];
        let tokens = codec.encode(&notes);
        assert_eq!(
            codec.render(&tokens),
            "<BOS> Bar B0 S0 Kick V7 S3 HatClosed V5 <EOS>"
        );
    }

    #[test]
    fn grammar_forbids_time_reversal_and_duplicate_hits() {
        let codec = drums();
        let id = |s: &str| codec.vocab().id(s).unwrap();
        let mut grammar = codec.grammar();
        assert!(!grammar.allowed(id("Bar")), "must start with <BOS>");
        for token in [BOS_ID, id("Bar"), id("B1"), id("S6"), id("Snare"), id("V5")] {
            assert!(
                grammar.allowed(token),
                "{}",
                codec.vocab().symbol(token).unwrap()
            );
            grammar.push(token);
        }
        assert!(!grammar.allowed(id("S6")), "slot must increase");
        assert!(!grammar.allowed(id("S0")));
        assert!(grammar.allowed(id("S7")));
        assert!(!grammar.allowed(id("B1")), "beat must increase");
        assert!(!grammar.allowed(id("B0")));
        assert!(grammar.allowed(id("B2")));
        assert!(!grammar.allowed(id("Snare")), "no duplicate hit");
        assert!(!grammar.allowed(id("Kick")), "pitches ascend in a slot");
        assert!(grammar.allowed(id("HatClosed")));
        assert!(grammar.allowed(id("Bar")));
        assert!(grammar.allowed(EOS_ID));
        assert!(!grammar.allowed(id("V3")));

        // A new beat must be followed by a slot, then a note.
        grammar.push(id("B2"));
        assert!(!grammar.allowed(id("Kick")));
        assert!(!grammar.allowed(id("Bar")));
        assert!(grammar.allowed(id("S0")), "slots restart in a new beat");
        grammar.push(id("S0"));
        assert!(!grammar.allowed(id("S1")));
        assert!(grammar.allowed(id("Kick")));
    }

    #[test]
    fn flat_grammar_needs_no_beats() {
        let codec = flat_drums();
        let id = |s: &str| codec.vocab().id(s).unwrap();
        assert!(codec.vocab().id("B0").is_none());
        let mut grammar = codec.grammar();
        for token in [BOS_ID, id("Bar"), id("P12"), id("Snare"), id("V5")] {
            assert!(grammar.allowed(token));
            grammar.push(token);
        }
        assert!(!grammar.allowed(id("P12")));
        assert!(grammar.allowed(id("P13")));
    }

    #[test]
    fn melodic_variant_keeps_durations() {
        let codec = MetricCodec::new(MetricSpec::melodic()).unwrap();
        let notes = [
            Note {
                onset: 0,
                pitch: 60,
                duration: 96,
                velocity: 100,
            },
            Note {
                onset: 0,
                pitch: 64,
                duration: 48,
                velocity: 100,
            },
        ];
        let tokens = codec.encode(&notes);
        codec.validate(&tokens).expect("valid");
        let decoded = codec.decode(&tokens);
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded[0].duration, 96);
        assert_eq!(decoded[1].duration, 48);
    }

    #[test]
    fn stream_decoder_ignores_invalid_tokens_and_restarts_on_a_bar_line() {
        let codec = drums();
        let id = |s: &str| codec.vocab().id(s).unwrap();
        let mut decoder = codec.stream_decoder();
        let mut out = Vec::new();
        for token in [
            BOS_ID,
            id("Kick"), // invalid before Bar: ignored
            id("Bar"),
            id("B1"),
            id("S0"),
            id("Snare"),
            id("V6"),
            id("Bar"),
            id("B0"),
            id("S0"),
            id("Kick"),
            id("V6"),
            id("B2"),
            id("S6"),
            id("HatClosed"),
            id("V3"),
            EOS_ID,
        ] {
            decoder.push(token, &mut out);
        }
        let ons: Vec<(u64, u8)> = out
            .iter()
            .filter_map(|e| match e.kind {
                MusicEventKind::NoteOn { pitch, .. } => Some((e.tick, pitch)),
                _ => None,
            })
            .collect();
        assert_eq!(ons, vec![(96, 38), (384, 36), (384 + 240, 42)]);
        let last = out.last().unwrap();
        assert!(matches!(last.kind, MusicEventKind::Restart));
        assert_eq!(last.tick, 2 * 384, "restart on the next bar line");
    }

    #[test]
    fn grid_and_meter_options_are_validated() {
        let bad = MetricSpec {
            positions_per_quarter: 7,
            ..MetricSpec::drums()
        };
        assert!(MetricCodec::new(bad).is_err());
        let waltz = MetricCodec::new(MetricSpec {
            beats_per_bar: 3,
            ..MetricSpec::drums()
        })
        .unwrap();
        let tokens = waltz.encode(&[hit(0, 36, 100), hit(288, 36, 100)]);
        assert_eq!(
            waltz.render(&tokens),
            "<BOS> Bar B0 S0 Kick V6 Bar B0 S0 Kick V6 <EOS>"
        );
    }

    fn dense_drums() -> MetricCodec {
        MetricCodec::new(MetricSpec {
            positions: PositionStyle::BeatSubDense,
            ..MetricSpec::drums()
        })
        .unwrap()
    }

    #[test]
    fn dense_writes_every_beat_and_completes_bars() {
        let codec = dense_drums();
        let tokens = codec.encode(&groove());
        assert_eq!(
            codec.render(&tokens),
            "<BOS> Bar B0 S0 Kick V7 HatClosed V3 S6 HatClosed V3 B1 S0 Snare V7 HatClosed V3 B2 B3 \
             Bar B0 S0 Kick V7 B1 B2 B3 <EOS>"
        );
        codec.validate(&tokens).expect("valid");
        assert_eq!(onsets(&codec, &tokens), GROOVE_ONSETS);

        // An empty bar in the middle is written in full.
        let gap = codec.encode(&[hit(0, 36, 100), hit(2 * 384 + 96, 38, 100)]);
        assert_eq!(
            codec.render(&gap),
            "<BOS> Bar B0 S0 Kick V6 B1 B2 B3 Bar B0 B1 B2 B3 Bar B0 B1 S0 Snare V6 B2 B3 <EOS>"
        );
        codec.validate(&gap).expect("valid");
    }

    #[test]
    fn dense_grammar_forbids_skipping_beats() {
        let codec = dense_drums();
        let id = |s: &str| codec.vocab().id(s).unwrap();
        let mut grammar = codec.grammar();
        for token in [BOS_ID, id("Bar")] {
            grammar.push(token);
        }
        assert!(grammar.allowed(id("B0")));
        assert!(!grammar.allowed(id("B1")), "bars start at beat 0");
        assert!(!grammar.allowed(id("Bar")), "no empty bar without beats");
        assert!(!grammar.allowed(EOS_ID));
        for token in [id("B0"), id("S0"), id("Kick"), id("V5")] {
            assert!(grammar.allowed(token));
            grammar.push(token);
        }
        assert!(grammar.allowed(id("B1")));
        assert!(!grammar.allowed(id("B2")), "no skipping");
        assert!(!grammar.allowed(id("Bar")), "bar not complete");
        grammar.push(id("B1"));
        assert!(grammar.allowed(id("B2")), "empty beat");
        assert!(grammar.allowed(id("S3")));
        assert!(!grammar.allowed(id("Bar")));
        grammar.push(id("B2"));
        grammar.push(id("B3"));
        assert!(grammar.allowed(id("Bar")));
        assert!(grammar.allowed(EOS_ID));
        assert!(grammar.allowed(id("S0")));
        assert!(!grammar.allowed(id("B0")), "beats don't wrap without a bar");
    }
}
