//! Frames codec: several parts, some given and the rest to be made up.
//!
//! ```text
//! <BOS> F0 L-2 G4 W3 GO C60 D11 V5 C64 D11 V5 B36 D9 V6 F1 M72 D9 S6 M74 D8 GO ... <EOS>
//! ```
//!
//! Time goes in frames of half a beat. `F{k}` starts frame `k` of the bar. After
//! it come the given notes, then `GO`, then the notes to make up. The first
//! frame of each bar also says which kind of stream this is, since a model's
//! context can start anywhere:
//!
//! * `L{lead}`: how many frames ahead of the made-up notes the given ones are.
//!   With `L-2` the given notes shown in a frame are from two frames earlier,
//!   which is what playing along with someone live is like. With `L8` they are
//!   from a bar later, as when the input is a loop that has been heard before.
//! * `G{set}` and `W{set}`: the given and the wanted roles, as
//!   [`RoleSet`] bits.
//!
//! With a lead above 0 the stream opens with that many frames without a `GO`, to
//! show the start of the given parts.
//!
//! A given note is `[S] pitch D` and a made-up one `[S] pitch D V`. The pitch token
//! also says the role (`B36`, `C60`, `M72`). `S{k}` moves to slot `k` of the frame, and
//! is left out for slot 0 and for more notes at the same time. Only what comes
//! after `GO` is scored in training ([`Codec::scored`]).

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::ops::Range;

use super::{
    Codec, CodecSpec, Grammar, MusicEvent, MusicEventKind, StreamDecoder, Vocab, BOS_ID, EOS_ID,
    PAD_ID,
};
use crate::midi::Note;
use crate::parts::{Role, RoleNote, RoleSet, Score};
use crate::tokens::{
    duration_token, quantize_duration, quantize_velocity, velocity_token, DURATION_TICKS,
    NOTE_COUNT, TICKS_PER_QUARTER, VELOCITY_BINS,
};

/// Layout version for checkpoints using this codec.
pub const VERSION: u32 = 1;

const BAR: u32 = TICKS_PER_QUARTER * 4;

/// The middle of a velocity bin. `tokens::velocity_bin_value` gives one that
/// falls in the bin below, which the event format's models are used to.
fn bin_velocity(bin: usize) -> u8 {
    (1 + (bin * 2 + 1) * 127 / (2 * VELOCITY_BINS)).min(127) as u8
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FramesSpec {
    /// Roles with pitch tokens, in this order.
    pub roles: Vec<Role>,
    /// Ticks per frame; must divide a bar.
    pub frame_ticks: u32,
    /// Ticks per slot; must divide a frame.
    pub slot_ticks: u32,
    /// Leads that have a token, in frames.
    pub leads: Vec<i32>,
}

impl FramesSpec {
    /// Bass, chords and melody in half-beat frames, 32nd triplet slots.
    pub fn band() -> Self {
        Self {
            roles: Role::ALL.to_vec(),
            frame_ticks: TICKS_PER_QUARTER / 2,
            slot_ticks: 4,
            leads: vec![-4, -3, -2, -1, 0, 8, 16],
        }
    }

    pub fn frames_per_bar(&self) -> usize {
        (BAR / self.frame_ticks) as usize
    }
}

/// What a stream is: which roles are given and wanted, and the lead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Setup {
    pub lead: i32,
    pub given: RoleSet,
    pub wanted: RoleSet,
}

impl Setup {
    /// Frames at the start that only show given notes.
    pub fn count_in(&self) -> usize {
        self.lead.max(0) as usize
    }
}

#[derive(Clone, Debug)]
struct Layout {
    frames: Range<usize>,
    leads: Range<usize>,
    given: Range<usize>,
    wanted: Range<usize>,
    go: usize,
    /// `S1` on; slot 0 has no token.
    slots: Range<usize>,
    /// 128 per role.
    pitches: Range<usize>,
    durations: Range<usize>,
    velocities: Range<usize>,
}

#[derive(Clone)]
pub struct FramesCodec {
    spec: FramesSpec,
    vocab: Vocab,
    layout: Layout,
}

impl FramesCodec {
    pub fn new(spec: FramesSpec) -> Result<Self> {
        ensure!(
            spec.slot_ticks > 0
                && spec.frame_ticks > spec.slot_ticks
                && spec.frame_ticks.is_multiple_of(spec.slot_ticks)
                && BAR.is_multiple_of(spec.frame_ticks),
            "slots must divide a frame, and frames a bar"
        );
        ensure!(
            !spec.roles.is_empty() && Role::ALL.starts_with(&spec.roles) && !spec.leads.is_empty(),
            "roles must be the first ones of Role::ALL, and leads can't be empty"
        );
        let sets = 1usize << spec.roles.len();
        let mut builder = Vocab::builder();
        let layout = Layout {
            frames: builder.section((0..spec.frames_per_bar()).map(|k| format!("F{k}"))),
            leads: builder.section(spec.leads.iter().map(|lead| format!("L{lead}"))),
            given: builder.section((0..sets).map(|set| format!("G{set}"))),
            wanted: builder.section((0..sets).map(|set| format!("W{set}"))),
            go: builder.section(["GO".to_owned()]).start,
            slots: builder
                .section((1..spec.frame_ticks / spec.slot_ticks).map(|slot| format!("S{slot}"))),
            pitches: builder.section(spec.roles.iter().flat_map(|role| {
                (0..NOTE_COUNT).map(move |pitch| format!("{}{pitch}", role.letter()))
            })),
            durations: builder.section((0..DURATION_TICKS.len()).map(duration_token)),
            velocities: builder.section((0..VELOCITY_BINS).map(velocity_token)),
        };
        Ok(Self {
            spec,
            vocab: builder.build(),
            layout,
        })
    }

    pub fn frames_spec(&self) -> &FramesSpec {
        &self.spec
    }

    /// Whether the tokens of `setup` exist.
    pub fn check(&self, setup: &Setup) -> Result<()> {
        ensure!(
            self.spec.leads.contains(&setup.lead),
            "no lead of {} frames in {:?}",
            setup.lead,
            self.spec.leads
        );
        let known = RoleSet::of(self.spec.roles.iter().copied());
        ensure!(
            (setup.given.bits() | setup.wanted.bits()) & !known.bits() == 0
                && setup.given.bits() & setup.wanted.bits() == 0,
            "given and wanted roles must be different ones the model knows"
        );
        Ok(())
    }

    /// The opening of stream frame `index`: everything up to `GO`, or without
    /// it during the count-in. `given` holds the notes shown in this frame, with
    /// onsets from the start of their own frame.
    pub fn open_frame(&self, index: usize, setup: &Setup, given: &[RoleNote]) -> Vec<usize> {
        let layout = &self.layout;
        let position = index % self.spec.frames_per_bar();
        let mut tokens = vec![layout.frames.start + position];
        if position == 0 {
            let lead = self.spec.leads.iter().position(|&l| l == setup.lead);
            tokens.push(layout.leads.start + lead.expect("setup was checked"));
            tokens.push(layout.given.start + usize::from(setup.given.bits()));
            tokens.push(layout.wanted.start + usize::from(setup.wanted.bits()));
        }
        self.push_notes(&mut tokens, given, false);
        if index >= setup.count_in() {
            tokens.push(layout.go);
        }
        tokens
    }

    /// Notes of one section, with onsets from the start of the frame.
    fn push_notes(&self, tokens: &mut Vec<usize>, notes: &[RoleNote], velocities: bool) {
        let layout = &self.layout;
        let last_slot = self.spec.frame_ticks / self.spec.slot_ticks - 1;
        // Slot and pitch token sort by time, role and pitch.
        let mut sorted: Vec<(u32, usize, Note)> = notes
            .iter()
            .filter_map(|n| {
                let role = self.spec.roles.iter().position(|&role| role == n.role)?;
                let slot = (n.note.onset / self.spec.slot_ticks).min(last_slot);
                let pitch = usize::from(n.note.pitch.min(127));
                Some((
                    slot,
                    layout.pitches.start + role * NOTE_COUNT + pitch,
                    n.note,
                ))
            })
            .collect();
        sorted.sort_by_key(|(slot, pitch, note)| (*slot, *pitch, std::cmp::Reverse(note.velocity)));
        sorted.dedup_by_key(|(slot, pitch, _)| (*slot, *pitch));
        let mut current = 0;
        for (slot, pitch, note) in sorted {
            if slot != current {
                tokens.push(layout.slots.start + slot as usize - 1);
                current = slot;
            }
            tokens.push(pitch);
            tokens.push(layout.durations.start + quantize_duration(note.duration.max(1)).0);
            if velocities {
                tokens.push(layout.velocities.start + quantize_velocity(note.velocity));
            }
        }
    }

    /// `score` snapped to slots.
    fn snap(&self, score: &Score) -> Score {
        let slot = self.spec.slot_ticks;
        let snapped = score.notes().iter().map(|n| RoleNote {
            note: Note {
                onset: (n.note.onset + slot / 2) / slot * slot,
                ..n.note
            },
            ..*n
        });
        Score::new(snapped.collect())
    }

    /// A whole piece: `given` holds the input and `target` what goes with it, on
    /// one timeline that starts at a bar. Only the roles in `setup` are written.
    pub fn encode_score(
        &self,
        given: &Score,
        target: &Score,
        setup: &Setup,
        bars: usize,
    ) -> Result<Vec<usize>> {
        self.check(setup)?;
        let (given, target) = (
            self.snap(&given.only(setup.given)),
            self.snap(&target.only(setup.wanted)),
        );
        let ticks = self.spec.frame_ticks;
        let frame = |score: &Score, index: i64| -> Vec<RoleNote> {
            let Ok(index) = u32::try_from(index) else {
                return Vec::new();
            };
            let start = index * ticks;
            let notes = score.starting_in(start, start + ticks).iter();
            let moved = notes.map(|n| RoleNote {
                note: Note {
                    onset: n.note.onset - start,
                    ..n.note
                },
                ..*n
            });
            moved.collect()
        };
        let mut tokens = vec![BOS_ID];
        let count_in = setup.count_in();
        for index in 0..bars * self.spec.frames_per_bar() + count_in {
            let time = index as i64 - count_in as i64;
            let shown = frame(&given, time + i64::from(setup.lead));
            tokens.extend(self.open_frame(index, setup, &shown));
            if index >= count_in {
                self.push_notes(&mut tokens, &frame(&target, time), true);
            }
        }
        tokens.push(EOS_ID);
        Ok(tokens)
    }

    /// Whether `token` ends the made-up notes of a frame.
    pub fn ends_frame(&self, token: usize) -> bool {
        self.layout.frames.contains(&token) || token == EOS_ID
    }

    /// Role and pitch of a pitch token.
    pub fn pitch(&self, token: usize) -> Option<(Role, u8)> {
        let pitches = &self.layout.pitches;
        pitches.contains(&token).then(|| {
            let index = token - pitches.start;
            let pitch = (index % NOTE_COUNT) as u8;
            (self.spec.roles[index / NOTE_COUNT], pitch)
        })
    }

    /// The decoder with roles; [`Codec::stream_decoder`] leaves them out.
    pub fn role_decoder(&self) -> FramesDecoder {
        FramesDecoder {
            codec: self.clone(),
            frame: None,
            slot: 0,
            count_in: 0,
            made_up: false,
            pending: None,
        }
    }

    pub fn decode_score(&self, tokens: &[usize]) -> Score {
        let mut decoder = self.role_decoder();
        let notes = tokens.iter().filter_map(|&token| decoder.push_role(token));
        Score::new(
            notes
                .map(|(start, n)| RoleNote {
                    note: Note {
                        onset: start as u32,
                        ..n.note
                    },
                    ..n
                })
                .collect(),
        )
    }
}

impl Codec for FramesCodec {
    fn spec(&self) -> CodecSpec {
        CodecSpec::Frames(self.spec.clone())
    }

    fn vocab(&self) -> &Vocab {
        &self.vocab
    }

    /// Notes without roles are written as the last role, made up from nothing.
    fn encode(&self, notes: &[Note]) -> Vec<usize> {
        let role = *self.spec.roles.last().expect("checked in new");
        let score = Score::from_parts([(role, notes.to_vec())]);
        let end = notes.iter().map(|note| note.onset + 1).max().unwrap_or(0);
        let setup = Setup {
            lead: self.spec.leads[0].min(0),
            given: RoleSet::EMPTY,
            wanted: RoleSet::of([role]),
        };
        self.encode_score(
            &Score::default(),
            &score,
            &setup,
            end.div_ceil(BAR) as usize,
        )
        .expect("the first lead has a token")
    }

    fn grammar(&self) -> Box<dyn Grammar> {
        Box::new(FramesGrammar {
            layout: self.layout.clone(),
            state: State::Ended,
            made_up: false,
            next_frame: 0,
            slot: 0,
            lowest: 0,
            given: 0,
            wanted: 0,
        })
    }

    fn stream_decoder(&self) -> Box<dyn StreamDecoder> {
        Box::new(self.role_decoder())
    }

    /// What follows a `GO`, up to and including the token that ends the frame.
    fn scored(&self, tokens: &[usize]) -> Option<Vec<bool>> {
        let mut made_up = false;
        let scored = tokens.iter().map(|&token| {
            let was = made_up;
            if token == self.layout.go {
                made_up = true;
                return false;
            }
            if self.ends_frame(token) || token == BOS_ID {
                made_up = false;
            }
            was && token != BOS_ID
        });
        Some(scored.collect())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Ended,
    Started,
    /// After `F{k}`, `true` for the first of a bar, which needs a header.
    Frame(bool),
    Lead,
    Given,
    /// Where a note, a slot or the end of the section can follow.
    Section,
    Slot,
    Pitch,
    Duration,
}

struct FramesGrammar {
    layout: Layout,
    state: State,
    made_up: bool,
    /// Position in the bar of the frame to come.
    next_frame: usize,
    slot: usize,
    /// Lowest pitch token still allowed in this slot.
    lowest: usize,
    given: u8,
    wanted: u8,
}

impl Grammar for FramesGrammar {
    fn allowed(&self, token: usize) -> bool {
        let layout = &self.layout;
        let frame = token == layout.frames.start + self.next_frame;
        let roles = if self.made_up {
            self.wanted
        } else {
            self.given
        };
        let pitch = layout.pitches.contains(&token)
            && token >= self.lowest
            // Roles sit in the vocabulary in the order of their bits.
            && roles & (1 << ((token - layout.pitches.start) / NOTE_COUNT)) != 0;
        let slot = layout.slots.contains(&token)
            && token - layout.slots.start + 1 > self.slot
            && roles != 0;
        let end = frame || token == EOS_ID || (!self.made_up && token == layout.go);
        match self.state {
            State::Ended => token == BOS_ID,
            State::Started => frame,
            State::Frame(true) => layout.leads.contains(&token),
            State::Lead => layout.given.contains(&token),
            State::Given => layout.wanted.contains(&token),
            State::Frame(false) | State::Section => pitch || slot || end,
            State::Slot => pitch,
            State::Pitch => layout.durations.contains(&token),
            State::Duration => {
                if self.made_up {
                    layout.velocities.contains(&token)
                } else {
                    pitch || slot || end
                }
            }
        }
    }

    // Follows any token, because a replayed context can start inside a note.
    fn push(&mut self, token: usize) {
        let layout = &self.layout;
        self.state = match token {
            BOS_ID => {
                self.next_frame = 0;
                self.made_up = false;
                State::Started
            }
            EOS_ID => State::Ended,
            PAD_ID => return,
            _ if layout.frames.contains(&token) => {
                let position = token - layout.frames.start;
                self.next_frame = (position + 1) % layout.frames.len();
                (self.made_up, self.slot, self.lowest) = (false, 0, 0);
                State::Frame(position == 0)
            }
            _ if layout.leads.contains(&token) => State::Lead,
            _ if layout.given.contains(&token) => {
                self.given = (token - layout.given.start) as u8;
                State::Given
            }
            _ if layout.wanted.contains(&token) => {
                self.wanted = (token - layout.wanted.start) as u8;
                State::Section
            }
            _ if token == layout.go => {
                (self.made_up, self.slot, self.lowest) = (true, 0, 0);
                State::Section
            }
            _ if layout.slots.contains(&token) => {
                self.slot = token - layout.slots.start + 1;
                self.lowest = 0;
                State::Slot
            }
            _ if layout.pitches.contains(&token) => {
                self.lowest = token + 1;
                State::Pitch
            }
            _ if layout.durations.contains(&token) => State::Duration,
            _ if layout.velocities.contains(&token) => State::Section,
            _ => return,
        };
    }
}

pub struct FramesDecoder {
    codec: FramesCodec,
    /// Index of the current frame in the stream.
    frame: Option<u64>,
    slot: u64,
    count_in: u64,
    made_up: bool,
    /// Role and pitch, and once read, the length bucket.
    pending: Option<(Role, u8, Option<usize>)>,
}

impl FramesDecoder {
    fn now(&self) -> u64 {
        let spec = &self.codec.spec;
        let frame = self.frame.unwrap_or(0).saturating_sub(self.count_in);
        frame * u64::from(spec.frame_ticks) + self.slot * u64::from(spec.slot_ticks)
    }

    /// The made-up note `token` completes, and when it starts. Its onset is not
    /// set, as a stream can outlast 32-bit ticks.
    pub fn push_role(&mut self, token: usize) -> Option<(u64, RoleNote)> {
        let layout = &self.codec.layout;
        let pending = self.pending.take();
        if token == BOS_ID || token == EOS_ID {
            (self.frame, self.slot, self.count_in, self.made_up) = (None, 0, 0, false);
        } else if layout.frames.contains(&token) {
            self.frame = Some(self.frame.map_or(0, |frame| frame + 1));
            (self.slot, self.made_up) = (0, false);
        } else if layout.leads.contains(&token) {
            // The lead is the same through a stream.
            let lead = self.codec.spec.leads[token - layout.leads.start];
            self.count_in = lead.max(0) as u64;
        } else if token == layout.go {
            (self.slot, self.made_up) = (0, true);
        } else if layout.slots.contains(&token) {
            self.slot = (token - layout.slots.start + 1) as u64;
        } else if let Some((role, pitch)) = self.codec.pitch(token) {
            self.pending = Some((role, pitch, None));
        } else if layout.durations.contains(&token) {
            let bucket = token - layout.durations.start;
            self.pending = pending
                .filter(|_| self.made_up)
                .map(|(role, pitch, _)| (role, pitch, Some(bucket)));
        } else if layout.velocities.contains(&token) {
            if let Some((role, pitch, Some(bucket))) = pending {
                let note = Note {
                    onset: 0,
                    pitch,
                    duration: DURATION_TICKS[bucket],
                    velocity: bin_velocity(token - layout.velocities.start),
                };
                return Some((self.now(), RoleNote { role, note }));
            }
        }
        None
    }
}

impl StreamDecoder for FramesDecoder {
    fn push(&mut self, token: usize, out: &mut Vec<MusicEvent>) {
        if token == EOS_ID {
            let tick = self.now();
            let kind = MusicEventKind::Restart;
            out.push(MusicEvent { tick, kind });
        }
        if let Some((tick, RoleNote { note, .. })) = self.push_role(token) {
            out.push(MusicEvent {
                tick,
                kind: MusicEventKind::NoteOn {
                    pitch: note.pitch,
                    velocity: f32::from(note.velocity) / 127.0,
                },
            });
            out.push(MusicEvent {
                tick: tick + u64::from(note.duration),
                kind: MusicEventKind::NoteOff { pitch: note.pitch },
            });
        }
    }

    fn tick(&self) -> u64 {
        self.now()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::obeys_grammar;

    fn note(onset: u32, pitch: u8, duration: u32) -> Note {
        Note {
            onset,
            pitch,
            duration,
            velocity: bin_velocity(5),
        }
    }

    fn song() -> Score {
        Score::from_parts([
            (Role::Bass, vec![note(0, 36, 96), note(204, 43, 48)]),
            (
                Role::Chords,
                [60, 64, 67].map(|pitch| note(384, pitch, 192)).to_vec(),
            ),
            (
                Role::Melody,
                (0..16).map(|i| note(i * 48, 72, 32)).collect(),
            ),
        ])
    }

    fn setup(lead: i32, given: &[Role]) -> Setup {
        let given = RoleSet::of(given.iter().copied());
        Setup {
            lead,
            given,
            wanted: RoleSet::of(Role::ALL.into_iter().filter(|&role| !given.contains(role))),
        }
    }

    #[test]
    fn every_direction_and_lead_round_trips() {
        let codec = FramesCodec::new(FramesSpec::band()).unwrap();
        let song = song();
        for lead in codec.spec.leads.clone() {
            for given in [
                &[][..],
                &[Role::Melody],
                &[Role::Bass],
                &[Role::Bass, Role::Chords],
            ] {
                let setup = setup(lead, given);
                let tokens = codec.encode_score(&song, &song, &setup, 2).unwrap();
                codec
                    .validate(&tokens)
                    .unwrap_or_else(|e| panic!("{lead}: {e}"));
                assert_eq!(
                    codec.decode_score(&tokens),
                    song.only(setup.wanted),
                    "{lead}"
                );
            }
        }
    }

    /// The lead decides which given notes a frame shows, and so what can be known.
    #[test]
    fn the_lead_moves_the_given_notes() {
        let codec = FramesCodec::new(FramesSpec::band()).unwrap();
        let given = Score::from_parts([(Role::Melody, vec![note(96, 72, 48)])]); // frame 2
        for (lead, shown_in) in [(0, 2), (-2, 4), (8, 2)] {
            let setup = setup(lead, &[Role::Melody]);
            let tokens = codec
                .encode_score(&given, &Score::default(), &setup, 2)
                .unwrap();
            let is_frame = |token: &&usize| codec.layout.frames.contains(*token);
            let at = tokens
                .iter()
                .position(|&t| codec.pitch(t).is_some())
                .unwrap();
            assert_eq!(tokens[..at].iter().filter(is_frame).count(), shown_in + 1);
        }
    }

    #[test]
    fn only_made_up_notes_are_scored() {
        let codec = FramesCodec::new(FramesSpec::band()).unwrap();
        let tokens = codec
            .parse("<BOS> F0 L-2 G4 W3 M72 D9 GO B36 D9 V5 F1 M74 D9 GO <EOS> <BOS> F0")
            .unwrap();
        let scored: Vec<usize> = tokens
            .iter()
            .zip(codec.scored(&tokens).unwrap())
            .filter_map(|(&token, scored)| scored.then_some(token))
            .collect();
        assert_eq!(codec.render(&scored), "B36 D9 V5 F1 <EOS>");
    }

    #[test]
    fn grammar_keeps_to_the_setup_and_the_order() {
        let codec = FramesCodec::new(FramesSpec::band()).unwrap();
        let obeys = |text: &str| obeys_grammar(&codec, &codec.parse(text).unwrap());
        assert!(obeys("<BOS> F0 L0 G4 W1 M72 D9 S6 M74 D9 GO B36 D9 V5 F1"));
        for bad in [
            "<BOS> F0 GO",                           // no header
            "<BOS> F0 L0 G4 W1 B36",                 // bass isn't given
            "<BOS> F0 L0 G4 W1 GO C60",              // chords aren't wanted
            "<BOS> F0 L0 G4 W1 GO B36 D9 F1",        // no velocity
            "<BOS> F0 L0 G4 W1 M72 D9 S6 M72 D9 S3", // back in time
            "<BOS> F0 L0 G4 W1 GO B40 D9 V5 B36",    // pitches falling
            "<BOS> F0 L0 G4 W1 GO F2",               // skips a frame
        ] {
            assert!(!obeys(bad), "{bad}");
        }
    }

    #[test]
    fn notes_without_roles_still_encode() {
        let codec = FramesCodec::new(FramesSpec::band()).unwrap();
        let notes = [note(0, 60, 96), note(400, 62, 48)];
        let tokens = codec.encode(&notes);
        codec.validate(&tokens).unwrap();
        assert_eq!(codec.decode(&tokens), notes);
    }
}
