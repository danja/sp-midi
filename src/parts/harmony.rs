//! An accompanist by rules: work out the chord from the input, and let one of the
//! plugin's melodic models play, limited to notes that fit. It needs no training,
//! and is what a trained accompanist has to beat (docs/accompany.md).

use anyhow::{Context, Result};
use rand::rngs::StdRng;

use super::accompany::{Accompanist, Moment};
use super::{Role, RoleNote, RoleSet};
use crate::codec::MusicEventKind;
use crate::density::{DensityMode, DensityShaping};
use crate::midi::Note;
use crate::nn::embedded::EmbeddedModel;
use crate::runtime::{sample_masked, token_allowed, StreamingDecoder};
use crate::tokens::{
    BOS_ID, DURATION_ID_START, DURATION_TICKS, EOS_ID, NOTE_COUNT, NOTE_ID_START, REST_ID, SAME_ID,
    TICKS_PER_QUARTER,
};

const FRAME_TICKS: u32 = TICKS_PER_QUARTER / 2;
const FRAMES_PER_BAR: i64 = 8;
/// Notes struck together. Without a limit a model can add to one chord for ever, and
/// the part never moves on.
const MAX_STRUCK: usize = 5;
/// A chord lasts at least this many frames.
const CHORD_FRAMES: i64 = 4;
const LEADS: [i32; 6] = [-4, -3, -2, -1, 0, 8];

const MAJOR: u16 = 0b0000_1001_0001;
const MINOR: u16 = 0b0000_1000_1001;
const MAJOR_SCALE: u16 = 0b1010_1011_0101;

/// Pitch classes as bits, C lowest.
fn turned(pattern: u16, root: u8) -> u16 {
    let bits = u32::from(pattern) << root;
    ((bits | bits >> 12) & 0xfff) as u16
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Harmony {
    pub root: u8,
    pub minor: bool,
    /// Root of the major scale that fits (its relative minor uses the same notes).
    pub scale: u8,
}

impl Harmony {
    pub fn chord(&self) -> u16 {
        turned(if self.minor { MINOR } else { MAJOR }, self.root)
    }

    pub fn scale(&self) -> u16 {
        turned(MAJOR_SCALE, self.scale)
    }
}

/// How long each pitch class sounds.
fn weights(notes: impl IntoIterator<Item = (Note, f32)>) -> [f32; 12] {
    let mut weights = [0.0; 12];
    for (note, factor) in notes {
        let length = note.duration.clamp(12, TICKS_PER_QUARTER * 2) as f32;
        weights[usize::from(note.pitch % 12)] += length * factor;
    }
    weights
}

fn share(weights: &[f32; 12], classes: u16) -> f32 {
    let fits = (0..12).filter(|class| classes & (1 << class) != 0);
    fits.map(|class| weights[class]).sum::<f32>() / weights.iter().sum::<f32>().max(1.0)
}

/// The chord and key that fit. `now` is the input around the chord, `lately` a
/// longer stretch for the key. `None` if there is nothing to go on.
pub fn estimate(
    now: &[f32; 12],
    lately: &[f32; 12],
    bass: Option<u8>,
    before: Option<Harmony>,
) -> Option<Harmony> {
    if now.iter().sum::<f32>() + lately.iter().sum::<f32>() <= 0.0 {
        return before;
    }
    let best = |score: &dyn Fn(u8) -> f32, count: u8| {
        (0..count).max_by(|a, b| score(*a).total_cmp(&score(*b)))
    };
    let scale_fit = |root: u8| {
        let stay = before.is_some_and(|h| h.scale == root);
        // The tonic and dominant tell a key from its neighbours.
        let anchors = 1 << root | 1 << ((root + 7) % 12) | 1 << ((root + 9) % 12);
        share(lately, turned(MAJOR_SCALE, root))
            + 0.15 * share(lately, anchors)
            + if stay { 0.05 } else { 0.0 }
    };
    let scale = best(&scale_fit, 12)?;
    let of = |index: u8| Harmony {
        root: index % 12,
        minor: index >= 12,
        scale,
    };
    let chord_fit = |index: u8| {
        let h = of(index);
        let in_key = h.chord() & !h.scale() == 0;
        let stay = before.is_some_and(|b| (b.root, b.minor) == (h.root, h.minor));
        let on_bass = bass.is_some_and(|pitch| pitch % 12 == h.root);
        // I, IV and V are the usual ones.
        let common = !h.minor && [0, 5, 7].contains(&((h.root + 12 - scale) % 12));
        share(now, h.chord())
            + 0.2 * share(now, 1 << h.root)
            + if in_key { 0.3 } else { 0.0 }
            + if on_bass { 0.3 } else { 0.0 }
            + if common { 0.05 } else { 0.0 }
            + if stay { 0.05 } else { 0.0 }
    };
    best(&chord_fit, 24).map(of)
}

/// Which pitches a role may play over a harmony.
fn fits(role: Role, pitch: u8, harmony: &Harmony) -> bool {
    let within = |classes: u16| classes & (1 << (pitch % 12)) != 0;
    match role {
        Role::Bass => (28..52).contains(&pitch) && within(harmony.chord()),
        Role::Chords => (50..74).contains(&pitch) && within(harmony.chord()),
        Role::Melody => (62..86).contains(&pitch) && within(harmony.scale()),
    }
}

/// One made-up part: a melodic model with its own state.
struct Player {
    role: Role,
    model: EmbeddedModel,
    decoder: StreamingDecoder,
    logits: Vec<f32>,
    last: usize,
    /// Pitches struck together at the decoder's last onset.
    struck: Vec<u8>,
    /// Where the decoder's tick 0 is on the timeline.
    offset: u64,
    /// Made up already, for frames to come.
    ahead: Vec<(u64, Note)>,
}

pub struct HarmonyFollow {
    /// Makes a fresh copy of a melodic model, one for each part.
    load: Box<dyn Fn() -> Result<EmbeddedModel> + Send>,
    players: Vec<Player>,
    harmony: Option<Harmony>,
}

impl HarmonyFollow {
    /// `load` must give a model in the event format that can play token by token,
    /// such as the plugin's melodic LSTM or transformer.
    pub fn new(load: Box<dyn Fn() -> Result<EmbeddedModel> + Send>) -> Self {
        Self {
            load,
            players: Vec::new(),
            harmony: None,
        }
    }

    fn seat(&mut self, wanted: RoleSet, tick: u64) -> Result<()> {
        if RoleSet::of(self.players.iter().map(|p| p.role)) == wanted {
            return Ok(());
        }
        self.players.clear();
        for role in wanted.iter() {
            let mut model = (self.load)()?;
            let core = model.incremental().context("this core can't play live")?;
            core.reset();
            let logits = core.push(BOS_ID)?;
            self.players.push(Player {
                role,
                model,
                decoder: StreamingDecoder::new(),
                logits,
                last: BOS_ID,
                struck: Vec::new(),
                offset: tick,
                ahead: Vec::new(),
            });
        }
        Ok(())
    }

    fn listen(&mut self, moment: &Moment) {
        let frame = moment.frame as i64;
        let known = frame + i64::from(moment.setup.lead);
        let from = frame - frame % CHORD_FRAMES;
        // What is sounding with this chord if it is known, or else the last heard.
        let to = (from + CHORD_FRAMES - 1).min(known);
        let from = from.min(to - CHORD_FRAMES + 1);
        let hear = |from: i64, to: i64| (from..=to).flat_map(|f| (moment.input)(f));
        let now: Vec<RoleNote> = hear(from, to).collect();
        let lately = hear(known.min(frame) - 4 * FRAMES_PER_BAR, known);
        let bass = now.iter().filter(|n| n.role == Role::Bass);
        self.harmony = estimate(
            &weights(now.iter().map(|n| (n.note, 1.0))),
            &weights(lately.map(|n| (n.note, 1.0))),
            bass.max_by_key(|n| n.note.duration).map(|n| n.note.pitch),
            self.harmony,
        );
    }
}

impl Player {
    /// Play on until the end of the frame that ends at `end`.
    fn play(
        &mut self,
        end: u64,
        harmony: &Harmony,
        moment: &Moment,
        rng: &mut StdRng,
    ) -> Result<()> {
        let counts = vec![0; self.logits.len()];
        // As for the plugin's own voices. The shortest gap it asks for is never above
        // the two beats allowed below.
        let shaping = DensityShaping::new(moment.style.density, DensityMode::Cap);
        // Rests and notes both move time on, so this ends; a cap is for safety.
        for _ in 0..256 {
            if self.offset + self.decoder.tick() >= end && self.last != SAME_ID {
                break;
            }
            let (last, role) = (self.last, self.role);
            let struck = &self.struck;
            let note = NOTE_ID_START..NOTE_ID_START + NOTE_COUNT;
            let allowed = |id: usize| {
                token_allowed(last, id)
                    && shaping.allows(last, id)
                    && id != EOS_ID
                    && (id != SAME_ID || role == Role::Chords && struck.len() < MAX_STRUCK)
                    // Come in on the beat, not after a rest.
                    && (last != BOS_ID || note.contains(&id))
                    && (!note.contains(&id) || fits(role, (id - note.start) as u8, harmony))
                    && !(last == SAME_ID && struck.iter().any(|&p| note.start + usize::from(p) == id))
                    // Nothing longer than two beats, for the next chord's sake.
                    && DURATION_TICKS
                        .get(id.wrapping_sub(DURATION_ID_START))
                        .is_none_or(|&ticks| ticks <= 2 * TICKS_PER_QUARTER)
            };
            let sampling = moment.style.sampling;
            let token =
                sample_masked(rng, &self.logits, allowed, &counts, sampling).unwrap_or(REST_ID);
            if note.contains(&token) {
                if last != SAME_ID {
                    self.struck.clear();
                }
                self.struck.push((token - note.start) as u8);
            }
            let mut events = Vec::new();
            self.decoder.push(token, &mut events);
            for note in crate::codec::notes_from_events(&events) {
                let starts = events.iter().find_map(|event| {
                    matches!(event.kind, MusicEventKind::NoteOn { .. }).then_some(event.tick)
                });
                self.ahead.push((self.offset + starts.unwrap_or(0), note));
            }
            self.last = token;
            let core = self.model.incremental().expect("checked when seated");
            self.logits = core.push(token)?;
        }
        Ok(())
    }
}

impl Accompanist for HarmonyFollow {
    fn frame_ticks(&self) -> u32 {
        FRAME_TICKS
    }

    fn leads(&self) -> &[i32] {
        &LEADS
    }

    fn restart(&mut self) {
        self.players.clear();
        self.harmony = None;
    }

    fn frame(&mut self, moment: &Moment, rng: &mut StdRng) -> Result<Vec<RoleNote>> {
        let start = moment.frame * u64::from(FRAME_TICKS);
        let end = start + u64::from(FRAME_TICKS);
        self.listen(moment);
        let Some(harmony) = self.harmony else {
            return Ok(Vec::new());
        };
        self.seat(moment.setup.wanted, start)?;
        let mut out = Vec::new();
        for player in &mut self.players {
            player.play(end, &harmony, moment, rng)?;
            let role = player.role;
            player.ahead.retain(|(tick, note)| {
                let now = (start..end).contains(tick);
                if now {
                    let onset = (tick - start) as u32;
                    let note = Note { onset, ..*note };
                    out.push(RoleNote { role, note });
                }
                !now && *tick >= end
            });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn heard(pitches: &[u8]) -> [f32; 12] {
        let note = |&pitch: &u8| Note {
            onset: 0,
            pitch,
            duration: 48,
            velocity: 90,
        };
        weights(pitches.iter().map(|pitch| (note(pitch), 1.0)))
    }

    #[test]
    fn finds_the_chord_and_key_of_plain_music() {
        let c_major = heard(&[60, 62, 64, 65, 67, 69, 71, 60, 67]);
        let name = |now: &[u8], bass| {
            let h = estimate(&heard(now), &c_major, bass, None).unwrap();
            assert_eq!(h.scale, 0);
            (h.root, h.minor)
        };
        assert_eq!(name(&[60, 64, 67], None), (0, false));
        assert_eq!(name(&[62, 65, 69], None), (2, true));
        assert_eq!(name(&[67, 71, 74], None), (7, false));
        // An E alone could be C, E minor or A minor: the bass decides.
        assert_eq!(name(&[64], Some(45)), (9, true));
    }

    /// The melodic transformer likes to go on adding to a chord.
    #[test]
    fn chords_move_on_in_time() {
        let load = || {
            EmbeddedModel::from_bytes(
                include_bytes!("../../plugin/sp-midi-vst3/assets/melodic-transformer.safetensors"),
                include_str!("../../plugin/sp-midi-vst3/assets/melodic-transformer.json"),
            )
        };
        let sampling = crate::runtime::SamplingOptions {
            temperature: 0.9,
            repetition_penalty: 1.0,
            ..Default::default()
        };
        for seed in 0..4 {
            let mut rng = rand::SeedableRng::seed_from_u64(seed);
            let mut band = HarmonyFollow::new(Box::new(load));
            let melody = |_: i64| {
                let note = Note {
                    onset: 0,
                    pitch: 72,
                    duration: 48,
                    velocity: 90,
                };
                let role = Role::Melody;
                vec![RoleNote { role, note }]
            };
            for frame in 0..64 {
                let moment = Moment {
                    frame,
                    setup: crate::codec::Setup {
                        lead: -3,
                        given: RoleSet::of([Role::Melody]),
                        wanted: RoleSet::of([Role::Chords]),
                    },
                    input: &melody,
                    style: super::super::accompany::Style {
                        sampling,
                        density: 0.0,
                    },
                };
                let made = band.frame(&moment, &mut rng).unwrap();
                for n in &made {
                    let same = |m: &&RoleNote| m.note.onset == n.note.onset;
                    assert!(made.iter().filter(same).count() <= MAX_STRUCK);
                }
                let end = (frame + 1) * u64::from(FRAME_TICKS);
                let player = &band.players[0];
                assert!(player.offset + player.decoder.tick() >= end, "seed {seed}");
            }
        }
    }

    #[test]
    fn density_changes_how_often_a_part_plays() {
        let load = || {
            EmbeddedModel::from_bytes(
                include_bytes!("../../plugin/sp-midi-vst3/assets/melodic-lstm.safetensors"),
                include_str!("../../plugin/sp-midi-vst3/assets/melodic-lstm.json"),
            )
        };
        let onsets = |density: f32| {
            let mut rng = rand::SeedableRng::seed_from_u64(1);
            let mut band = HarmonyFollow::new(Box::new(load));
            let note = Note {
                onset: 0,
                pitch: 72,
                duration: 48,
                velocity: 90,
            };
            let role = Role::Melody;
            let melody = |_: i64| vec![RoleNote { role, note }];
            let mut onsets = Vec::new();
            for frame in 0..256 {
                let moment = Moment {
                    frame,
                    setup: crate::codec::Setup {
                        lead: -3,
                        given: RoleSet::of([Role::Melody]),
                        wanted: RoleSet::of([Role::Bass]),
                    },
                    input: &melody,
                    style: super::super::accompany::Style {
                        sampling: Default::default(),
                        density,
                    },
                };
                for made in band.frame(&moment, &mut rng).unwrap() {
                    onsets.push(frame as u32 * FRAME_TICKS + made.note.onset);
                }
            }
            onsets
        };
        let (sparse, plain, dense) = (onsets(-0.75), onsets(0.0), onsets(1.0));
        assert!(!sparse.is_empty() && sparse.len() < plain.len());
        assert!(plain.len() < dense.len());
        // The shortest gap at -0.75 is a beat.
        assert!(sparse.windows(2).all(|w| w[1] - w[0] >= 96));
        // As sparse as it goes, there is still something to play.
        assert!(!onsets(-1.0).is_empty());
    }

    #[test]
    fn nothing_heard_keeps_the_last_chord() {
        let empty = [0.0; 12];
        assert_eq!(estimate(&empty, &empty, None, None), None);
        let before = estimate(&heard(&[60, 64, 67]), &empty, None, None);
        assert_eq!(estimate(&empty, &empty, None, before), before);
    }
}
