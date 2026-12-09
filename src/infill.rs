//! Density infill: make a decoded line denser without inventing structure.
//!
//! Replaces the plugin's old filler, which added pentatonic offsets to the
//! previous *filler* (so pitch drifted upward until clamped), spaced fills at
//! `fill_gap` ticks off the 16th grid, and used a fixed velocity.
//!
//! - **Timing**: a gap of `n` free 16th slots gets `k = round(strength · n)`
//!   onsets spread as evenly as possible (Euclidean / Bresenham rhythm), rotated
//!   so the onsets sit on the strongest metric positions available (bar > half
//!   bar > beat > 8th > 16th). Deterministic: identical gaps get identical
//!   fills, so repetition in the source survives.
//! - **Pitch (melodic)**: linear interpolation between the real notes either
//!   side of the gap (passing tones), snapped to the pitch classes the line has
//!   been using: an exponentially decayed pitch-class histogram, i.e. the
//!   empirical scale. No fixed scale or key is assumed.
//! - **Pitch (drums)**: the most used recent *timekeeping* piece (hats,
//!   ride, shakers); failing that a snare (classic ghost notes); never a
//!   kick. Generated grooves can be kick-heavy, and ghost kicks sound wrong.
//! - **Velocity**: fills play at 0.6× the mean of their neighbours (ghost
//!   notes); split repeats keep the original velocity.
//! - **Long notes** (melodic only) are split at power-of-two multiples of the
//!   16th, aligned to the grid.
//! - **Grid phase**: the grid follows the line's own phase (a decayed
//!   histogram of onsets modulo a 16th), so a stream that starts a few ticks
//!   late is filled on *its* grid, not the absolute one.
//! - **Drums**: hit lengths carry no meaning (the drum encoding stretches each
//!   hit to the next), so gaps are measured from onsets: a hit occupies one
//!   16th.
//!
//! `strength == 0` passes events through unchanged. Output keeps each note-on
//! immediately followed by its note-off, as the plugin's voice IDs require.

use crate::codec::{MusicEvent, MusicEventKind};
use crate::tokens::TICKS_PER_QUARTER;

/// A 16th note at 96 ticks per quarter.
const GRID: u64 = (TICKS_PER_QUARTER / 4) as u64;
/// Ticks per 4/4 bar.
const BAR: u64 = 4 * TICKS_PER_QUARTER as u64;
/// Weight of a note in the pitch histogram decays by this per new note.
const DECAY: f32 = 0.9;
const PHASE_DECAY: f32 = 0.995;
/// Pitch classes below this share of the strongest one are out of the scale.
const SCALE_THRESHOLD: f32 = 0.15;
/// Fills play this much softer than their neighbours.
const GHOST: f32 = 0.6;

/// GM kit pieces by role, in order of preference for drum ghost notes.
const TIMEKEEPERS: [u8; 10] = [42, 44, 46, 51, 53, 59, 54, 69, 70, 82];
const SNARES: [u8; 3] = [38, 40, 37];
const KICKS: [u8; 2] = [35, 36];

pub struct Infill {
    strength: f32,
    drums: bool,
    /// Decayed counts per pitch class (melodic) or per pitch (drums).
    pitch_classes: [f32; 12],
    pitches: [f32; 128],
    /// Mean velocity per pitch for drum ghosts.
    velocities: [f32; 128],
    last_pitch: Option<u8>,
    last_velocity: f32,
    /// Decayed counts of onset positions within a 16th, for the grid phase.
    phases: [f32; GRID as usize],
}

impl Infill {
    pub fn new(strength: f32) -> Self {
        let mut infill = Self {
            strength: 0.0,
            drums: false,
            pitch_classes: [0.0; 12],
            pitches: [0.0; 128],
            velocities: [0.0; 128],
            last_pitch: None,
            last_velocity: 0.8,
            phases: [0.0; GRID as usize],
        };
        infill.set_strength(strength);
        infill
    }

    pub fn set_strength(&mut self, strength: f32) {
        self.strength = if strength.is_finite() {
            strength.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    /// Drum mode: fill with the most used kit piece and never split notes.
    pub fn set_drums(&mut self, drums: bool) {
        self.drums = drums;
    }

    /// Densify `events` (pairs of note-on/note-off, in time order) starting
    /// at `start_tick`, appending to `out`.
    pub fn process(&mut self, events: &[MusicEvent], start_tick: u64, out: &mut Vec<MusicEvent>) {
        if self.strength <= 0.0 {
            out.extend_from_slice(events);
            return;
        }
        let mut cursor = start_tick;
        let mut index = 0;
        while index < events.len() {
            let event = events[index];
            match event.kind {
                MusicEventKind::NoteOn { pitch, velocity } => {
                    let end = match events.get(index + 1) {
                        Some(next) if matches!(next.kind, MusicEventKind::NoteOff { .. }) => {
                            next.tick.max(event.tick + 1)
                        }
                        _ => event.tick + 1,
                    };
                    if event.tick > cursor {
                        self.fill(cursor, event.tick, Some((pitch, velocity)), out);
                    }
                    self.split(event.tick, end, pitch, velocity, out);
                    self.observe(event.tick, pitch, velocity);
                    // A drum hit occupies one 16th whatever its written length.
                    let busy_until = if self.drums {
                        end.min(event.tick + GRID)
                    } else {
                        end
                    };
                    cursor = cursor.max(busy_until);
                    index += 2;
                }
                MusicEventKind::NoteOff { .. } => index += 1,
                MusicEventKind::Restart => {
                    if event.tick > cursor {
                        self.fill(cursor, event.tick, None, out);
                    }
                    cursor = event.tick;
                    index += 1;
                }
            }
        }
    }

    fn observe(&mut self, tick: u64, pitch: u8, velocity: f32) {
        let pitch = pitch.min(127);
        for weight in self.phases.iter_mut() {
            *weight *= PHASE_DECAY;
        }
        self.phases[(tick % GRID) as usize] += 1.0;
        for weight in self.pitch_classes.iter_mut() {
            *weight *= DECAY;
        }
        for weight in self.pitches.iter_mut() {
            *weight *= DECAY;
        }
        self.pitch_classes[usize::from(pitch % 12)] += 1.0;
        let p = usize::from(pitch);
        self.velocities[p] = if self.pitches[p] > 0.0 {
            0.7 * self.velocities[p] + 0.3 * velocity
        } else {
            velocity
        };
        self.pitches[p] += 1.0;
        self.last_pitch = Some(pitch);
        self.last_velocity = velocity;
    }

    /// Repeat a long melodic note at grid-aligned power-of-two lengths.
    fn split(&self, start: u64, end: u64, pitch: u8, velocity: f32, out: &mut Vec<MusicEvent>) {
        let segment = self.segment_ticks();
        let mut tick = start;
        while tick < end {
            let next = if self.drums {
                end
            } else {
                // Next multiple of `segment` after `tick`, so repeats land on the grid.
                ((tick / segment) + 1) * segment
            };
            let stop = next.min(end);
            push_note(out, tick, stop, pitch, velocity);
            tick = stop;
        }
    }

    /// Longest repeat length: a quarter at low strength down to a 16th.
    fn segment_ticks(&self) -> u64 {
        let steps = (self.strength * 2.0).round() as u32; // 0, 1, 2
        (4 * GRID) >> steps
    }

    /// Offset of the line's grid within a 16th (most common onset phase).
    fn grid_phase(&self) -> u64 {
        self.phases
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
            .map_or(0, |(phase, _)| phase as u64)
    }

    /// Fill the silence `[start, end)` with Euclidean onsets on the grid.
    fn fill(&mut self, start: u64, end: u64, next: Option<(u8, f32)>, out: &mut Vec<MusicEvent>) {
        let phase = self.grid_phase();
        // Work in grid time (shifted by the phase), then shift back.
        let (start, end) = (start.saturating_sub(phase), end.saturating_sub(phase));
        let first_slot = start.div_ceil(GRID);
        // A fill note lasts one 16th and must end by `end`.
        let last_slot = (end / GRID).saturating_sub(1);
        if end < GRID || last_slot < first_slot {
            return;
        }
        let slots: Vec<u64> = (first_slot..=last_slot).map(|s| s * GRID).collect();
        let n = slots.len();
        let k = ((self.strength * n as f32).round() as usize).min(n);
        if k == 0 {
            return;
        }
        let onsets: Vec<u64> = euclidean_on_strong_beats(&slots, k)
            .into_iter()
            .map(|tick| tick + phase)
            .collect();
        let neighbours_velocity = match next {
            Some((_, velocity)) => 0.5 * (self.last_velocity + velocity),
            None => self.last_velocity,
        };
        for (j, &tick) in onsets.iter().enumerate() {
            let (pitch, velocity) = if self.drums {
                match self.ghost_pitch() {
                    Some(p) => (p, GHOST * self.velocities[usize::from(p)]),
                    None => return,
                }
            } else {
                let Some(from) = self.last_pitch else { return };
                let to = next.map_or(from, |(p, _)| p);
                let t = (j + 1) as f32 / (onsets.len() + 1) as f32;
                let target = f32::from(from) + t * (f32::from(to) - f32::from(from));
                (
                    self.snap_to_scale(target, from),
                    GHOST * neighbours_velocity,
                )
            };
            push_note(out, tick, tick + GRID, pitch, velocity.clamp(0.05, 1.0));
        }
    }

    /// Drum ghost piece: the most used recent timekeeper, else snare, else
    /// any non-kick piece.
    fn ghost_pitch(&self) -> Option<u8> {
        let most_used = |candidates: &mut dyn Iterator<Item = u8>| -> Option<u8> {
            candidates
                .map(|p| (p, self.pitches[usize::from(p)]))
                .filter(|(_, weight)| *weight > 0.0)
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(p, _)| p)
        };
        most_used(&mut TIMEKEEPERS.iter().copied())
            .or_else(|| most_used(&mut SNARES.iter().copied()))
            .or_else(|| most_used(&mut (0u8..128).filter(|p| !KICKS.contains(p))))
    }

    /// Nearest pitch to `target` whose class is in the empirical scale; ties
    /// go to the pitch closer to `anchor` (less motion).
    fn snap_to_scale(&self, target: f32, anchor: u8) -> u8 {
        let strongest = self.pitch_classes.iter().copied().fold(0.0f32, f32::max);
        let in_scale = |pitch: i32| {
            strongest <= 0.0
                || self.pitch_classes[pitch.rem_euclid(12) as usize] >= SCALE_THRESHOLD * strongest
        };
        let centre = target.round() as i32;
        let mut best: Option<(f32, i32, i32)> = None;
        for pitch in (centre - 6)..=(centre + 6) {
            if !(0..=127).contains(&pitch) || !in_scale(pitch) {
                continue;
            }
            let key = (
                (pitch as f32 - target).abs(),
                (pitch - i32::from(anchor)).abs(),
                pitch,
            );
            if best.is_none_or(|b| (key.0, key.1) < (b.0, b.1)) {
                best = Some(key);
            }
        }
        best.map_or(anchor, |(_, _, pitch)| pitch as u8)
    }
}

fn push_note(out: &mut Vec<MusicEvent>, start: u64, end: u64, pitch: u8, velocity: f32) {
    out.push(MusicEvent {
        tick: start,
        kind: MusicEventKind::NoteOn { pitch, velocity },
    });
    out.push(MusicEvent {
        tick: end.max(start + 1),
        kind: MusicEventKind::NoteOff { pitch },
    });
}

/// Metric strength of a tick in 4/4: bar 4, half bar 3, beat 2, 8th 1, else 0.
pub fn metric_weight(tick: u64) -> u32 {
    [BAR, BAR / 2, BAR / 4, BAR / 8]
        .iter()
        .position(|&period| tick.is_multiple_of(period))
        .map_or(0, |level| 4 - level as u32)
}

/// Pick `k` of `slots` as evenly as possible (Bresenham: slot `i` is an onset
/// when `(i + r)·k mod n < k`), choosing the rotation `r` whose onsets carry
/// the most metric weight. Ties go to the smallest rotation.
pub fn euclidean_on_strong_beats(slots: &[u64], k: usize) -> Vec<u64> {
    let n = slots.len();
    if k == 0 || n == 0 {
        return Vec::new();
    }
    let pattern = |r: usize| -> Vec<u64> {
        (0..n)
            .filter(|&i| ((i + r) * k) % n < k)
            .map(|i| slots[i])
            .collect()
    };
    (0..n)
        .map(|r| {
            let onsets = pattern(r);
            let weight: u32 = onsets.iter().map(|&t| metric_weight(t)).sum();
            (weight, std::cmp::Reverse(r), onsets)
        })
        .max_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)))
        .map(|(_, _, onsets)| onsets)
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn note(tick: u64, end: u64, pitch: u8, velocity: f32) -> [MusicEvent; 2] {
        [
            MusicEvent {
                tick,
                kind: MusicEventKind::NoteOn { pitch, velocity },
            },
            MusicEvent {
                tick: end,
                kind: MusicEventKind::NoteOff { pitch },
            },
        ]
    }

    fn ons(events: &[MusicEvent]) -> Vec<(u64, u8)> {
        events
            .iter()
            .filter_map(|e| match e.kind {
                MusicEventKind::NoteOn { pitch, .. } => Some((e.tick, pitch)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn euclidean_rhythms_are_even_and_land_on_strong_beats() {
        // A full bar of 16ths: 4 onsets -> the four beats; 3 -> tresillo-like
        // 3+3+2 shape starting on the downbeat.
        let bar: Vec<u64> = (0..16).map(|s| s * GRID).collect();
        assert_eq!(euclidean_on_strong_beats(&bar, 4), vec![0, 96, 192, 288]);
        let three = euclidean_on_strong_beats(&bar, 3);
        assert_eq!(three.len(), 3);
        assert_eq!(three[0], 0, "downbeat first");
        let gaps: Vec<u64> = three.windows(2).map(|w| (w[1] - w[0]) / GRID).collect();
        assert!(gaps.iter().all(|g| *g == 5 || *g == 6), "{gaps:?}");
        assert_eq!(metric_weight(0), 4);
        assert_eq!(metric_weight(96), 2);
        assert_eq!(metric_weight(24), 0);
    }

    #[test]
    fn passes_through_at_zero() {
        let events: Vec<MusicEvent> = note(0, 192, 60, 0.7).into_iter().collect();
        let mut out = Vec::new();
        Infill::new(0.0).process(&events, 0, &mut out);
        assert_eq!(out, events);
    }

    #[test]
    fn fills_gaps_on_the_grid_with_passing_tones_in_the_scale() {
        // C major context, then C4 ... (one bar gap) ... G4.
        let mut events = Vec::new();
        for (i, pitch) in [60u8, 62, 64, 65, 67, 69, 71, 72].iter().enumerate() {
            events.extend(note(i as u64 * 48, i as u64 * 48 + 24, *pitch, 0.8));
        }
        events.extend(note(384, 400, 60, 0.8));
        events.extend(note(384 + 384, 384 + 400, 67, 0.8));
        let mut infill = Infill::new(0.5);
        let mut out = Vec::new();
        infill.process(&events, 0, &mut out);
        let filled: Vec<(u64, u8)> = ons(&out)
            .into_iter()
            .filter(|(t, _)| *t > 400 && *t < 768)
            .collect();
        assert!(!filled.is_empty());
        for (tick, pitch) in &filled {
            assert_eq!(tick % GRID, 0, "on the grid");
            assert!(
                [0, 2, 4, 5, 7, 9, 11].contains(&(pitch % 12)),
                "in C major: {pitch}"
            );
            assert!((60..=67).contains(pitch), "between the anchors: {pitch}");
        }
        let pitches: Vec<u8> = filled.iter().map(|f| f.1).collect();
        assert!(
            pitches.windows(2).all(|w| w[0] <= w[1]),
            "rises towards G: {pitches:?}"
        );
        // Pairs stay adjacent for voice IDs.
        for pair in out.chunks(2) {
            assert!(matches!(pair[0].kind, MusicEventKind::NoteOn { .. }));
            assert!(matches!(pair[1].kind, MusicEventKind::NoteOff { .. }));
        }
    }

    #[test]
    fn identical_gaps_get_identical_fills() {
        let mut events = Vec::new();
        for bar in 0..4u64 {
            events.extend(note(bar * 384, bar * 384 + 24, 60, 0.8));
            events.extend(note(bar * 384 + 192, bar * 384 + 216, 64, 0.8));
        }
        let mut out = Vec::new();
        Infill::new(0.5).process(&events, 0, &mut out);
        let per_bar = |bar: u64| -> Vec<u64> {
            ons(&out)
                .iter()
                .filter(|(t, _)| *t >= bar * 384 && *t < (bar + 1) * 384)
                .map(|(t, _)| t - bar * 384)
                .collect()
        };
        // Bars 0-2 are each followed by a note; the last bar's tail has no
        // anchor after it and stays empty by design.
        assert_eq!(per_bar(0), per_bar(1));
        assert_eq!(per_bar(1), per_bar(2));
    }

    #[test]
    fn drum_mode_ghosts_the_most_used_piece_and_keeps_hits_short() {
        let mut events = Vec::new();
        for i in 0..8u64 {
            events.extend(note(i * 48, i * 48 + 10, 42, 0.7)); // hats on 8ths
        }
        events.extend(note(384, 394, 36, 1.0));
        events.extend(note(768, 778, 38, 1.0));
        let mut infill = Infill::new(0.5);
        infill.set_drums(true);
        let mut out = Vec::new();
        infill.process(&events, 0, &mut out);
        let fills: Vec<&MusicEvent> = out
            .iter()
            .filter(|e| e.tick > 394 && e.tick < 768)
            .filter(|e| matches!(e.kind, MusicEventKind::NoteOn { .. }))
            .collect();
        assert!(!fills.is_empty());
        for fill in fills {
            match fill.kind {
                MusicEventKind::NoteOn { pitch, velocity } => {
                    assert_eq!(pitch, 42);
                    assert!(velocity < 0.7, "ghost velocity {velocity}");
                }
                _ => unreachable!(),
            }
        }
        // The kick isn't split into repeats.
        assert_eq!(ons(&out).iter().filter(|(_, p)| *p == 36).count(), 1);
    }

    #[test]
    fn long_melodic_notes_split_on_the_grid_keeping_velocity() {
        let events: Vec<MusicEvent> = note(0, 192, 60, 0.9).into_iter().collect();
        let mut out = Vec::new();
        Infill::new(0.5).process(&events, 0, &mut out);
        assert_eq!(ons(&out), vec![(0, 60), (48, 60), (96, 60), (144, 60)]);
        assert!(out.iter().all(|e| match e.kind {
            MusicEventKind::NoteOn { velocity, .. } => (velocity - 0.9).abs() < 1e-6,
            _ => true,
        }));
    }

    #[test]
    fn fills_follow_the_lines_grid_phase() {
        // A line on a grid shifted by 8 ticks.
        let mut events = Vec::new();
        for i in 0..8u64 {
            events.extend(note(8 + i * 48, 8 + i * 48 + 24, 60, 0.8));
        }
        events.extend(note(8 + 768, 8 + 790, 60, 0.8));
        let mut out = Vec::new();
        Infill::new(0.5).process(&events, 0, &mut out);
        assert!(
            ons(&out).iter().all(|(t, _)| t % GRID == 8),
            "{:?}",
            ons(&out)
        );
    }

    #[test]
    fn drum_gaps_are_measured_between_onsets() {
        // Drum-encoded hits last until the next one, leaving no silence.
        let mut events = Vec::new();
        for i in 0..4u64 {
            events.extend(note(i * 96, (i + 1) * 96, 42, 0.9)); // hat every beat
        }
        events.extend(note(384, 480, 38, 0.9));
        let mut infill = Infill::new(0.5);
        infill.set_drums(true);
        let mut out = Vec::new();
        infill.process(&events, 0, &mut out);
        assert!(
            ons(&out).len() > 5,
            "ghost notes between the kicks: {:?}",
            ons(&out)
        );
    }

    /// Mirrors the plugin's `density_passes_through_at_zero_and_fills_gaps_at_half`.
    #[test]
    fn plugin_contract_example() {
        let mut events: Vec<MusicEvent> = note(0, 192, 60, 0.8).into_iter().collect();
        events.extend(note(240, 241, 62, 0.8));
        let mut out = Vec::new();
        Infill::new(0.5).process(&events, 0, &mut out);
        let onsets: Vec<u64> = ons(&out).iter().map(|(t, _)| *t).collect();
        assert_eq!(onsets, vec![0, 48, 96, 144, 192, 240]);
        assert_eq!(ons(&out)[4].1, 60, "snapped to the only pitch class seen");
    }

    #[test]
    fn drum_ghosts_prefer_timekeepers_then_snare_never_kick() {
        let run = |pitches: &[u8]| -> Vec<u8> {
            let mut events = Vec::new();
            for (i, &p) in pitches.iter().enumerate() {
                events.extend(note(i as u64 * 96, i as u64 * 96 + 10, p, 0.9));
            }
            events.extend(note(1536, 1546, 36, 0.9));
            let mut infill = Infill::new(0.5);
            infill.set_drums(true);
            let mut out = Vec::new();
            infill.process(&events, 0, &mut out);
            let originals: std::collections::HashSet<u64> = (0..=pitches.len() as u64)
                .map(|i| i * 96)
                .chain([1536])
                .collect();
            ons(&out)
                .into_iter()
                .filter(|(t, _)| !originals.contains(t))
                .map(|(_, p)| p)
                .collect()
        };
        // Kick-heavy with a few hats: ghosts go on the hat.
        let fills = run(&[36, 36, 42, 36, 36, 36, 42, 36]);
        assert!(
            !fills.is_empty() && fills.iter().all(|p| *p == 42),
            "{fills:?}"
        );
        // Kick and snare only: ghost snares.
        let fills = run(&[36, 38, 36, 38, 36, 38]);
        assert!(
            !fills.is_empty() && fills.iter().all(|p| *p == 38),
            "{fills:?}"
        );
        // Kicks only: no ghost notes at all.
        assert!(run(&[36, 36, 36, 36]).is_empty());
    }
}
