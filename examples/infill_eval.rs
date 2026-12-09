//! Compare the plugin's old pentatonic density filler with `sp_midi::infill`
//! on real tracks.
//!
//!   cargo run --release --example infill_eval -- DIR [--drums] [--limit N]
//!
//! DIR holds `.tok` files (with codec.json). For each strength, reports how
//! many notes were added and what the additions do: grid alignment, whether
//! fill pitches belong to the track's own pitch set, melodic jump size, and
//! bar repetition of the result.

use sp_midi::codec::{notes_from_events, CodecSpec, MusicEvent, MusicEventKind};
use sp_midi::infill::Infill;
use sp_midi::metrics;
use sp_midi::midi::Note;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

/// The plugin's DensityProcessor before this change, copied verbatim apart
/// from the constant.
struct OldDensity {
    strength: f32,
    max_ticks: u64,
    fill_gap: u64,
    last_pitch: u8,
    note_index: usize,
}

const TICKS_PER_QUARTER: f64 = 96.0;

impl OldDensity {
    fn new(strength: f32) -> Self {
        let mut p = Self {
            strength: 0.0,
            max_ticks: 96,
            fill_gap: 48,
            last_pitch: 60,
            note_index: 0,
        };
        p.set_strength(strength);
        p
    }
    fn set_strength(&mut self, strength: f32) {
        let strength = strength.clamp(0.0, 1.0);
        self.strength = strength;
        self.max_ticks = (TICKS_PER_QUARTER - 72.0 * f64::from(strength))
            .round()
            .max(1.0) as u64;
        self.fill_gap = (TICKS_PER_QUARTER / 2.0 - 24.0 * f64::from(strength))
            .round()
            .max(1.0) as u64;
    }
    fn filler_pitch(&mut self) -> u8 {
        const OFFSETS: [i16; 6] = [0, 3, 5, 7, 10, 12];
        let offset = OFFSETS[self.note_index % OFFSETS.len()];
        self.note_index = self.note_index.wrapping_add(1);
        let pitch = (i16::from(self.last_pitch) + offset).clamp(36, 84) as u8;
        self.last_pitch = pitch;
        pitch
    }
    fn fill_gap(&mut self, start: u64, end: u64, out: &mut Vec<MusicEvent>) {
        if self.strength <= 0.0 || end <= start {
            return;
        }
        let mut cursor = start;
        while cursor < end {
            let remaining = end - cursor;
            if remaining < self.fill_gap {
                break;
            }
            let duration = remaining.min(self.max_ticks).max(1);
            let pitch = self.filler_pitch();
            out.push(MusicEvent {
                tick: cursor,
                kind: MusicEventKind::NoteOn {
                    pitch,
                    velocity: 0.8,
                },
            });
            out.push(MusicEvent {
                tick: cursor + duration,
                kind: MusicEventKind::NoteOff { pitch },
            });
            cursor += self.fill_gap.max(duration);
        }
    }
    fn process(&mut self, events: &[MusicEvent], start_tick: u64, out: &mut Vec<MusicEvent>) {
        let mut cursor = start_tick;
        let mut index = 0;
        while index < events.len() {
            match events[index].kind {
                MusicEventKind::NoteOn { pitch, .. } => {
                    self.fill_gap(cursor, events[index].tick, out);
                    let end = match events.get(index + 1) {
                        Some(next) if matches!(next.kind, MusicEventKind::NoteOff { .. }) => {
                            next.tick.max(events[index].tick + 1)
                        }
                        _ => events[index].tick + 1,
                    };
                    self.last_pitch = pitch;
                    let mut tick = events[index].tick;
                    while tick < end {
                        let duration = (end - tick).min(self.max_ticks).max(1);
                        out.push(MusicEvent {
                            tick,
                            kind: MusicEventKind::NoteOn {
                                pitch,
                                velocity: 0.8,
                            },
                        });
                        out.push(MusicEvent {
                            tick: tick + duration,
                            kind: MusicEventKind::NoteOff { pitch },
                        });
                        tick += duration;
                    }
                    cursor = end;
                    index += 2;
                }
                MusicEventKind::NoteOff { .. } => index += 1,
                MusicEventKind::Restart => {
                    self.fill_gap(cursor, events[index].tick, out);
                    cursor = events[index].tick;
                    index += 1;
                }
            }
        }
    }
}

#[derive(Default)]
struct Tally {
    source_notes: usize,
    added: usize,
    added_on_track_grid: usize,
    added_in_pitch_set: usize,
    added_at_clamp: usize,
    jump_sum: f64,
    jumps: usize,
    outputs: Vec<Vec<Note>>,
}

fn events_of(codec: &dyn sp_midi::codec::Codec, tokens: &[usize]) -> Vec<MusicEvent> {
    let mut decoder = codec.stream_decoder();
    let mut events = Vec::new();
    for &t in tokens {
        decoder.push(t, &mut events);
    }
    events.retain(|e| !matches!(e.kind, MusicEventKind::Restart));
    events
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = PathBuf::from(&args[0]);
    let drums = args.iter().any(|a| a == "--drums");
    let limit = args
        .iter()
        .position(|a| a == "--limit")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(usize::MAX);
    let codec = CodecSpec::for_tokens_dir(&dir)?.build()?;
    let files: Vec<PathBuf> = metrics::token_files(&[dir])?
        .into_iter()
        .take(limit)
        .collect();
    let tracks: Vec<Vec<MusicEvent>> = files
        .iter()
        .map(|f| {
            let tokens = codec.parse(&std::fs::read_to_string(f).unwrap()).unwrap();
            events_of(codec.as_ref(), &tokens)
        })
        .collect();

    let base = metrics::compute(
        &tracks
            .iter()
            .map(|t| notes_from_events(t))
            .collect::<Vec<_>>(),
    );
    println!(
        "{} tracks, {} notes | source: grid {:.3} rep1 {:.2} rep4 {:.2} notes/abar {:.1}",
        tracks.len(),
        base.notes,
        base.grid16_share,
        base.repeat_1,
        base.repeat_4,
        base.notes_per_active_bar
    );
    println!(
        "{:9} {:>4} | {:>6} {:>8} {:>8} {:>7} {:>6} | {:>5} {:>5} {:>5}",
        "infill", "str", "added", "on grid", "in set", "clamped", "jump", "grid", "rep1", "rep4"
    );

    for strength in [0.25f32, 0.5, 0.75] {
        for algorithm in ["old", "new"] {
            let mut tally = Tally::default();
            for track in &tracks {
                let source = notes_from_events(track);
                tally.source_notes += source.len();
                // The track's own pitch set (pitch classes melodic, pitches drums)
                // and grid phase.
                let mut counts: HashMap<u8, usize> = HashMap::new();
                let mut phases = [0usize; 24];
                for n in &source {
                    *counts
                        .entry(if drums { n.pitch } else { n.pitch % 12 })
                        .or_default() += 1;
                    phases[(n.onset % 24) as usize] += 1;
                }
                let phase = (0..24).max_by_key(|&p| phases[p]).unwrap_or(0) as u32;
                let mut ranked: Vec<(u8, usize)> = counts.into_iter().collect();
                ranked.sort_by(|a, b| b.1.cmp(&a.1));
                let set: HashSet<u8> = ranked
                    .iter()
                    .take(if drums { 3 } else { 7 })
                    .map(|r| r.0)
                    .collect();

                let mut out = Vec::new();
                if algorithm == "old" {
                    OldDensity::new(strength).process(track, 0, &mut out);
                } else {
                    let mut infill = Infill::new(strength);
                    infill.set_drums(drums);
                    infill.process(track, 0, &mut out);
                }
                let result = notes_from_events(&out);
                let original: HashSet<(u32, u8)> =
                    source.iter().map(|n| (n.onset, n.pitch)).collect();
                let mut previous: Option<u8> = None;
                let mut sorted = result.clone();
                sorted.sort_by_key(|n| (n.onset, n.pitch));
                for n in &sorted {
                    if !original.contains(&(n.onset, n.pitch)) {
                        tally.added += 1;
                        tally.added_on_track_grid += usize::from(n.onset % 24 == phase);
                        let key = if drums { n.pitch } else { n.pitch % 12 };
                        tally.added_in_pitch_set += usize::from(set.contains(&key));
                        tally.added_at_clamp += usize::from(n.pitch == 84 || n.pitch == 36);
                    }
                    if let Some(p) = previous {
                        tally.jump_sum += f64::from(n.pitch.abs_diff(p));
                        tally.jumps += 1;
                    }
                    previous = Some(n.pitch);
                }
                tally.outputs.push(result);
            }
            let m = metrics::compute(&tally.outputs);
            let share = |x: usize| x as f64 / tally.added.max(1) as f64;
            println!(
                "{:9} {:>4.2} | {:>5.0}% {:>8.3} {:>8.3} {:>7.3} {:>6.2} | {:>5.3} {:>5.2} {:>5.2}",
                algorithm,
                strength,
                100.0 * tally.added as f64 / tally.source_notes.max(1) as f64,
                share(tally.added_on_track_grid),
                share(tally.added_in_pitch_set),
                share(tally.added_at_clamp),
                tally.jump_sum / tally.jumps.max(1) as f64,
                m.grid16_share,
                m.repeat_1,
                m.repeat_4,
            );
        }
    }
    Ok(())
}
