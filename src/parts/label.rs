//! Which instrument in a file is the bass, the chords or the melody.
//!
//! Rules on the General MIDI program, the track name, how many notes start
//! together and how high it plays. Each role gets one instrument, so an
//! accompaniment sounds like players and not like a whole arrangement.

use std::collections::BTreeSet;

use super::source::{Instrument, SourceFile};
use super::{Role, Score};
use crate::midi::{Note, DRUM_CHANNEL};

/// Ticks in a 4/4 bar.
pub const BAR: u32 = crate::tokens::TICKS_PER_QUARTER * 4;

/// An instrument with fewer notes than this has no role.
const MIN_NOTES: usize = 32;

const MELODY_WORDS: [&str; 7] = ["melod", "vocal", "voice", "lead", "sing", "gesang", "canto"];

/// What the rules look at.
#[derive(Clone, Copy, Debug)]
struct Traits {
    /// Notes per distinct onset.
    together: f32,
    mean_pitch: f32,
    bars: usize,
}

fn traits(notes: &[Note]) -> Traits {
    // Onsets within a 32nd triplet count as together.
    let onsets: BTreeSet<u32> = notes.iter().map(|note| (note.onset + 4) / 8).collect();
    let bars: BTreeSet<u32> = notes.iter().map(|note| note.onset / BAR).collect();
    let pitches: f32 = notes.iter().map(|note| f32::from(note.pitch)).sum();
    Traits {
        together: notes.len() as f32 / onsets.len().max(1) as f32,
        mean_pitch: pitches / notes.len().max(1) as f32,
        bars: bars.len(),
    }
}

/// The role an instrument could play, and how well it fits against others that
/// could play the same one.
fn role_of(instrument: &Instrument) -> Option<(Role, f32)> {
    if instrument.channel == DRUM_CHANNEL || instrument.notes.len() < MIN_NOTES {
        return None;
    }
    let t = traits(&instrument.notes);
    let bars = t.bars as f32;
    let named_melody = MELODY_WORDS
        .iter()
        .any(|word| instrument.name.contains(word));
    let bass = (32..40).contains(&instrument.program) || instrument.name.contains("bass");
    // From 112 on General MIDI has percussion and sound effects.
    if instrument.program >= 112 {
        None
    } else if bass && t.mean_pitch < 60.0 && t.together < 1.5 {
        Some((Role::Bass, bars))
    } else if named_melody && t.together < 1.5 && t.mean_pitch >= 50.0 {
        Some((Role::Melody, 1000.0 + bars))
    } else if t.together >= 1.8 && (45.0..80.0).contains(&t.mean_pitch) {
        Some((Role::Chords, bars))
    } else if t.together < 1.15 && t.mean_pitch >= 60.0 {
        // A single line up high. More bars first, then the higher one.
        Some((Role::Melody, bars + t.mean_pitch / 10.0))
    } else {
        None
    }
}

/// The best instrument for each role that has one.
pub fn label(file: &SourceFile) -> Score {
    let candidates: Vec<(Role, f32, &Instrument)> = file
        .instruments
        .iter()
        .filter_map(|instrument| role_of(instrument).map(|(role, fit)| (role, fit, instrument)))
        .collect();
    Score::from_parts(Role::ALL.into_iter().filter_map(|role| {
        let of_role = candidates.iter().filter(|(r, _, _)| *r == role);
        let best = of_role.max_by(|a, b| a.1.total_cmp(&b.1))?;
        Some((role, best.2.notes.clone()))
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(name: &str, program: u8, chord: &[u8]) -> Instrument {
        let notes = (0..40).flat_map(|i| {
            chord.iter().map(move |&pitch| Note {
                onset: i * 48,
                pitch,
                duration: 40,
                velocity: 90,
            })
        });
        Instrument {
            name: name.into(),
            channel: 0,
            program,
            notes: notes.collect(),
        }
    }

    #[test]
    fn roles_come_from_program_name_and_texture() {
        let file = SourceFile {
            instruments: vec![
                part("", 33, &[36]),
                part("", 0, &[60, 64, 67]),
                part("flute", 73, &[84]),
                part("vocals", 53, &[67]),
                part("gunshot", 127, &[60]),
            ],
            four_four: true,
        };
        let score = label(&file);
        assert_eq!(score.part(Role::Bass)[0].pitch, 36);
        assert_eq!(score.part(Role::Chords).len(), 120);
        // The named one wins over a higher unnamed line.
        assert_eq!(score.part(Role::Melody)[0].pitch, 67);
    }

    #[test]
    fn drums_and_short_parts_have_no_role() {
        let mut drums = part("bass drum", 0, &[36]);
        drums.channel = DRUM_CHANNEL;
        let mut short = part("melody", 0, &[72]);
        short.notes.truncate(10);
        let file = SourceFile {
            instruments: vec![drums, short],
            four_four: true,
        };
        assert!(label(&file).notes().is_empty());
    }
}
