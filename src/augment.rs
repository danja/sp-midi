//! Copies of a piece in another key or at another speed, for small corpora.
//!
//! Extraction writes one stream per variant. Use it on training files only:
//! `split-validation --split-by song` keeps the variants of a song together.

use std::fmt;
use std::str::FromStr;

use crate::midi::Note;

/// Separates a song's name from its variant in a token file name.
pub const MARK: char = '@';

/// Transposition in semitones and length in percent, written `3:105`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Variant {
    pub semitones: i8,
    pub stretch: u32,
}

impl Default for Variant {
    fn default() -> Self {
        Self {
            semitones: 0,
            stretch: 100,
        }
    }
}

impl Variant {
    /// Added to the song's file name; nothing for the original.
    pub fn suffix(self) -> String {
        if self == Self::default() {
            String::new()
        } else {
            format!("{MARK}{self}").replace(':', "x")
        }
    }

    /// Notes moved off the MIDI range are dropped.
    pub fn apply(self, notes: &[Note]) -> Vec<Note> {
        let scale = |tick: u32| ((u64::from(tick) * u64::from(self.stretch) + 50) / 100) as u32;
        notes
            .iter()
            .filter_map(|note| {
                let pitch = i16::from(note.pitch) + i16::from(self.semitones);
                let onset = scale(note.onset);
                Some(Note {
                    onset,
                    pitch: u8::try_from(pitch).ok().filter(|pitch| *pitch < 128)?,
                    duration: scale(note.onset + note.duration)
                        .saturating_sub(onset)
                        .max(1),
                    velocity: note.velocity,
                })
            })
            .collect()
    }
}

impl fmt::Display for Variant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.semitones, self.stretch)
    }
}

impl FromStr for Variant {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let error = || format!("expected SEMITONES:PERCENT like -2:105, found {text}");
        let (semitones, stretch) = text.split_once(':').ok_or_else(error)?;
        let variant = Self {
            semitones: semitones.parse().map_err(|_| error())?,
            stretch: stretch.parse().map_err(|_| error())?,
        };
        if !(50..=200).contains(&variant.stretch) {
            return Err(format!("stretch must be 50-200 percent, found {text}"));
        }
        Ok(variant)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moves_pitch_and_time() {
        let note = |onset, pitch, duration| Note {
            onset,
            pitch,
            duration,
            velocity: 64,
        };
        let variant: Variant = "2:110".parse().unwrap();
        assert_eq!(
            variant.apply(&[note(100, 60, 50), note(200, 126, 50)]),
            [note(110, 62, 55)]
        );
        assert_eq!(variant.suffix(), "@2x110");
        assert_eq!(Variant::default().suffix(), "");
        assert!("2".parse::<Variant>().is_err());
        assert!("0:10".parse::<Variant>().is_err());
    }
}
