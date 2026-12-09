//! Mapping between MIDI pitches and note-token indices.

use serde::{Deserialize, Serialize};

/// How pitches become note tokens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PitchMap {
    /// One token per MIDI pitch, `N0`..`N127`.
    #[default]
    Identity,
    /// General MIDI percussion reduced to nine kit pieces. Pieces outside the
    /// kit (latin percussion, cowbell, ...) are dropped.
    GmDrums,
}

/// (symbol, playback pitch, GM pitches folded into it)
const GM_DRUM_CLASSES: [(&str, u8, &[u8]); 9] = [
    ("Kick", 36, &[35, 36]),
    ("Snare", 38, &[37, 38, 39, 40]),
    ("HatClosed", 42, &[42, 44]),
    ("HatOpen", 46, &[46]),
    ("TomLow", 45, &[41, 43, 45]),
    ("TomMid", 47, &[47, 48]),
    ("TomHigh", 50, &[50]),
    ("Crash", 49, &[49, 52, 55, 57]),
    ("Ride", 51, &[51, 53, 59]),
];

impl PitchMap {
    pub fn symbols(self) -> Vec<String> {
        match self {
            Self::Identity => (0..128).map(|pitch| format!("N{pitch}")).collect(),
            Self::GmDrums => GM_DRUM_CLASSES
                .iter()
                .map(|(name, _, _)| name.to_string())
                .collect(),
        }
    }

    pub fn len(self) -> usize {
        match self {
            Self::Identity => 128,
            Self::GmDrums => GM_DRUM_CLASSES.len(),
        }
    }

    pub fn is_empty(self) -> bool {
        false
    }

    /// Token index for a pitch, or `None` if the map drops it.
    pub fn index(self, pitch: u8) -> Option<usize> {
        match self {
            Self::Identity => (pitch < 128).then_some(pitch as usize),
            Self::GmDrums => GM_DRUM_CLASSES
                .iter()
                .position(|(_, _, pitches)| pitches.contains(&pitch)),
        }
    }

    /// Pitch played for a token index.
    pub fn pitch(self, index: usize) -> u8 {
        match self {
            Self::Identity => index.min(127) as u8,
            Self::GmDrums => GM_DRUM_CLASSES[index.min(GM_DRUM_CLASSES.len() - 1)].1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gm_drum_classes_round_trip_their_playback_pitch() {
        let map = PitchMap::GmDrums;
        for index in 0..map.len() {
            assert_eq!(map.index(map.pitch(index)), Some(index));
        }
        assert_eq!(map.index(44), map.index(42)); // pedal hat -> closed hat
        assert_eq!(map.index(56), None); // cowbell dropped
        assert_eq!(PitchMap::Identity.index(60), Some(60));
    }
}
