//! Several parts that play together: bass, chords and melody.
//!
//! Accompaniment is split into pieces that only meet through these types, so
//! each can be swapped or added to on its own (docs/accompany.md):
//!
//! * [`Role`] and [`Score`]: who plays what.
//! * [`source`] and [`label`]: a MIDI file's instruments, and their roles.
//! * [`mode`]: when the input is known (live, a loop).
//! * [`accompany`]: the [`accompany::Accompanist`] interface, and the
//!   [`accompany::Band`] that plays one in a mode.
//! * [`harmony`] and [`model`]: accompanists, by rules and trained.
//! * [`dataset`]: training streams in the `frames` codec.

pub mod accompany;
pub mod dataset;
pub mod harmony;
pub mod label;
pub mod mode;
pub mod model;
pub mod source;

use serde::{Deserialize, Serialize};

use crate::midi::Note;

/// What a part does in the music. A new role goes at the end: checkpoints list
/// the roles they were trained with, and sets of roles are stored as bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    Bass,
    Chords,
    Melody,
}

impl Role {
    pub const ALL: [Role; 3] = [Role::Bass, Role::Chords, Role::Melody];

    /// Prefix of the role's pitch tokens.
    pub fn letter(self) -> char {
        match self {
            Role::Bass => 'B',
            Role::Chords => 'C',
            Role::Melody => 'M',
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Role::Bass => "bass",
            Role::Chords => "chords",
            Role::Melody => "melody",
        }
    }
}

/// A set of roles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RoleSet(u8);

impl RoleSet {
    pub const EMPTY: RoleSet = RoleSet(0);

    pub fn of(roles: impl IntoIterator<Item = Role>) -> Self {
        roles.into_iter().fold(Self::EMPTY, Self::with)
    }

    pub fn from_bits(bits: u8) -> Self {
        Self(bits)
    }

    pub fn bits(self) -> u8 {
        self.0
    }

    pub fn with(self, role: Role) -> Self {
        Self(self.0 | 1 << role as u8)
    }

    pub fn contains(self, role: Role) -> bool {
        self.0 & (1 << role as u8) != 0
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub fn iter(self) -> impl Iterator<Item = Role> {
        Role::ALL
            .into_iter()
            .filter(move |role| self.contains(*role))
    }
}

/// A note and who plays it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoleNote {
    pub role: Role,
    pub note: Note,
}

/// Parts on one timeline, in order of onset.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Score {
    notes: Vec<RoleNote>,
}

impl Score {
    pub fn new(mut notes: Vec<RoleNote>) -> Self {
        notes.sort_by_key(|n| (n.note.onset, n.role, n.note.pitch));
        Self { notes }
    }

    pub fn from_parts(parts: impl IntoIterator<Item = (Role, Vec<Note>)>) -> Self {
        Self::new(
            parts
                .into_iter()
                .flat_map(|(role, notes)| {
                    notes.into_iter().map(move |note| RoleNote { role, note })
                })
                .collect(),
        )
    }

    pub fn notes(&self) -> &[RoleNote] {
        &self.notes
    }

    pub fn part(&self, role: Role) -> Vec<Note> {
        let of_role = self.notes.iter().filter(|n| n.role == role);
        of_role.map(|n| n.note).collect()
    }

    pub fn roles(&self) -> RoleSet {
        RoleSet::of(self.notes.iter().map(|n| n.role))
    }

    pub fn only(&self, roles: RoleSet) -> Score {
        let kept = self.notes.iter().filter(|n| roles.contains(n.role));
        Score {
            notes: kept.copied().collect(),
        }
    }

    /// Notes starting in `from..to`.
    pub fn starting_in(&self, from: u32, to: u32) -> &[RoleNote] {
        let index = |tick| self.notes.partition_point(|n| n.note.onset < tick);
        let start = index(from);
        &self.notes[start..index(to).max(start)]
    }

    /// Cut to `from..to` and moved so `from` is tick 0.
    pub fn slice(&self, from: u32, to: u32) -> Score {
        let moved = self.starting_in(from, to).iter().map(|n| RoleNote {
            role: n.role,
            note: Note {
                onset: n.note.onset - from,
                duration: n.note.duration.min(to - n.note.onset),
                ..n.note
            },
        });
        Score {
            notes: moved.collect(),
        }
    }

    /// Moved by semitones; notes leaving the MIDI range are dropped.
    pub fn transpose(&self, semitones: i32) -> Score {
        let moved = self.notes.iter().filter_map(|n| {
            let pitch = u8::try_from(i32::from(n.note.pitch) + semitones).ok()?;
            (pitch < 128).then_some(RoleNote {
                role: n.role,
                note: Note { pitch, ..n.note },
            })
        });
        Score {
            notes: moved.collect(),
        }
    }
}
