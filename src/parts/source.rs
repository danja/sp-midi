//! The instruments in a MIDI file: notes grouped by track, channel and program.
//! `midi::extract_notes` only keeps tracks, which is too coarse to tell a bass
//! from the piano in a file with everything on one track.

use anyhow::{bail, Result};
use midly::{MetaMessage, MidiMessage, Smf, Timing, TrackEventKind};
use std::collections::BTreeMap;

use crate::midi::Note;
use crate::tokens::TICKS_PER_QUARTER;

#[derive(Clone, Debug, Default)]
pub struct Instrument {
    /// Name of its track, in lower case. Often empty, sometimes nonsense.
    pub name: String,
    pub channel: u8,
    /// General MIDI program, from 0.
    pub program: u8,
    pub notes: Vec<Note>,
}

#[derive(Clone, Debug, Default)]
pub struct SourceFile {
    pub instruments: Vec<Instrument>,
    /// Every time signature is 4/4, or there are none.
    pub four_four: bool,
}

pub fn read(bytes: &[u8]) -> Result<SourceFile> {
    let smf =
        Smf::parse(bytes).map_err(|error| anyhow::anyhow!("strict parse failed: {error:?}"))?;
    let ppq = match smf.header.timing {
        Timing::Metrical(ticks) if ticks.as_int() > 0 => u64::from(ticks.as_int()),
        _ => bail!("unsupported timing"),
    };
    let scale =
        |tick: u64| ((tick * u64::from(TICKS_PER_QUARTER) + ppq / 2) / ppq).min(1 << 30) as u32;
    let mut file = SourceFile {
        four_four: true,
        ..SourceFile::default()
    };
    for track in &smf.tracks {
        let mut name = String::new();
        let mut programs = [0u8; 16];
        let mut open: BTreeMap<(u8, u8), (u32, u8, u8)> = BTreeMap::new();
        let mut parts: BTreeMap<(u8, u8), Vec<Note>> = BTreeMap::new();
        let mut tick = 0u64;
        for event in track {
            tick += u64::from(event.delta.as_int());
            let now = scale(tick);
            let (channel, message) = match event.kind {
                TrackEventKind::Midi { channel, message } => (channel.as_int(), message),
                TrackEventKind::Meta(MetaMessage::TimeSignature(4, 2, _, _)) => continue,
                TrackEventKind::Meta(MetaMessage::TimeSignature(..)) => {
                    file.four_four = false;
                    continue;
                }
                TrackEventKind::Meta(MetaMessage::TrackName(text)) => {
                    name = String::from_utf8_lossy(text).to_lowercase();
                    continue;
                }
                _ => continue,
            };
            let (key, strike) = match message {
                MidiMessage::ProgramChange { program } => {
                    programs[usize::from(channel)] = program.as_int();
                    continue;
                }
                MidiMessage::NoteOn { key, vel } => (key.as_int(), vel.as_int()),
                MidiMessage::NoteOff { key, .. } => (key.as_int(), 0),
                _ => continue,
            };
            if let Some((onset, velocity, program)) = open.remove(&(channel, key)) {
                if now > onset {
                    parts.entry((channel, program)).or_default().push(Note {
                        onset,
                        pitch: key,
                        duration: now - onset,
                        velocity,
                    });
                }
            }
            if strike > 0 {
                open.insert(
                    (channel, key),
                    (now, strike, programs[usize::from(channel)]),
                );
            }
        }
        for ((channel, program), mut notes) in parts {
            notes.sort_by_key(|note| (note.onset, note.pitch));
            file.instruments.push(Instrument {
                name: name.clone(),
                channel,
                program,
                notes,
            });
        }
    }
    Ok(file)
}
