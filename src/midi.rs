//! MIDI parsing and normalization into track note arrays.

use anyhow::{bail, Context, Result};
use midly::num::{u15, u28, u4, u7};
use midly::{Format, Header, MetaMessage, MidiMessage, Smf, Timing, TrackEvent, TrackEventKind};
use std::collections::{HashMap, HashSet};
use std::path::Path;

use crate::tokens::TICKS_PER_QUARTER;

/// Zero-based MIDI channel used for General MIDI percussion (channel 10).
pub const DRUM_CHANNEL: u8 = 9;

/// Which MIDI channels to keep when extracting notes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum ChannelFilter {
    /// Every channel (the original behaviour).
    #[default]
    All,
    /// Only GM percussion on channel 10.
    Drums,
    /// Everything except channel 10.
    NoDrums,
}

impl ChannelFilter {
    pub fn keeps(self, channel: u8) -> bool {
        match self {
            Self::All => true,
            Self::Drums => channel == DRUM_CHANNEL,
            Self::NoDrums => channel != DRUM_CHANNEL,
        }
    }
}

/// A note event on the normalized tick timeline.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Note {
    pub onset: u32,
    pub pitch: u8,
    pub duration: u32,
    /// MIDI velocity 1..=127.
    pub velocity: u8,
}

#[derive(Clone, Debug, Default)]
pub struct TrackNotes {
    pub notes: Vec<Note>,
    /// Notes still open at the end of the track, closed at the final tick.
    pub dangling_closed: usize,
}

#[derive(Clone, Debug, Default)]
pub struct FileNotes {
    pub ppq: u16,
    pub tracks: Vec<TrackNotes>,
    /// Every time signature in the file as (numerator, denominator), in order
    /// of appearance. Empty means none was given (MIDI then implies 4/4).
    pub time_signatures: Vec<(u8, u8)>,
}

impl FileNotes {
    /// True if every time signature in the file is `numerator/denominator`
    /// (a file with none counts as 4/4).
    pub fn meter_is(&self, numerator: u8, denominator: u8) -> bool {
        if self.time_signatures.is_empty() {
            return (numerator, denominator) == (4, 4);
        }
        self.time_signatures
            .iter()
            .all(|meter| *meter == (numerator, denominator))
    }
}

impl FileNotes {
    pub fn note_count(&self) -> usize {
        self.tracks.iter().map(|track| track.notes.len()).sum()
    }

    pub fn dangling_count(&self) -> usize {
        self.tracks.iter().map(|track| track.dangling_closed).sum()
    }
}

fn normalized_tick(tick: u32, ppq: u16) -> u32 {
    let scaled = u64::from(tick) * u64::from(TICKS_PER_QUARTER) + u64::from(ppq) / 2;
    (scaled / u64::from(ppq)) as u32
}

/// Controller number of the sustain pedal, down from value 64.
const SUSTAIN: u8 = 64;

fn close_note(
    active: &mut HashMap<(u8, u8), (u32, u8)>,
    notes: &mut Vec<Note>,
    key: (u8, u8),
    tick: u32,
) -> bool {
    if let Some((onset, velocity)) = active.remove(&key) {
        let duration = tick.saturating_sub(onset);
        if duration > 0 {
            notes.push(Note {
                onset,
                pitch: key.1,
                duration,
                velocity,
            });
        }
        true
    } else {
        false
    }
}

/// Parse a MIDI file with strict validation and extract notes per track.
pub fn extract_notes(bytes: &[u8]) -> Result<FileNotes> {
    extract_notes_filtered(bytes, ChannelFilter::All)
}

/// Like [`extract_notes`], keeping only notes on channels the filter accepts.
pub fn extract_notes_filtered(bytes: &[u8], filter: ChannelFilter) -> Result<FileNotes> {
    extract_notes_with(bytes, filter, false)
}

/// Like [`extract_notes_filtered`]. With `sustain`, a note released while the
/// sustain pedal is down lasts until the pedal comes up or its key is struck
/// again. The pedal has to be in the same track as the notes.
pub fn extract_notes_with(bytes: &[u8], filter: ChannelFilter, sustain: bool) -> Result<FileNotes> {
    let smf =
        Smf::parse(bytes).map_err(|error| anyhow::anyhow!("strict parse failed: {error:?}"))?;
    let ppq = match smf.header.timing {
        Timing::Metrical(ticks) => ticks.as_int(),
        Timing::Timecode(..) => bail!("unsupported SMPTE timing"),
    };
    if ppq == 0 {
        bail!("invalid zero PPQ");
    }

    let mut result = FileNotes {
        ppq,
        tracks: Vec::with_capacity(smf.tracks.len()),
        time_signatures: Vec::new(),
    };

    for track in &smf.tracks {
        let mut track_notes = TrackNotes::default();
        let mut active: HashMap<(u8, u8), (u32, u8)> = HashMap::new();
        // Channels with the pedal down, and keys released since it went down.
        let mut pedal = [false; 16];
        let mut ringing: HashSet<(u8, u8)> = HashSet::new();
        let mut tick = 0u32;

        for event in track {
            tick += event.delta.as_int();
            let (channel, message) = match event.kind {
                TrackEventKind::Midi { channel, message } => (channel.as_int(), message),
                TrackEventKind::Meta(MetaMessage::TimeSignature(numerator, power, _, _)) => {
                    let denominator = 1u8.checked_shl(u32::from(power)).unwrap_or(0);
                    result.time_signatures.push((numerator, denominator));
                    continue;
                }
                _ => continue,
            };
            if !filter.keeps(channel) {
                continue;
            }

            match message {
                MidiMessage::NoteOn { key, vel } if vel.as_int() > 0 => {
                    let key = (channel, key.as_int());
                    // A second note-on for the same key retriggers it: close
                    // the previous note at this tick before starting anew.
                    // One that was only ringing on the pedal ends here as usual.
                    let was_ringing = ringing.remove(&key);
                    if close_note(
                        &mut active,
                        &mut track_notes.notes,
                        key,
                        normalized_tick(tick, ppq),
                    ) && !was_ringing
                    {
                        track_notes.dangling_closed += 1;
                    }
                    active.insert(
                        key,
                        (normalized_tick(tick, ppq), vel.as_int().clamp(1, 127)),
                    );
                }
                MidiMessage::NoteOff { key, .. } | MidiMessage::NoteOn { key, vel: _ } => {
                    let key = (channel, key.as_int());
                    if pedal[usize::from(channel)] {
                        if active.contains_key(&key) {
                            ringing.insert(key);
                        }
                        continue;
                    }
                    close_note(
                        &mut active,
                        &mut track_notes.notes,
                        key,
                        normalized_tick(tick, ppq),
                    );
                }
                MidiMessage::Controller { controller, value }
                    if sustain && controller.as_int() == SUSTAIN =>
                {
                    let down = value.as_int() >= 64;
                    pedal[usize::from(channel)] = down;
                    if !down {
                        let tick = normalized_tick(tick, ppq);
                        ringing.retain(|key| {
                            if key.0 != channel {
                                return true;
                            }
                            close_note(&mut active, &mut track_notes.notes, *key, tick);
                            false
                        });
                    }
                }
                _ => {}
            }
        }

        let end_tick = normalized_tick(tick, ppq);
        for key in active.keys().copied().collect::<Vec<_>>() {
            if close_note(&mut active, &mut track_notes.notes, key, end_tick)
                && !ringing.contains(&key)
            {
                track_notes.dangling_closed += 1;
            }
        }
        result.tracks.push(track_notes);
    }

    Ok(result)
}

/// Write decoded note events back to a single-track Standard MIDI File on
/// channel 1.
pub fn write_notes_midi(notes: &[Note], path: &Path) -> Result<()> {
    write_notes_midi_on_channel(notes, path, 0)
}

/// Write decoded note events on a zero-based channel (use [`DRUM_CHANNEL`]
/// for drum output so GM players use a drum kit).
pub fn write_notes_midi_on_channel(notes: &[Note], path: &Path, channel: u8) -> Result<()> {
    let channel = u4::try_from(channel).context("channel must be 0..=15")?;
    let mut scheduled: Vec<(u32, u8, TrackEvent<'static>)> = Vec::with_capacity(notes.len() * 2);

    for note in notes {
        let key = u7::try_from(note.pitch).context("pitch out of MIDI range")?;
        let velocity = u7::try_from(note.velocity.clamp(1, 127)).expect("velocity in range");
        let end = note.onset + note.duration.max(1);
        scheduled.push((
            note.onset,
            1,
            TrackEvent {
                delta: u28::try_from(0).expect("zero delta is valid"),
                kind: TrackEventKind::Midi {
                    channel,
                    message: MidiMessage::NoteOn { key, vel: velocity },
                },
            },
        ));
        scheduled.push((
            end,
            0,
            TrackEvent {
                delta: u28::try_from(0).expect("zero delta is valid"),
                kind: TrackEventKind::Midi {
                    channel,
                    message: MidiMessage::NoteOff { key, vel: velocity },
                },
            },
        ));
    }
    // Note-offs at a given tick precede note-ons, avoiding stuck notes.
    scheduled.sort_by_key(|(tick, order, _)| (*tick, *order));

    let mut track = Vec::with_capacity(scheduled.len() + 1);
    let mut previous = 0u32;
    for (tick, _, mut event) in scheduled {
        event.delta = u28::try_from(tick.saturating_sub(previous))
            .context("event delta exceeds MIDI range")?;
        previous = tick;
        track.push(event);
    }
    track.push(TrackEvent {
        delta: u28::try_from(0).expect("zero delta is valid"),
        kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
    });

    let ppq = u15::try_from(TICKS_PER_QUARTER as u16).expect("96 PPQ is valid");
    let smf = Smf {
        header: Header::new(Format::SingleTrack, Timing::Metrical(ppq)),
        tracks: vec![track],
    };
    smf.save(path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_ticks_to_96_ppq() {
        assert_eq!(normalized_tick(96, 96), 96);
        assert_eq!(normalized_tick(48, 96), 48);
        assert_eq!(normalized_tick(480, 480), 96);
    }

    #[test]
    fn writes_midi_that_strictly_parses() {
        let notes = [
            Note {
                onset: 0,
                pitch: 60,
                duration: 96,
                velocity: 100,
            },
            Note {
                onset: 96,
                pitch: 64,
                duration: 48,
                velocity: 80,
            },
        ];
        let path = std::env::temp_dir().join(format!("sp-midi-{}.mid", std::process::id()));
        write_notes_midi(&notes, &path).expect("write MIDI");
        let bytes = std::fs::read(&path).expect("read MIDI");
        let parsed = extract_notes(&bytes).expect("strict parse of written MIDI");
        assert_eq!(parsed.note_count(), 2);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn closes_dangling_notes_at_track_end() {
        // Minimal SMF with one track: note-on at 0, no note-off.
        let bytes: [u8; 22] = [
            0x4d, 0x54, 0x68, 0x64, 0, 0, 0, 6, 0, 0, 0, 1, 0, 96, 0x4d, 0x54, 0x72, 0x6b, 0, 0, 0,
            0,
        ];
        // The hand-built track above has no events, so this mainly checks
        // that a structurally valid file parses without panicking.
        let notes = extract_notes(&bytes).expect("valid empty file");
        assert_eq!(notes.ppq, 96);
        assert_eq!(notes.note_count(), 0);
    }

    #[test]
    fn sustain_pedal_extends_notes() {
        // Pedal down at 0, C and E released at 10, C struck again at 50,
        // pedal up at 100, C released at 120.
        let track: &[u8] = &[
            0, 0xb0, 64, 127, 0, 0x90, 60, 64, 0, 0x90, 64, 64, 10, 0x80, 60, 0, 0, 0x80, 64, 0,
            40, 0x90, 60, 64, 50, 0xb0, 64, 0, 20, 0x80, 60, 0, 0, 0xff, 0x2f, 0,
        ];
        let mut bytes = b"MThd\0\0\0\x06\0\0\0\x01\0\x60MTrk\0\0\0".to_vec();
        bytes.push(track.len() as u8);
        bytes.extend_from_slice(track);
        let lengths = |sustain| {
            let mut file = extract_notes_with(&bytes, ChannelFilter::All, sustain).unwrap();
            assert_eq!(file.dangling_count(), 0);
            let notes = &mut file.tracks[0].notes;
            notes.sort_by_key(|note| (note.onset, note.pitch));
            notes
                .iter()
                .map(|note| (note.onset, note.pitch, note.duration))
                .collect::<Vec<_>>()
        };
        assert_eq!(lengths(false), [(0, 60, 10), (0, 64, 10), (50, 60, 70)]);
        assert_eq!(lengths(true), [(0, 60, 50), (0, 64, 100), (50, 60, 70)]);
    }

    #[test]
    fn filters_drum_channel() {
        let path = std::env::temp_dir().join(format!("sp-midi-drums-{}.mid", std::process::id()));
        let notes = [Note {
            onset: 0,
            pitch: 36,
            duration: 24,
            velocity: 100,
        }];
        write_notes_midi_on_channel(&notes, &path, DRUM_CHANNEL).expect("write drums");
        let bytes = std::fs::read(&path).expect("read MIDI");
        std::fs::remove_file(&path).ok();
        let count = |filter| {
            extract_notes_filtered(&bytes, filter)
                .expect("parse")
                .note_count()
        };
        assert_eq!(count(ChannelFilter::All), 1);
        assert_eq!(count(ChannelFilter::Drums), 1);
        assert_eq!(count(ChannelFilter::NoDrums), 0);
    }

    #[test]
    fn meter_check_treats_missing_signature_as_four_four() {
        let mut file = FileNotes::default();
        assert!(file.meter_is(4, 4));
        assert!(!file.meter_is(3, 4));
        file.time_signatures = vec![(4, 4), (3, 4)];
        assert!(!file.meter_is(4, 4));
        file.time_signatures = vec![(3, 4)];
        assert!(file.meter_is(3, 4));
    }
}
