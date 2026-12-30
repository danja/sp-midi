//! Follow input: keep the notes a player sends in and turn the last bar or two
//! into a prompt, so the model carries on in their style. The plugin records
//! notes on its tick timeline and asks for a prompt that ends where the next
//! generated note will start. See docs/style.md for the measurements.

use crate::codec::Codec;
use crate::midi::Note;
use crate::tokens::{BOS_ID, SAME_ID, TICKS_PER_QUARTER, VELOCITY_ID_START};

/// Ticks in a 4/4 bar.
pub const BAR: u64 = TICKS_PER_QUARTER as u64 * 4;

/// How many notes are kept at most. A dense drum part plays about 20 a bar,
/// so this is many bars more than a prompt uses.
const KEEP: usize = 512;

#[derive(Clone, Copy, Debug)]
struct Held {
    onset: u64,
    pitch: u8,
    velocity: u8,
    /// `None` while the key is still down.
    end: Option<u64>,
}

/// Notes played into the plugin, on the generator's tick timeline.
#[derive(Debug, Default)]
pub struct InputHistory {
    notes: Vec<Held>,
}

/// A prompt built from the input and where it puts the model in time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputPrompt {
    /// Starts with `<BOS>` and ends after the last input note's duration.
    pub tokens: Vec<usize>,
    /// Ticks from the start of the window to where the prompt's decoder ends.
    /// Durations are quantised, so this can be a few ticks off the window
    /// length; the caller times the continuation from here.
    pub ends: u64,
    /// Ticks covered by the window, a whole number of bars.
    pub length: u64,
}

impl InputHistory {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.notes.is_empty()
    }

    pub fn clear(&mut self) {
        self.notes.clear();
    }

    pub fn note_on(&mut self, tick: u64, pitch: u8, velocity: u8) {
        if pitch > 127 || velocity == 0 {
            return;
        }
        // A key struck again before its note-off ends the earlier note.
        self.note_off(tick, pitch);
        if self.notes.len() >= KEEP {
            self.notes.remove(0);
        }
        self.notes.push(Held {
            onset: tick,
            pitch,
            velocity,
            end: None,
        });
    }

    pub fn note_off(&mut self, tick: u64, pitch: u8) {
        if let Some(note) = self
            .notes
            .iter_mut()
            .rev()
            .find(|note| note.pitch == pitch && note.end.is_none())
        {
            note.end = Some(tick.max(note.onset + 1));
        }
    }

    /// The input notes of the last `bars` whole bars that have been heard by
    /// `heard`, moved forward by whole bars so they end at `continue_at`. The
    /// beat position of every note is kept, because the shift is whole bars.
    /// Notes still held are cut at `heard`. Times are relative to the window
    /// start. Empty when nothing was played in the window.
    pub fn window(&self, continue_at: u64, heard: u64, bars: u32) -> Vec<Note> {
        let length = BAR * u64::from(bars.max(1));
        let behind = continue_at.saturating_sub(heard);
        let shift = behind.div_ceil(BAR) * BAR;
        let Some(end) = continue_at.checked_sub(shift) else {
            return Vec::new();
        };
        let start = end.saturating_sub(length);
        let mut out: Vec<Note> = self
            .notes
            .iter()
            .filter(|note| note.onset >= start && note.onset < end)
            .map(|note| {
                let stop = note.end.unwrap_or(heard).min(end).max(note.onset + 1);
                Note {
                    // `end - length` can be before tick 0 early in a stream.
                    onset: (note.onset + length - end) as u32,
                    pitch: note.pitch,
                    duration: (stop - note.onset) as u32,
                    velocity: note.velocity,
                }
            })
            .collect();
        out.sort_by_key(|note| (note.onset, note.pitch));
        out
    }

    /// End every note still held.
    pub fn release_all(&mut self, tick: u64) {
        for note in self.notes.iter_mut().filter(|note| note.end.is_none()) {
            note.end = Some(tick.max(note.onset + 1));
        }
    }

    /// When the earliest note kept was struck.
    pub fn first_onset(&self) -> Option<u64> {
        self.notes.first().map(|note| note.onset)
    }

    /// Notes struck in `from..to`, with onsets from `from`. Ones still held are cut
    /// at `heard`.
    pub fn between(&self, from: u64, to: u64, heard: u64) -> Vec<Note> {
        let struck = |note: &&Held| (from..to).contains(&note.onset);
        let mut notes: Vec<Note> = self
            .notes
            .iter()
            .filter(struck)
            .map(|note| Note {
                onset: (note.onset - from) as u32,
                pitch: note.pitch,
                duration: (note.end.unwrap_or(heard).max(note.onset + 1) - note.onset) as u32,
                velocity: note.velocity,
            })
            .collect();
        notes.sort_by_key(|note| (note.onset, note.pitch));
        notes
    }

    /// Forget notes that ended before `tick`.
    pub fn forget_before(&mut self, tick: u64) {
        self.notes
            .retain(|note| note.end.is_none_or(|end| end >= tick) || note.onset >= tick);
    }
}

/// Encode `notes` (times relative to a window of `length` ticks) as a prompt
/// whose last duration runs to the end of the window. A note is added at the
/// end of the window and cut off at its pitch token, which makes the encoder
/// write the gap to it. Earlier notes are dropped until the prompt fits in
/// `max_tokens`. `None` when no notes are left.
pub fn input_prompt(
    codec: &dyn Codec,
    notes: &[Note],
    length: u64,
    max_tokens: usize,
) -> Option<InputPrompt> {
    let lowest = codec.vocab().id("N0")?;
    let mut from = 0;
    while from < notes.len() {
        let kept = &notes[from..];
        let mut with_end = kept.to_vec();
        with_end.push(Note {
            onset: length as u32,
            pitch: 0,
            duration: 12,
            velocity: 64,
        });
        let tokens = codec.encode(&with_end);
        let sentinel = tokens.iter().rposition(|&t| t == lowest)?;
        let tokens = tokens[..sentinel].to_vec();
        if tokens.len() <= max_tokens.max(4) {
            let mut decoder = codec.stream_decoder();
            for &token in &tokens {
                decoder.push(token, &mut Vec::new());
            }
            debug_assert_eq!(tokens.first(), Some(&BOS_ID));
            return Some(InputPrompt {
                ends: decoder.tick(),
                tokens,
                length,
            });
        }
        // Drop every note at the earliest onset together.
        let first = notes[from].onset;
        while from < notes.len() && notes[from].onset == first {
            from += 1;
        }
    }
    None
}

/// The last `n` or fewer of `generated`, starting at a note, rest or `S`, so
/// it reads on from an input prompt. This is what follows the prompt in each
/// chunk's context, as in the `pN-anchor` rows of `examples/style_eval.rs`.
pub fn anchored_tail(generated: &[usize], n: usize) -> &[usize] {
    let mut from = generated.len().saturating_sub(n);
    while from < generated.len() && (VELOCITY_ID_START..SAME_ID).contains(&generated[from]) {
        from += 1;
    }
    &generated[from..]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::EventCodec;
    use crate::codec::{notes_from_events, MusicEventKind};
    use crate::tokens::NOTE_ID_START;

    /// Overlapping notes survive, and the prompt ends at the end of the window.
    #[test]
    fn prompts_work_in_the_performance_format() {
        use crate::codec::{PerformanceCodec, PerformanceSpec};
        let codec = PerformanceCodec::new(PerformanceSpec::piano()).unwrap();
        let note = |onset, pitch, duration| Note {
            onset,
            pitch,
            duration,
            velocity: 80,
        };
        let notes = [note(0, 48, 384), note(96, 60, 96), note(300, 64, 48)];
        let prompt = input_prompt(&codec, &notes, BAR, 256).unwrap();
        assert_eq!(prompt.ends, BAR);
        let back: Vec<_> = codec
            .decode(&prompt.tokens)
            .iter()
            .map(|n| (n.onset, n.pitch, n.duration))
            .collect();
        assert_eq!(back, [(0, 48, 384), (96, 60, 96), (300, 64, 48)]);
    }

    fn decode(codec: &dyn Codec, tokens: &[usize]) -> Vec<Note> {
        let mut decoder = codec.stream_decoder();
        let mut events = Vec::new();
        for &token in tokens {
            decoder.push(token, &mut events);
        }
        events.retain(|e| !matches!(e.kind, MusicEventKind::Restart));
        notes_from_events(&events)
    }

    #[test]
    fn window_keeps_beat_positions_and_ends_at_the_continuation() {
        let mut input = InputHistory::new();
        // Bar 2 (ticks 768..1152): a hit on beat 1 and on beat 3.
        input.note_on(768, 36, 100);
        input.note_off(800, 36);
        input.note_on(960, 38, 90);
        input.note_off(1000, 38);
        // Heard up to the middle of bar 3, generation continues at bar 5.
        let notes = input.window(5 * BAR, 3 * BAR + 100, 1);
        let onsets: Vec<(u32, u8)> = notes.iter().map(|n| (n.onset, n.pitch)).collect();
        // Bar 3 isn't finished, so the window is bar 2, moved 2 bars on.
        assert_eq!(onsets, vec![(0, 36), (192, 38)]);
        assert_eq!(notes[0].duration, 32);
    }

    #[test]
    fn window_is_empty_without_recent_notes() {
        let mut input = InputHistory::new();
        input.note_on(0, 36, 100);
        input.note_off(10, 36);
        assert!(input.window(8 * BAR, 6 * BAR, 1).is_empty());
        // Eight bars reach back past tick 0: the note keeps its place, 2 bars in.
        let long = input.window(8 * BAR, 6 * BAR, 8);
        assert_eq!(long.len(), 1);
        assert_eq!(u64::from(long[0].onset), 2 * BAR);
    }

    #[test]
    fn held_notes_are_cut_where_the_input_was_heard() {
        let mut input = InputHistory::new();
        input.note_on(BAR, 60, 80);
        let notes = input.window(2 * BAR, 2 * BAR, 1);
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].duration as u64, BAR);
    }

    #[test]
    fn prompt_round_trips_and_ends_near_the_window() {
        let codec = EventCodec::new(true);
        let notes: Vec<Note> = (0..8)
            .map(|i| Note {
                onset: i * 48,
                pitch: if i % 2 == 0 { 36 } else { 42 },
                duration: 48,
                velocity: 100,
            })
            .collect();
        let prompt = input_prompt(&codec, &notes, BAR, 64).unwrap();
        assert_eq!(prompt.tokens[0], BOS_ID);
        assert!(prompt.ends.abs_diff(BAR) <= 8, "ends at {}", prompt.ends);
        let back = decode(&codec, &prompt.tokens);
        let onsets: Vec<u32> = back.iter().map(|n| n.onset).collect();
        assert_eq!(onsets, (0..8).map(|i| i * 48).collect::<Vec<_>>());
    }

    #[test]
    fn tail_starts_at_a_note() {
        use crate::tokens::{DURATION_ID_START, REST_ID};
        let n = NOTE_ID_START + 36;
        let v = VELOCITY_ID_START + 3;
        let d = DURATION_ID_START + 4;
        let generated = [n, v, d, REST_ID, d, n, v, d];
        assert_eq!(anchored_tail(&generated, 7), &[REST_ID, d, n, v, d]);
        assert_eq!(anchored_tail(&generated, 3), &[n, v, d]);
        assert_eq!(anchored_tail(&generated, 2), &[] as &[usize]);
        assert_eq!(anchored_tail(&[], 4), &[] as &[usize]);
    }

    #[test]
    fn long_prompts_drop_the_earliest_notes() {
        let codec = EventCodec::new(true);
        let notes: Vec<Note> = (0..32)
            .map(|i| Note {
                onset: i * 24,
                pitch: 42,
                duration: 24,
                velocity: 100,
            })
            .collect();
        let prompt = input_prompt(&codec, &notes, 2 * BAR, 64).unwrap();
        assert!(prompt.tokens.len() <= 64);
        let back = decode(&codec, &prompt.tokens);
        assert_eq!(back.last().unwrap().onset, 31 * 24);
        assert!(back.len() < 32);
        assert!(prompt.ends.abs_diff(2 * BAR) <= 8);
    }
}
