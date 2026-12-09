//! Musical metrics for comparing token sets (training data vs generated).
//!
//! Loss says how well the model predicts the next token; these say whether the
//! output looks like the data. Bars are 4/4 at 96 ticks per quarter.

use anyhow::{Context, Result};
use serde::Serialize;
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::codec::{Codec, CodecSpec};
use crate::midi::Note;
use crate::tokens::TICKS_PER_QUARTER;

const BAR_TICKS: u32 = 4 * TICKS_PER_QUARTER;
const SIXTEENTH: u32 = TICKS_PER_QUARTER / 4;

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Metrics {
    pub streams: usize,
    pub notes: usize,
    /// Notes per 4/4 bar, over the span from each stream's first to last bar.
    pub notes_per_bar: f64,
    /// Notes per bar that has any notes: density without the silences.
    pub notes_per_active_bar: f64,
    /// Share of bars in the spans with no notes (long rests, breaks).
    pub empty_bar_share: f64,
    /// Share of onsets on a 16th-note grid, at each stream's best phase (a
    /// track that starts a few ticks late is still on its own grid).
    pub grid16_share: f64,
    /// Notes per distinct onset (1.0 = never two notes at once).
    pub polyphony: f64,
    /// Mean Jaccard similarity of each non-empty bar with the bar 1 and 4
    /// bars earlier, by (position in bar, pitch). High = repetitive.
    pub repeat_1: f64,
    pub repeat_4: f64,
    /// Most common pitches and their share of notes.
    pub top_pitches: Vec<(u8, f64)>,
}

/// Compute metrics over decoded streams.
pub fn compute(streams: &[Vec<Note>]) -> Metrics {
    let mut metrics = Metrics {
        streams: streams.len(),
        ..Metrics::default()
    };
    let (mut bars, mut on_grid, mut onsets) = (0usize, 0usize, 0usize);
    let mut active_bars = 0usize;
    let (mut sim1, mut n1, mut sim4, mut n4) = (0.0, 0usize, 0.0, 0usize);
    let mut pitches: BTreeMap<u8, usize> = BTreeMap::new();

    for notes in streams.iter().filter(|notes| !notes.is_empty()) {
        metrics.notes += notes.len();
        let first_bar = notes.iter().map(|n| n.onset / BAR_TICKS).min().unwrap_or(0);
        let last_bar = notes.iter().map(|n| n.onset / BAR_TICKS).max().unwrap_or(0);
        let span = (last_bar - first_bar + 1) as usize;
        bars += span;

        let mut contents: Vec<HashSet<(u32, u8)>> = vec![HashSet::new(); span];
        let mut distinct = HashSet::new();
        let mut phases = [0usize; SIXTEENTH as usize];
        for note in notes {
            phases[(note.onset % SIXTEENTH) as usize] += 1;
        }
        on_grid += phases.iter().max().copied().unwrap_or(0);
        for note in notes {
            distinct.insert(note.onset);
            *pitches.entry(note.pitch).or_default() += 1;
            let bar = (note.onset / BAR_TICKS - first_bar) as usize;
            contents[bar].insert((note.onset % BAR_TICKS, note.pitch));
        }
        onsets += distinct.len();
        active_bars += contents.iter().filter(|bar| !bar.is_empty()).count();

        for (index, bar) in contents.iter().enumerate() {
            if bar.is_empty() {
                continue;
            }
            for (lag, sum, count) in [(1, &mut sim1, &mut n1), (4, &mut sim4, &mut n4)] {
                if let Some(previous) = index.checked_sub(lag).map(|i| &contents[i]) {
                    if !previous.is_empty() {
                        let shared = bar.intersection(previous).count() as f64;
                        let union = bar.union(previous).count() as f64;
                        *sum += shared / union;
                        *count += 1;
                    }
                }
            }
        }
    }

    let ratio = |a: f64, b: usize| if b == 0 { 0.0 } else { a / b as f64 };
    metrics.notes_per_bar = ratio(metrics.notes as f64, bars);
    metrics.notes_per_active_bar = ratio(metrics.notes as f64, active_bars);
    metrics.empty_bar_share = ratio((bars - active_bars) as f64, bars);
    metrics.grid16_share = ratio(on_grid as f64, metrics.notes);
    metrics.polyphony = ratio(metrics.notes as f64, onsets);
    metrics.repeat_1 = ratio(sim1, n1);
    metrics.repeat_4 = ratio(sim4, n4);
    let mut ranked: Vec<(u8, usize)> = pitches.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    metrics.top_pitches = ranked
        .into_iter()
        .take(6)
        .map(|(pitch, count)| (pitch, ratio(count as f64, metrics.notes)))
        .collect();
    metrics
}

/// Collect `.tok` files from files and directories.
pub fn token_files(inputs: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for input in inputs {
        if input.is_dir() {
            for entry in
                fs::read_dir(input).with_context(|| format!("reading {}", input.display()))?
            {
                let path = entry?.path();
                if path.extension().is_some_and(|ext| ext == "tok") {
                    files.push(path);
                }
            }
        } else {
            files.push(input.clone());
        }
    }
    files.sort();
    Ok(files)
}

/// Codec for a set of inputs: explicit file, else `codec.json` next to the
/// first input, else the event codec.
pub fn codec_for(inputs: &[PathBuf], explicit: Option<&Path>) -> Result<CodecSpec> {
    if let Some(path) = explicit {
        return CodecSpec::from_json_file(path);
    }
    let Some(first) = inputs.first() else {
        return Ok(CodecSpec::default());
    };
    let dir = if first.is_dir() {
        first.as_path()
    } else {
        first.parent().unwrap_or(Path::new("."))
    };
    CodecSpec::for_tokens_dir(dir)
}

/// Decode `.tok` files (leniently, as generated samples may be cut off).
pub fn load_streams(codec: &dyn Codec, files: &[PathBuf]) -> Result<Vec<Vec<Note>>> {
    files
        .iter()
        .map(|path| {
            let text =
                fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
            let tokens = codec
                .parse(&text)
                .map_err(|error| anyhow::anyhow!("{}: {error}", path.display()))?;
            Ok(codec.decode(&tokens))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hit(onset: u32, pitch: u8) -> Note {
        Note {
            onset,
            pitch,
            duration: 12,
            velocity: 100,
        }
    }

    #[test]
    fn repeated_groove_scores_as_repetitive() {
        // Four identical bars of kick+hat on each beat.
        let mut notes = Vec::new();
        for bar in 0..4 {
            for beat in 0..4 {
                let t = bar * BAR_TICKS + beat * TICKS_PER_QUARTER;
                notes.push(hit(t, 36));
                notes.push(hit(t, 42));
            }
        }
        let m = compute(&[notes]);
        assert_eq!(m.notes, 32);
        assert!((m.notes_per_bar - 8.0).abs() < 1e-9);
        assert!((m.notes_per_active_bar - 8.0).abs() < 1e-9);
        assert_eq!(m.empty_bar_share, 0.0);
        assert!((m.grid16_share - 1.0).abs() < 1e-9);
        assert!((m.polyphony - 2.0).abs() < 1e-9);
        assert!((m.repeat_1 - 1.0).abs() < 1e-9);
        assert_eq!(m.top_pitches.len(), 2);
    }

    #[test]
    fn silences_lower_density_but_not_active_density() {
        // Two full bars with three empty bars between them.
        let notes: Vec<Note> = (0..4)
            .flat_map(|beat| {
                [
                    hit(beat * TICKS_PER_QUARTER, 36),
                    hit(4 * BAR_TICKS + beat * TICKS_PER_QUARTER, 36),
                ]
            })
            .collect();
        let m = compute(&[notes]);
        assert!((m.notes_per_bar - 8.0 / 5.0).abs() < 1e-9);
        assert!((m.notes_per_active_bar - 4.0).abs() < 1e-9);
        assert!((m.empty_bar_share - 0.6).abs() < 1e-9);
    }

    #[test]
    fn grid_share_ignores_a_constant_offset() {
        let notes: Vec<Note> = (0..16).map(|i| hit(8 + i * SIXTEENTH, 42)).collect();
        assert!((compute(&[notes]).grid16_share - 1.0).abs() < 1e-9);
    }

    #[test]
    fn off_grid_and_varied_bars_score_lower() {
        let notes = vec![
            hit(5, 36),
            hit(BAR_TICKS + 48, 38),
            hit(2 * BAR_TICKS + 7, 42),
        ];
        let m = compute(&[notes]);
        assert!(m.grid16_share < 0.5);
        assert_eq!(m.repeat_1, 0.0);
        assert!((m.polyphony - 1.0).abs() < 1e-9);
    }
}
