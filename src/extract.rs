//! Batch extraction of MIDI files listed in a manifest into token streams.

use anyhow::{Context, Result};
use rayon::prelude::*;
use serde::Serialize;
use std::ffi::OsString;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::manifest::read_paths;
use crate::midi::{extract_notes_filtered, ChannelFilter};
use crate::tokens::{decode_stream, encode_stream_with, NoteLengths};

/// What to keep from each MIDI file and how to encode it.
#[derive(Clone, Copy, Debug)]
pub struct ExtractOptions {
    pub channels: ChannelFilter,
    /// Snap onsets to a multiple of this many normalized ticks (0 = off).
    /// 4 ticks keeps 32nd notes and 16th-note triplets at 96 PPQ.
    pub grid: u32,
    /// Skip tracks with fewer notes than this after filtering.
    pub min_notes: usize,
}

impl Default for ExtractOptions {
    fn default() -> Self {
        Self {
            channels: ChannelFilter::All,
            grid: 0,
            min_notes: 1,
        }
    }
}

impl ExtractOptions {
    /// Drums encode the time to the next hit as `D`; note-offs are ignored.
    fn lengths(&self) -> NoteLengths {
        match self.channels {
            ChannelFilter::Drums => NoteLengths::UntilNext {
                max_gap: 4 * crate::tokens::TICKS_PER_QUARTER,
                last: crate::tokens::TICKS_PER_QUARTER / 4,
            },
            _ => NoteLengths::Played,
        }
    }
}

fn snap(tick: u32, grid: u32) -> u32 {
    if grid <= 1 {
        tick
    } else {
        (tick + grid / 2) / grid * grid
    }
}

#[derive(Debug, Default, Serialize)]
pub struct Summary {
    pub inputs: usize,
    pub streams_written: usize,
    pub tracks_with_notes: usize,
    pub notes: usize,
    pub overflows: usize,
    pub dangling_closed: usize,
    pub failures: usize,
    /// Tracks that had notes but fewer than `min_notes` after filtering.
    pub tracks_too_short: usize,
}

#[derive(Debug, Default)]
struct FileResult {
    tracks_too_short: usize,
    streams_written: usize,
    tracks_with_notes: usize,
    notes: usize,
    overflows: usize,
    dangling_closed: usize,
}

fn write_atomic(path: &Path, contents: &str) -> Result<()> {
    let mut temporary = OsString::from(path.as_os_str());
    temporary.push(".tmp");
    let temporary = PathBuf::from(temporary);
    fs::write(&temporary, contents).with_context(|| format!("writing {}", temporary.display()))?;
    fs::rename(&temporary, path).with_context(|| format!("renaming to {}", path.display()))?;
    Ok(())
}

fn extract_file(path: &Path, output_dir: &Path, options: &ExtractOptions) -> Result<FileResult> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let file_notes = extract_notes_filtered(&bytes, options.channels)
        .with_context(|| format!("parsing {}", path.display()))?;
    let stem = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .context("file has no UTF-8 stem")?;

    let mut result = FileResult {
        notes: file_notes.note_count(),
        dangling_closed: file_notes.dangling_count(),
        ..FileResult::default()
    };

    for (track_index, track) in file_notes.tracks.iter().enumerate() {
        if track.notes.is_empty() {
            continue;
        }
        if track.notes.len() < options.min_notes {
            result.tracks_too_short += 1;
            continue;
        }
        result.tracks_with_notes += 1;
        let mut notes = track.notes.clone();
        if options.grid > 1 {
            for note in &mut notes {
                let end = snap(note.onset + note.duration, options.grid);
                note.onset = snap(note.onset, options.grid);
                note.duration = end.saturating_sub(note.onset).max(1);
            }
        }
        let (stream, overflows) = encode_stream_with(&notes, options.lengths());
        result.overflows += overflows;

        let output = output_dir.join(format!("{stem}.{track_index}.tok"));
        if !output.exists() {
            write_atomic(&output, &stream)?;
            result.streams_written += 1;
        }
    }
    Ok(result)
}

/// Extract every file in the manifest and write errors plus a JSON summary.
pub fn extract_manifest(
    manifest_path: &Path,
    output_dir: &Path,
    errors_path: &Path,
    summary_path: &Path,
) -> Result<Summary> {
    extract_manifest_with(
        manifest_path,
        output_dir,
        errors_path,
        summary_path,
        &ExtractOptions::default(),
    )
}

/// [`extract_manifest`] with a channel filter, onset grid and length floor.
pub fn extract_manifest_with(
    manifest_path: &Path,
    output_dir: &Path,
    errors_path: &Path,
    summary_path: &Path,
    options: &ExtractOptions,
) -> Result<Summary> {
    let paths = read_paths(manifest_path)?;
    fs::create_dir_all(output_dir)?;
    if let Some(parent) = errors_path.parent() {
        fs::create_dir_all(parent)?;
    }
    if let Some(parent) = summary_path.parent() {
        fs::create_dir_all(parent)?;
    }

    let results: Vec<Result<FileResult>> = paths
        .par_iter()
        .map(|path| extract_file(path, output_dir, options))
        .collect();

    let mut summary = Summary {
        inputs: paths.len(),
        ..Summary::default()
    };
    let mut failures: Vec<(String, String)> = Vec::new();

    for (path, result) in paths.iter().zip(results) {
        match result {
            Ok(result) => {
                summary.streams_written += result.streams_written;
                summary.tracks_with_notes += result.tracks_with_notes;
                summary.notes += result.notes;
                summary.overflows += result.overflows;
                summary.dangling_closed += result.dangling_closed;
                summary.tracks_too_short += result.tracks_too_short;
            }
            Err(error) => {
                summary.failures += 1;
                failures.push((path.display().to_string(), format!("{error:#}")));
            }
        }
    }

    let mut errors_file = fs::File::create(errors_path)?;
    for (path, reason) in &failures {
        // Replace tabs/newlines so each failure stays on one TSV row.
        let reason = reason.replace(['\t', '\n', '\r'], " ");
        writeln!(errors_file, "{path}\t{reason}")?;
    }

    let json = serde_json::to_string_pretty(&summary)?;
    fs::write(summary_path, json)?;
    Ok(summary)
}

/// Decode every token stream in a directory, returning (files, notes).
pub fn validate_streams(dir: &Path) -> Result<(usize, usize)> {
    let mut files = 0usize;
    let mut notes = 0usize;
    for entry in fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let path = entry?.path();
        let is_token_stream = path.is_file()
            && path
                .extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| extension == "tok");
        if !is_token_stream {
            continue;
        }
        let stream =
            fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let decoded = decode_stream(&stream)
            .map_err(|error| anyhow::anyhow!("{}: {error}", path.display()))?;
        files += 1;
        notes += decoded.len();
    }
    Ok((files, notes))
}
