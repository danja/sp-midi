//! Batch extraction of MIDI files listed in a manifest into token streams.

use anyhow::{Context, Result};
use rayon::prelude::*;
use serde::Serialize;
use std::ffi::OsString;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::codec::{Codec, CodecSpec};
use crate::manifest::read_paths;
use crate::midi::{extract_notes_filtered, ChannelFilter};

/// What to keep from each MIDI file and how to encode it.
#[derive(Clone, Debug)]
pub struct ExtractOptions {
    pub channels: ChannelFilter,
    /// Snap onsets to a multiple of this many normalized ticks (0 = off).
    /// 4 ticks keeps 32nd notes and 16th-note triplets at 96 PPQ.
    pub grid: u32,
    /// Skip tracks with fewer notes than this after filtering.
    pub min_notes: usize,
    /// Token layout to write; recorded in `codec.json` in the output dir.
    pub codec: CodecSpec,
}

impl Default for ExtractOptions {
    fn default() -> Self {
        Self {
            channels: ChannelFilter::All,
            grid: 0,
            min_notes: 1,
            codec: CodecSpec::default(),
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
    pub dangling_closed: usize,
    pub failures: usize,
    /// Tracks that had notes but fewer than `min_notes` after filtering.
    pub tracks_too_short: usize,
    /// Files skipped because their meter doesn't fit the codec's bars.
    pub files_wrong_meter: usize,
}

#[derive(Debug, Default)]
struct FileResult {
    tracks_too_short: usize,
    wrong_meter: bool,
    streams_written: usize,
    tracks_with_notes: usize,
    notes: usize,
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

fn extract_file(
    path: &Path,
    output_dir: &Path,
    options: &ExtractOptions,
    codec: &dyn Codec,
) -> Result<FileResult> {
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
    if let CodecSpec::Metric(spec) = &options.codec {
        // Bars are fixed-length; other meters would put bar lines in the
        // wrong place.
        let beats = u8::try_from(spec.beats_per_bar).unwrap_or(0);
        if !file_notes.meter_is(beats, 4) {
            result.wrong_meter = true;
            return Ok(result);
        }
    }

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
        let tokens = codec.encode(&notes);
        codec
            .validate(&tokens)
            .map_err(|error| anyhow::anyhow!("encoder produced an invalid stream: {error}"))?;
        let stream = codec.render(&tokens);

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
    // Extraction resumes by skipping existing files, so mixing layouts in one
    // directory would go unnoticed without this check.
    let existing = CodecSpec::for_tokens_dir(output_dir)?;
    let has_tokens = fs::read_dir(output_dir)?
        .filter_map(|entry| entry.ok())
        .any(|entry| entry.path().extension().is_some_and(|ext| ext == "tok"));
    if has_tokens && existing != options.codec {
        anyhow::bail!(
            "{} already holds tokens encoded as {:?}; use a new directory for {:?}",
            output_dir.display(),
            existing,
            options.codec
        );
    }
    options.codec.write_to_dir(output_dir)?;
    let codec = options.codec.build()?;
    if let Some(parent) = errors_path.parent() {
        fs::create_dir_all(parent)?;
    }
    if let Some(parent) = summary_path.parent() {
        fs::create_dir_all(parent)?;
    }

    let results: Vec<Result<FileResult>> = paths
        .par_iter()
        .map(|path| extract_file(path, output_dir, options, codec.as_ref()))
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
                summary.dangling_closed += result.dangling_closed;
                summary.tracks_too_short += result.tracks_too_short;
                summary.files_wrong_meter += usize::from(result.wrong_meter);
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
    let codec = CodecSpec::for_tokens_dir(dir)?.build()?;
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
        let tokens = codec
            .parse(&stream)
            .and_then(|tokens| codec.validate(&tokens).map(|()| tokens))
            .map_err(|error| anyhow::anyhow!("{}: {error}", path.display()))?;
        let decoded = codec.decode(&tokens);
        files += 1;
        notes += decoded.len();
    }
    Ok((files, notes))
}
