//! Batch extraction of MIDI files listed in a manifest into token streams.

use anyhow::{Context, Result};
use rayon::prelude::*;
use serde::Serialize;
use std::ffi::OsString;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::manifest::read_paths;
use crate::midi::extract_notes;
use crate::tokens::{decode_stream, encode_stream};

#[derive(Debug, Default, Serialize)]
pub struct Summary {
    pub inputs: usize,
    pub streams_written: usize,
    pub tracks_with_notes: usize,
    pub notes: usize,
    pub overflows: usize,
    pub dangling_closed: usize,
    pub failures: usize,
}

#[derive(Debug, Default)]
struct FileResult {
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

fn extract_file(path: &Path, output_dir: &Path) -> Result<FileResult> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let file_notes =
        extract_notes(&bytes).with_context(|| format!("parsing {}", path.display()))?;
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
        result.tracks_with_notes += 1;
        let (stream, overflows) = encode_stream(&track.notes);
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
        .map(|path| extract_file(path, output_dir))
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
