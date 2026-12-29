//! Batch extraction of MIDI files listed in a manifest into token streams.

use anyhow::{Context, Result};
use rayon::prelude::*;
use serde::Serialize;
use std::ffi::OsString;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::augment::Variant;
use crate::codec::{Codec, CodecSpec};
use crate::manifest::read_paths;
use crate::midi::{extract_notes_with, ChannelFilter, Note};

/// What to keep from each MIDI file and how to encode it.
#[derive(Clone, Debug)]
pub struct ExtractOptions {
    pub channels: ChannelFilter,
    /// Snap onsets to a multiple of this many normalized ticks (0 = off).
    /// 4 ticks keeps 32nd notes and 16th-note triplets at 96 PPQ.
    pub grid: u32,
    /// Skip tracks with fewer notes than this after filtering.
    pub min_notes: usize,
    /// Write one stream per file with all its kept tracks merged, instead of
    /// one per track. Lakh often splits a drum kit over several tracks.
    pub merge_tracks: bool,
    /// Lengthen notes held by the sustain pedal.
    pub sustain: bool,
    /// Streams to write per track: transposed or stretched copies.
    pub variants: Vec<Variant>,
    /// Token layout to write; recorded in `codec.json` in the output dir.
    pub codec: CodecSpec,
}

impl Default for ExtractOptions {
    fn default() -> Self {
        Self {
            channels: ChannelFilter::All,
            grid: 0,
            min_notes: 1,
            merge_tracks: false,
            sustain: false,
            variants: vec![Variant::default()],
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

/// Track part of a merged stream's file name (`SONG.all.tok`), where a single
/// track has its index.
pub const MERGED_TRACK: &str = "all";

fn snap_notes(notes: &mut [Note], grid: u32) {
    if grid > 1 {
        for note in notes {
            let end = snap(note.onset + note.duration, grid);
            note.onset = snap(note.onset, grid);
            note.duration = end.saturating_sub(note.onset).max(1);
        }
    }
}

/// Put several tracks on one timeline. Where tracks double the same note at
/// the same onset, the loudest one is kept.
fn merge_notes(tracks: impl IntoIterator<Item = Vec<Note>>) -> Vec<Note> {
    let mut notes: Vec<Note> = tracks.into_iter().flatten().collect();
    notes.sort_by_key(|note| (note.onset, note.pitch, std::cmp::Reverse(note.velocity)));
    notes.dedup_by_key(|note| (note.onset, note.pitch));
    notes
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
    /// Files whose stream combines two or more tracks (`merge_tracks`).
    pub files_merged: usize,
    /// Files skipped because their meter doesn't fit the codec's bars.
    pub files_wrong_meter: usize,
}

#[derive(Debug, Default)]
struct FileResult {
    tracks_too_short: usize,
    wrong_meter: bool,
    merged: bool,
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
    let file_notes = extract_notes_with(&bytes, options.channels, options.sustain)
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

    let mut tracks: Vec<(String, Vec<Note>)> = file_notes
        .tracks
        .into_iter()
        .enumerate()
        .filter(|(_, track)| !track.notes.is_empty())
        .map(|(index, mut track)| {
            snap_notes(&mut track.notes, options.grid);
            (index.to_string(), track.notes)
        })
        .collect();
    if options.merge_tracks && !tracks.is_empty() {
        result.merged = tracks.len() > 1;
        let notes = merge_notes(tracks.into_iter().map(|(_, notes)| notes));
        tracks = vec![(MERGED_TRACK.to_owned(), notes)];
    }

    for (track, notes) in tracks {
        if notes.len() < options.min_notes {
            result.tracks_too_short += 1;
            continue;
        }
        result.tracks_with_notes += 1;
        for variant in &options.variants {
            let output = output_dir.join(format!("{stem}{}.{track}.tok", variant.suffix()));
            if output.exists() {
                continue;
            }
            let tokens = codec.encode(&variant.apply(&notes));
            codec
                .validate(&tokens)
                .map_err(|error| anyhow::anyhow!("encoder produced an invalid stream: {error}"))?;
            write_atomic(&output, &codec.render(&tokens))?;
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
    let merged_suffix = format!(".{MERGED_TRACK}.tok");
    for entry in fs::read_dir(output_dir)? {
        let name = entry?.file_name().to_string_lossy().into_owned();
        if name.ends_with(".tok") && name.ends_with(&merged_suffix) != options.merge_tracks {
            anyhow::bail!(
                "{} already holds streams extracted {} merging tracks; use a new directory",
                output_dir.display(),
                if options.merge_tracks {
                    "without"
                } else {
                    "with"
                }
            );
        }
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
                summary.files_merged += usize::from(result.merged);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::midi::DRUM_CHANNEL;
    use crate::midi::{extract_notes, write_notes_midi_on_channel};

    fn hit(onset: u32, pitch: u8, velocity: u8) -> Note {
        Note {
            onset,
            pitch,
            duration: 12,
            velocity,
        }
    }

    #[test]
    fn merging_orders_hits_and_keeps_the_loudest_double() {
        let merged = merge_notes([
            vec![hit(0, 36, 60), hit(96, 38, 90)],
            vec![hit(0, 42, 70), hit(0, 36, 100), hit(48, 42, 70)],
        ]);
        assert_eq!(
            merged,
            [
                hit(0, 36, 100),
                hit(0, 42, 70),
                hit(48, 42, 70),
                hit(96, 38, 90)
            ]
        );
    }

    /// Join single-track files into one two-track file.
    fn two_track_file(base: &Path, parts: [&[Note]; 2]) -> PathBuf {
        let mut chunks = Vec::new();
        let mut header = Vec::new();
        for (index, notes) in parts.iter().enumerate() {
            let path = base.join(format!("part{index}.mid"));
            write_notes_midi_on_channel(notes, &path, DRUM_CHANNEL).unwrap();
            let bytes = fs::read(&path).unwrap();
            header = bytes[..14].to_vec();
            chunks.extend_from_slice(&bytes[14..]);
        }
        header[9] = 1; // format 1: parallel tracks
        header[11] = 2;
        header.extend(chunks);
        let path = base.join("song.mid");
        fs::write(&path, header).unwrap();
        path
    }

    #[test]
    fn merged_extraction_writes_one_stream_and_refuses_to_mix() {
        let base = std::env::temp_dir().join(format!("sp-midi-merge-{}", std::process::id()));
        fs::remove_dir_all(&base).ok();
        fs::create_dir_all(&base).unwrap();
        let kicks = [hit(0, 36, 100), hit(192, 36, 100)];
        let snares = [hit(96, 38, 100), hit(288, 38, 100)];
        let song = two_track_file(&base, [&kicks, &snares]);
        assert_eq!(
            extract_notes(&fs::read(&song).unwrap())
                .unwrap()
                .note_count(),
            4
        );
        let manifest = base.join("manifest.txt");
        fs::write(&manifest, format!("{}\n", song.display())).unwrap();

        let extract = |dir: &str, merge_tracks: bool| {
            extract_manifest_with(
                &manifest,
                &base.join(dir),
                &base.join("errors.tsv"),
                &base.join("summary.json"),
                &ExtractOptions {
                    channels: ChannelFilter::Drums,
                    grid: 4,
                    // Each track alone is too short; together they pass.
                    min_notes: if merge_tracks { 3 } else { 1 },
                    merge_tracks,
                    ..ExtractOptions::default()
                },
            )
        };
        let merged = extract("merged", true).unwrap();
        assert_eq!((merged.streams_written, merged.files_merged), (1, 1));
        assert!(base.join("merged/song.all.tok").is_file());
        assert_eq!(validate_streams(&base.join("merged")).unwrap(), (1, 4));

        let separate = extract("separate", false).unwrap();
        assert_eq!((separate.streams_written, separate.files_merged), (2, 0));
        assert!(extract("merged", false).is_err());
        assert!(extract("separate", true).is_err());
        fs::remove_dir_all(&base).ok();
    }
}
