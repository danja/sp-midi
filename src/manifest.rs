//! Deterministic file inventory and dev-subset manifest generation.

use anyhow::{bail, Context, Result};
use rand::seq::SliceRandom;
use rand::{rngs::StdRng, SeedableRng};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

const INVENTORY_HEADER: &str = "# sp-midi inventory v1";
const MANIFEST_HEADER: &str = "# sp-midi dev manifest v1";

fn walk_midi_files(dir: &Path, files: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let path = entry?.path();
        if path.is_dir() {
            walk_midi_files(&path, files)?;
        } else if path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("mid"))
        {
            files.push(path);
        }
    }
    Ok(())
}

/// Walk the source tree and write a sorted list of all MIDI files.
pub fn write_inventory(root: &Path, output: &Path) -> Result<usize> {
    let mut files = Vec::new();
    walk_midi_files(root, &mut files)?;
    files.sort();

    let mut file =
        fs::File::create(output).with_context(|| format!("creating {}", output.display()))?;
    writeln!(file, "{INVENTORY_HEADER}")?;
    writeln!(file, "# root={}", root.display())?;
    writeln!(file, "# count={}", files.len())?;
    for path in &files {
        writeln!(file, "{}", path.display())?;
    }
    Ok(files.len())
}

/// Read path lines from an inventory or manifest, ignoring comments.
pub fn read_paths(path: &Path) -> Result<Vec<PathBuf>> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    Ok(text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(PathBuf::from)
        .collect())
}

/// Pick a deterministic, seeded subset and return it in sorted order.
pub fn select_dev(inventory: &[PathBuf], count: usize, seed: u64) -> Vec<PathBuf> {
    let mut candidates = inventory.to_vec();
    let mut rng = StdRng::seed_from_u64(seed);
    candidates.shuffle(&mut rng);
    candidates.truncate(count);
    candidates.sort();
    candidates
}

/// Write the dev manifest with enough metadata to reproduce it exactly.
pub fn write_dev_manifest(
    paths: &[PathBuf],
    inventory_path: &Path,
    seed: u64,
    output: &Path,
) -> Result<()> {
    let inventory_bytes = fs::read(inventory_path)
        .with_context(|| format!("reading {}", inventory_path.display()))?;
    let digest = Sha256::digest(&inventory_bytes);

    let mut file =
        fs::File::create(output).with_context(|| format!("creating {}", output.display()))?;
    writeln!(file, "{MANIFEST_HEADER}")?;
    writeln!(file, "# seed={seed}")?;
    writeln!(file, "# count={}", paths.len())?;
    writeln!(file, "# inventory_sha256={digest:x}")?;
    for path in paths {
        writeln!(file, "{}", path.display())?;
    }
    Ok(())
}

fn link_or_copy(source: &Path, target: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(source.canonicalize()?, target)?;
        Ok(())
    }
    #[cfg(not(unix))]
    {
        fs::copy(source, target)?;
        Ok(())
    }
}

/// What the train/validation split keeps together.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum SplitBy {
    /// Each stream is assigned on its own, so tracks of one song can land on
    /// both sides.
    #[default]
    Stream,
    /// All tracks of one song (`SONG.TRACK.tok` or `SONG.all.tok`) go to the same side.
    Song,
}

impl SplitBy {
    /// The part of a stream's file name that decides its side.
    fn key(self, name: &str) -> &str {
        match self {
            Self::Stream => name,
            Self::Song => {
                let stem = name.strip_suffix(".tok").unwrap_or(name);
                let song = match stem.rsplit_once('.') {
                    Some((song, track))
                        if track == crate::extract::MERGED_TRACK
                            || (!track.is_empty() && track.bytes().all(|b| b.is_ascii_digit())) =>
                    {
                        song
                    }
                    _ => stem,
                };
                // Transposed and stretched copies stay with the original.
                song.split_once(crate::augment::MARK)
                    .map_or(song, |(song, _)| song)
            }
        }
    }
}

/// Split token streams into train/validation directories by hashed filename.
///
/// The assignment depends only on `seed` and each stream's file name (or its
/// song part, see [`SplitBy`]), so it is reproducible and independent of
/// directory iteration order. A report lists every decision for later
/// inspection.
pub fn split_validation(
    tokens_dir: &Path,
    train_dir: &Path,
    val_dir: &Path,
    val_fraction: f32,
    split_by: SplitBy,
    seed: u64,
    report_path: &Path,
) -> Result<(usize, usize)> {
    if !val_fraction.is_finite() || !(0.0..=1.0).contains(&val_fraction) {
        bail!("validation fraction must be between 0 and 1");
    }

    let mut paths: Vec<PathBuf> = fs::read_dir(tokens_dir)
        .with_context(|| format!("reading token directory {}", tokens_dir.display()))?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<std::io::Result<_>>()?;
    paths.retain(|path| {
        path.is_file()
            && path
                .extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| extension == "tok")
    });
    paths.sort();

    fs::create_dir_all(train_dir)?;
    fs::create_dir_all(val_dir)?;
    let codec_file = tokens_dir.join(crate::codec::CODEC_FILE);
    if codec_file.is_file() {
        fs::copy(&codec_file, train_dir.join(crate::codec::CODEC_FILE))?;
        fs::copy(&codec_file, val_dir.join(crate::codec::CODEC_FILE))?;
    }

    let threshold = (val_fraction * 10_000.0).round() as u64;
    let mut decisions = String::new();
    let mut train_count = 0usize;
    let mut val_count = 0usize;

    for path in &paths {
        let name = path
            .file_name()
            .context("token stream has no file name")?
            .to_string_lossy();
        let digest = Sha256::digest(format!("{seed}:{}", split_by.key(&name)).as_bytes());
        let score = u64::from_le_bytes(
            digest[..8]
                .try_into()
                .expect("SHA-256 digest has at least 8 bytes"),
        ) % 10_000;
        let is_validation = score < threshold;
        let (target_dir, other_dir, split) = if is_validation {
            (val_dir, train_dir, "val")
        } else {
            (train_dir, val_dir, "train")
        };
        let target = target_dir.join(name.as_ref());
        // Also clear the other side, where an earlier split with different
        // options may have put this stream.
        for old in [&target, &other_dir.join(name.as_ref())] {
            if old.symlink_metadata().is_ok() {
                fs::remove_file(old)?;
            }
        }
        link_or_copy(path, &target)?;
        decisions.push_str(&format!("{split}\t{name}\n"));
        if is_validation {
            val_count += 1;
        } else {
            train_count += 1;
        }
    }

    let by = match split_by {
        SplitBy::Stream => "",
        SplitBy::Song => "# split_by=song\n",
    };
    let report = format!(
        "# sp-midi validation split v1\n# seed={seed}\n# fraction={val_fraction}\n{by}# train={train_count}\n# val={val_count}\n{decisions}"
    );
    if let Some(parent) = report_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(report_path, report).with_context(|| format!("writing {}", report_path.display()))?;
    Ok((train_count, val_count))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_is_reproducible() {
        let inventory: Vec<PathBuf> = (0..20)
            .map(|i| PathBuf::from(format!("f{i}.mid")))
            .collect();
        assert_eq!(select_dev(&inventory, 5, 42), select_dev(&inventory, 5, 42));
        assert_ne!(select_dev(&inventory, 5, 42), select_dev(&inventory, 5, 43));
    }

    #[test]
    fn validation_split_is_deterministic() {
        let base = std::env::temp_dir().join(format!("sp-midi-split-{}", std::process::id()));
        fs::remove_dir_all(&base).ok();
        let tokens = base.join("tokens");
        fs::create_dir_all(&tokens).unwrap();
        for i in 0..20 {
            fs::write(tokens.join(format!("f{i:02}.tok")), "<BOS> <EOS>").unwrap();
        }

        let train_dir = base.join("train");
        let val_dir = base.join("val");
        let report = base.join("split.txt");
        let (train, val) = split_validation(
            &tokens,
            &train_dir,
            &val_dir,
            0.25,
            SplitBy::Stream,
            42,
            &report,
        )
        .unwrap();
        assert_eq!(train + val, 20);
        assert!(val > 0);
        let first = fs::read_to_string(&report).unwrap();

        split_validation(
            &tokens,
            &train_dir,
            &val_dir,
            0.25,
            SplitBy::Stream,
            42,
            &report,
        )
        .unwrap();
        assert_eq!(first, fs::read_to_string(&report).unwrap());
        assert_eq!(fs::read_dir(&train_dir).unwrap().count(), train);
        assert_eq!(fs::read_dir(&val_dir).unwrap().count(), val);
        fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn splitting_by_song_keeps_tracks_together() {
        let base = std::env::temp_dir().join(format!("sp-midi-song-split-{}", std::process::id()));
        fs::remove_dir_all(&base).ok();
        let tokens = base.join("tokens");
        fs::create_dir_all(&tokens).unwrap();
        for song in 0..40 {
            for track in [1, 9, 12] {
                fs::write(
                    tokens.join(format!("s{song:02}.{track}.tok")),
                    "<BOS> <EOS>",
                )
                .unwrap();
            }
        }
        let (train_dir, val_dir) = (base.join("train"), base.join("val"));
        let report = base.join("split.txt");
        // A stream split first, to check that its links are cleared.
        for by in [SplitBy::Stream, SplitBy::Song] {
            split_validation(&tokens, &train_dir, &val_dir, 0.25, by, 42, &report).unwrap();
        }
        // Merged streams land on the same side as the song's tracks would.
        assert_eq!(SplitBy::Song.key("s01.all.tok"), "s01");
        assert_eq!(SplitBy::Song.key("s01@-3x95.0.tok"), "s01");
        let songs = |dir: &Path| -> std::collections::BTreeMap<String, usize> {
            let mut counts = std::collections::BTreeMap::new();
            for entry in fs::read_dir(dir).unwrap() {
                let name = entry.unwrap().file_name().into_string().unwrap();
                *counts
                    .entry(SplitBy::Song.key(&name).to_owned())
                    .or_default() += 1;
            }
            counts
        };
        let (train, val) = (songs(&train_dir), songs(&val_dir));
        assert!(!val.is_empty() && !train.is_empty());
        assert_eq!(train.len() + val.len(), 40);
        assert!(train.values().chain(val.values()).all(|&n| n == 3));
        fs::remove_dir_all(&base).ok();
    }
}
