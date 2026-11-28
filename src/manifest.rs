//! Deterministic file inventory and dev-subset manifest generation.

use anyhow::{Context, Result};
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
}
