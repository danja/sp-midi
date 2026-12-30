//! Training streams for accompaniment: songs with a bass, chords and a melody,
//! written in the `frames` codec with some of the parts given and others to
//! predict (docs/accompany.md).

use anyhow::{Context, Result};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::{BTreeSet, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};

use super::label::{label, BAR};
use super::{source, Role, RoleSet, Score};
use crate::codec::{Codec, FramesCodec, FramesSpec, Setup};
use crate::manifest::read_paths;

#[derive(Clone, Debug)]
pub struct PartsOptions {
    /// Songs with fewer bars where all roles play are left out.
    pub min_shared_bars: usize,
    /// Longer songs are cut here.
    pub max_bars: usize,
    /// Songs to keep after duplicates are gone; 0 for all.
    pub max_songs: usize,
    /// Streams per training song, each with its own key, lead and given roles.
    pub variants: usize,
    pub val_fraction: f64,
    pub seed: u64,
}

impl Default for PartsOptions {
    fn default() -> Self {
        Self {
            min_shared_bars: 16,
            max_bars: 96,
            max_songs: 0,
            variants: 3,
            val_fraction: 0.03,
            seed: 42,
        }
    }
}

/// How often training sees each lead, in frames of half a beat. Below 0 is
/// playing along live, 8 is a loop heard before.
const LEADS: [(i32, u32); 6] = [(-4, 10), (-3, 15), (-2, 15), (-1, 10), (0, 10), (8, 40)];

#[derive(Debug, Default, Serialize)]
pub struct PartsSummary {
    pub files: usize,
    pub unreadable: usize,
    pub not_four_four: usize,
    /// Files without 16 bars of all three roles.
    pub parts_missing: usize,
    pub duplicates: usize,
    /// Held-out songs dropped because a training song shares their bass line.
    pub leaked: usize,
    pub train_songs: usize,
    pub val_songs: usize,
    pub train_tokens: usize,
}

struct Song {
    name: String,
    score: Score,
    /// Hashes of short stretches of the bass line, the same in any key.
    phrases: BTreeSet<u64>,
}

enum Loaded {
    Song(Song),
    Unreadable,
    NotFourFour,
    PartsMissing,
}

fn bars_of(score: &Score, role: Role) -> BTreeSet<u32> {
    let notes = score.notes().iter().filter(|n| n.role == role);
    notes.map(|n| n.note.onset / BAR).collect()
}

/// Bars where every role starts a note.
fn shared_bars(score: &Score) -> BTreeSet<u32> {
    let mut bars = Role::ALL.into_iter().map(|role| bars_of(score, role));
    let first = bars.next().unwrap_or_default();
    bars.fold(first, |shared, bars| &shared & &bars)
}

/// 12-note stretches of the bass, as intervals and rough distances in time.
fn phrases(score: &Score) -> BTreeSet<u64> {
    let bass = score.part(Role::Bass);
    let steps: Vec<(i16, u32)> = bass
        .windows(2)
        .map(|w| {
            let interval = i16::from(w[1].pitch) - i16::from(w[0].pitch);
            (interval, (w[1].onset - w[0].onset + 12) / 24)
        })
        .collect();
    let varied = |steps: &&[(i16, u32)]| {
        // Repeated notes are in every other song.
        steps.iter().filter(|(interval, _)| *interval != 0).count() >= 5
    };
    let hash = |steps: &[(i16, u32)]| {
        let mut hasher = DefaultHasher::new();
        steps.hash(&mut hasher);
        hasher.finish()
    };
    steps.windows(11).filter(varied).map(hash).collect()
}

fn load(path: &Path, options: &PartsOptions) -> Loaded {
    let Some(file) = std::fs::read(path).ok().and_then(|b| source::read(&b).ok()) else {
        return Loaded::Unreadable;
    };
    if !file.four_four {
        return Loaded::NotFourFour;
    }
    let score = label(&file);
    let shared = shared_bars(&score);
    let (Some(&first), Some(&last)) = (shared.first(), shared.last()) else {
        return Loaded::PartsMissing;
    };
    if shared.len() < options.min_shared_bars {
        return Loaded::PartsMissing;
    }
    let last = last.min(first + options.max_bars as u32 - 1);
    let score = score.slice(first * BAR, (last + 1) * BAR);
    Loaded::Song(Song {
        name: path
            .file_stem()
            .map(|stem| stem.to_string_lossy().into_owned())
            .unwrap_or_default(),
        phrases: phrases(&score),
        score,
    })
}

/// Which parts are given and which to predict, and when the given ones arrive.
fn random_setup(rng: &mut StdRng) -> Setup {
    let lead = LEADS
        .choose_weighted(rng, |(_, weight)| *weight)
        .expect("weights are positive")
        .0;
    let mut roles = Role::ALL;
    roles.shuffle(rng);
    // One given part is the usual case, then two. None keeps the model able to
    // start by itself.
    let given = match rng.gen_range(0..100) {
        0..=59 => 1,
        60..=94 => 2,
        _ => 0,
    };
    let rest = roles.len() - given;
    let wanted = if rng.gen_bool(0.7) {
        rest
    } else {
        rng.gen_range(1..=rest)
    };
    Setup {
        lead,
        given: RoleSet::of(roles[..given].iter().copied()),
        wanted: RoleSet::of(roles[given..given + wanted].iter().copied()),
    }
}

fn bars(score: &Score) -> usize {
    let last = score.notes().last().map_or(0, |n| n.note.onset);
    (last / BAR + 1) as usize
}

fn song_rng(name: &str, seed: u64) -> StdRng {
    let mut hasher = DefaultHasher::new();
    (name, seed).hash(&mut hasher);
    StdRng::seed_from_u64(hasher.finish())
}

/// Write `song` once per setup. The given parts come from `given`, which is the
/// song itself unless measuring what the input is worth.
fn write_song(
    codec: &FramesCodec,
    dir: &Path,
    song: &Song,
    given: &Score,
    setups: &[(Setup, i32)],
) -> Result<usize> {
    let mut count = 0;
    for (index, (setup, semitones)) in setups.iter().enumerate() {
        let tokens = codec.encode_score(
            &given.transpose(*semitones),
            &song.score.transpose(*semitones),
            setup,
            bars(&song.score),
        )?;
        codec
            .validate(&tokens)
            .map_err(|error| anyhow::anyhow!("{}: {error}", song.name))?;
        count += tokens.len();
        let path = dir.join(format!("{}@{index}.tok", song.name));
        std::fs::write(&path, codec.render(&tokens))
            .with_context(|| format!("writing {}", path.display()))?;
    }
    Ok(count)
}

/// Every held-out song is written once for each of these, so that runs and
/// directions can be compared on the same music. Used as the directory names.
pub fn held_out_setups() -> Vec<(String, Setup)> {
    let of = |roles: &[Role]| RoleSet::of(roles.iter().copied());
    let directions = [
        ("melody", of(&[Role::Melody])),
        ("bass", of(&[Role::Bass])),
        ("chords", of(&[Role::Chords])),
    ];
    let leads = [("live", -3), ("loop", 8)];
    let mut setups = Vec::new();
    for (mode, lead) in leads {
        for (name, given) in directions {
            let wanted = RoleSet::of(Role::ALL.into_iter().filter(|&r| !given.contains(r)));
            let setup = Setup {
                lead,
                given,
                wanted,
            };
            setups.push((format!("{mode}-{name}"), setup));
        }
    }
    setups
}

/// Read a manifest and write `train-tokens`, `val-tokens` (random setups) and
/// `val/<mode>-<given>[-other]` under `output`. In the `-other` directories the
/// given part is from another song, which shows what hearing the right one is
/// worth.
pub fn prepare(manifest: &Path, output: &Path, options: &PartsOptions) -> Result<PartsSummary> {
    let paths: Vec<PathBuf> = read_paths(manifest)?;
    let mut summary = PartsSummary {
        files: paths.len(),
        ..PartsSummary::default()
    };
    let loaded: Vec<Loaded> = paths.par_iter().map(|path| load(path, options)).collect();
    let mut songs = Vec::new();
    for loaded in loaded {
        match loaded {
            Loaded::Song(song) => songs.push(song),
            Loaded::Unreadable => summary.unreadable += 1,
            Loaded::NotFourFour => summary.not_four_four += 1,
            Loaded::PartsMissing => summary.parts_missing += 1,
        }
    }
    let mut rng = StdRng::seed_from_u64(options.seed);
    songs.sort_by(|a, b| a.name.cmp(&b.name));
    songs.shuffle(&mut rng);

    // The same song is in Lakh many times over, often in other keys and
    // arrangements. Keep the first whose bass line is mostly new.
    let mut seen: HashSet<u64> = HashSet::new();
    let before = songs.len();
    songs.retain(|song| {
        let known = song.phrases.iter().filter(|p| seen.contains(p)).count();
        let new = !song.phrases.is_empty() && known * 4 < song.phrases.len();
        if new {
            seen.extend(song.phrases.iter().copied());
        }
        new
    });
    summary.duplicates = before - songs.len();
    if options.max_songs > 0 {
        songs.truncate(options.max_songs);
    }

    let held_out = (songs.len() as f64 * options.val_fraction).ceil() as usize;
    let mut val = songs.split_off(songs.len() - held_out.min(songs.len()));
    let train_phrases: HashSet<u64> = songs
        .iter()
        .flat_map(|s| s.phrases.iter().copied())
        .collect();
    let before = val.len();
    val.retain(|song| song.phrases.iter().all(|p| !train_phrases.contains(p)));
    summary.leaked = before - val.len();
    (summary.train_songs, summary.val_songs) = (songs.len(), val.len());

    let codec = FramesCodec::new(FramesSpec::band())?;
    let open = |name: &str| -> Result<PathBuf> {
        let dir = output.join(name);
        anyhow::ensure!(
            !dir.exists(),
            "{} exists; use a new directory",
            dir.display()
        );
        codec.spec().write_to_dir(&dir)?;
        Ok(dir)
    };
    let random = |song: &Song, count: usize| -> Vec<(Setup, i32)> {
        let mut rng = song_rng(&song.name, options.seed);
        (0..count)
            .map(|_| (random_setup(&mut rng), rng.gen_range(-5..=6)))
            .collect()
    };
    let train_dir = open("train-tokens")?;
    summary.train_tokens = songs
        .par_iter()
        .map(|song| {
            let setups = random(song, options.variants);
            write_song(&codec, &train_dir, song, &song.score, &setups)
        })
        .sum::<Result<usize>>()?;
    let val_dir = open("val-tokens")?;
    val.par_iter().try_for_each(|song| {
        write_song(&codec, &val_dir, song, &song.score, &random(song, 1)).map(|_| ())
    })?;
    for (name, setup) in held_out_setups() {
        let dir = open(&format!("val/{name}"))?;
        let other_dir = open(&format!("val/{name}-other"))?;
        val.par_iter().enumerate().try_for_each(|(index, song)| {
            let other = &val[(index + 1) % val.len()].score;
            write_song(&codec, &dir, song, &song.score, &[(setup, 0)])?;
            write_song(&codec, &other_dir, song, other, &[(setup, 0)]).map(|_| ())
        })?;
    }
    std::fs::write(
        output.join("summary.json"),
        serde_json::to_string_pretty(&summary)?,
    )?;
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::midi::Note;

    fn bass(semitones: u8) -> Score {
        let notes = (0..40u32).map(|i| Note {
            onset: i * 96,
            pitch: 36 + semitones + [0, 7, 5, 3, 10][i as usize % 5],
            duration: 90,
            velocity: 90,
        });
        Score::from_parts([(Role::Bass, notes.collect())])
    }

    #[test]
    fn a_transposed_copy_has_the_same_phrases() {
        assert!(!phrases(&bass(0)).is_empty());
        assert_eq!(phrases(&bass(0)), phrases(&bass(4)));
    }

    #[test]
    fn random_setups_have_tokens_and_something_to_predict() {
        let codec = FramesCodec::new(FramesSpec::band()).unwrap();
        let mut rng = StdRng::seed_from_u64(1);
        for _ in 0..500 {
            let setup = random_setup(&mut rng);
            codec.check(&setup).unwrap();
            assert!(!setup.wanted.is_empty());
        }
    }
}
