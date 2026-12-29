//! Metrics of models run the way the plugin runs them: `session::Voice`
//! generates in chunks, and every chunk re-feeds the last context window from
//! a zero state. `sp-midi generate` keeps an LSTM's state running instead, so
//! its samples can behave differently from the plugin's.
//!
//!   cargo run --release --example plugin_eval -- [--reference DIR] CHECKPOINT... \
//!     [--samples N] [--count T] [--keep-state] [--sampling TEMPERATURE,PENALTY]...
//!
//! Takes LSTM checkpoints (`.safetensors` with a `.json` next to it) or
//! stripped femtoGPT ones (`.bin`). Each is run at the plugin's default
//! sampling and at the settings that suit drums. Density metrics are medians
//! over samples; "empty" is the share of bars with no note in them. "stuck" is
//! the share of samples where one drum makes up 90%
//! or more of the notes. "pitches" is how many different ones a sample uses,
//! and "key" the share of notes in its best-fitting major scale (7 of 12 notes;
//! only meaningful for melodic models). `--reference` adds a row for the
//! opening tokens of each stream in a token directory, cut to the same length.
//! `--keep-state` carries each voice's model state from chunk to chunk
//! (`embedded::Carry`) instead of replaying the context every chunk.
//! `--sampling` replaces the two usual settings, and can be given more than
//! once. "sound" is how many notes are sounding on average, and "ms" the mean
//! note length at 120 BPM.

use rand::rngs::StdRng;
use rand::SeedableRng;
use rayon::prelude::*;
use sp_midi::codec::{notes_from_events, CodecSpec};
use sp_midi::density::{DensityMode, DensityShaping};
use sp_midi::metrics;
use sp_midi::midi::Note;
use sp_midi::nn::embedded::EmbeddedModel;
use sp_midi::runtime::SamplingOptions;
use sp_midi::session::Voice;
use sp_midi::tokens::TICKS_PER_QUARTER;
use std::path::Path;

/// The plugin's default chunk size.
const CHUNK: usize = 64;

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len() % 2 == 1 {
        values[middle]
    } else {
        (values[middle - 1] + values[middle]) / 2.0
    }
}

fn is_stuck(notes: &[Note]) -> bool {
    let mut counts = [0usize; 128];
    for note in notes {
        counts[note.pitch as usize] += 1;
    }
    let top = counts.iter().max().copied().unwrap_or(0);
    !notes.is_empty() && top * 10 >= notes.len() * 9
}

fn pitches(notes: &[Note]) -> f64 {
    let mut used: Vec<u8> = notes.iter().map(|note| note.pitch).collect();
    used.sort_unstable();
    used.dedup();
    used.len() as f64
}

/// Share of notes in the major scale that fits them best.
fn in_key(notes: &[Note]) -> f64 {
    let fit = |root: u8| {
        let fits = |note: &&Note| [0, 2, 4, 5, 7, 9, 11].contains(&((note.pitch + 12 - root) % 12));
        notes.iter().filter(fits).count()
    };
    (0..12).map(fit).max().unwrap_or(0) as f64 / notes.len().max(1) as f64
}

/// Notes sounding on average between the first onset and the last note's end.
fn sounding(notes: &[Note]) -> f64 {
    let start = notes.iter().map(|note| note.onset).min().unwrap_or(0);
    let end = notes.iter().map(|note| note.onset + note.duration).max();
    let held: f64 = notes.iter().map(|note| note.duration as f64).sum();
    held / (end.unwrap_or(0) - start).max(1) as f64
}

/// Mean note length in ms at 120 BPM.
fn length_ms(notes: &[Note]) -> f64 {
    let held: f64 = notes.iter().map(|note| note.duration as f64).sum();
    held / notes.len().max(1) as f64 * 500.0 / f64::from(TICKS_PER_QUARTER)
}

fn report(name: &str, label: &str, streams: &[Vec<Note>]) {
    let each: Vec<_> = streams
        .iter()
        .map(|notes| metrics::compute(std::slice::from_ref(notes)))
        .collect();
    let of = |field: fn(&metrics::Metrics) -> f64| median(each.iter().map(field).collect());
    let stuck = streams.iter().filter(|notes| is_stuck(notes)).count();
    let name = &name[name.len().saturating_sub(44)..];
    println!(
        "{name:44} {label:14} {:6.1} {:5.0}% {:5.2} {:5.2} {:5.2} {:5.0}% {:7.0} {:5.2} {:5.2} {:5.0}",
        of(|m| m.notes_per_active_bar),
        100.0 * of(|m| m.empty_bar_share),
        of(|m| m.polyphony),
        of(|m| m.repeat_1),
        of(|m| m.repeat_4),
        100.0 * stuck as f64 / streams.len() as f64,
        median(streams.iter().map(|notes| pitches(notes)).collect()),
        median(streams.iter().map(|notes| in_key(notes)).collect()),
        median(streams.iter().map(|notes| sounding(notes)).collect()),
        median(streams.iter().map(|notes| length_ms(notes)).collect()),
    );
    let top: Vec<String> = metrics::compute(streams)
        .top_pitches
        .iter()
        .take(6)
        .map(|(pitch, share)| format!("{pitch} ({:.0}%)", 100.0 * share))
        .collect();
    println!("{:44} top pitches: {}", "", top.join(", "));
}

/// The first `count` tokens of every stream that is at least that long.
fn reference(dir: &Path, count: usize) -> anyhow::Result<Vec<Vec<Note>>> {
    let codec = CodecSpec::for_tokens_dir(dir)?.build()?;
    let mut streams = Vec::new();
    for path in metrics::token_files(&[dir.to_path_buf()])? {
        let text = std::fs::read_to_string(&path)?;
        let tokens = codec.parse(&text).map_err(anyhow::Error::msg)?;
        if tokens.len() >= count {
            streams.push(codec.decode(&tokens[..count]));
        }
    }
    anyhow::ensure!(!streams.is_empty(), "no stream has {count} tokens");
    Ok(streams)
}

fn sample(
    weights: &[u8],
    config: &str,
    seed: u64,
    count: usize,
    sampling: SamplingOptions,
    keep_state: bool,
) -> anyhow::Result<Vec<Note>> {
    let mut model = EmbeddedModel::from_bytes(weights, config)?;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut voice = Voice::new().keep_state(keep_state);
    let shaping = DensityShaping::new(0.0, DensityMode::Cap).opening_with_note();
    let mut events = Vec::new();
    for _ in 0..count.div_ceil(CHUNK) {
        events.extend(voice.generate(&mut model, &mut rng, CHUNK, sampling, shaping, true)?);
    }
    Ok(notes_from_events(&events))
}

fn main() -> anyhow::Result<()> {
    let (mut samples, mut count) = (64u64, 896usize);
    let mut checkpoints = Vec::new();
    let mut reference_dir = None;
    let mut keep_state = false;
    let mut settings: Vec<(String, f32, f32)> = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--samples" => samples = args.next().unwrap_or_default().parse()?,
            "--reference" => reference_dir = args.next(),
            "--count" => count = args.next().unwrap_or_default().parse()?,
            "--keep-state" => keep_state = true,
            "--sampling" => {
                let value = args.next().unwrap_or_default();
                let (temperature, penalty) = value
                    .split_once(',')
                    .ok_or_else(|| anyhow::anyhow!("--sampling takes TEMPERATURE,PENALTY"))?;
                settings.push((value.clone(), temperature.parse()?, penalty.parse()?));
            }
            _ => checkpoints.push(arg),
        }
    }
    if settings.is_empty() {
        settings.push(("plugin default".into(), 0.9, 1.08));
        settings.push(("drums".into(), 0.8, 1.0));
    }
    println!(
        "{:44} {:14} {:>6} {:>6} {:>5} {:>5} {:>5} {:>6} {:>7} {:>5} {:>5} {:>5}",
        "checkpoint",
        "sampling",
        "n/abar",
        "empty",
        "poly",
        "rep1",
        "rep4",
        "stuck",
        "pitches",
        "key",
        "sound",
        "ms"
    );
    for checkpoint in &checkpoints {
        let path = Path::new(checkpoint);
        let weights = std::fs::read(path)?;
        let config = std::fs::read_to_string(path.with_extension("json"))?;
        for &(ref label, temperature, repetition_penalty) in &settings {
            let sampling = SamplingOptions {
                temperature,
                top_k: 40,
                top_p: 0.92,
                repetition_penalty,
            };
            let streams = (1..=samples)
                .into_par_iter()
                .map(|seed| sample(&weights, &config, seed, count, sampling, keep_state))
                .collect::<anyhow::Result<Vec<_>>>()?;
            report(checkpoint, label, &streams);
        }
    }
    if let Some(dir) = reference_dir {
        report(&dir, "data", &reference(Path::new(&dir), count)?);
    }
    Ok(())
}
