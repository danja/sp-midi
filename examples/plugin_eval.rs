//! Metrics of models run the way the plugin runs them: `session::Voice`
//! generates in chunks, and every chunk re-feeds the last context window from
//! a zero state. `sp-midi generate` keeps an LSTM's state running instead, so
//! its samples can behave differently from the plugin's.
//!
//!   cargo run --release --example plugin_eval -- CHECKPOINT... [--samples N] [--count T]
//!
//! Takes LSTM checkpoints (`.safetensors` with a `.json` next to it) or
//! stripped femtoGPT ones (`.bin`). Each is run at the plugin's default
//! sampling and at the settings that suit drums. Density metrics are medians
//! over samples; "stuck" is the share of samples where one drum makes up 90%
//! or more of the notes.

use rand::rngs::StdRng;
use rand::SeedableRng;
use rayon::prelude::*;
use sp_midi::codec::notes_from_events;
use sp_midi::density::{DensityMode, DensityShaping};
use sp_midi::metrics;
use sp_midi::midi::Note;
use sp_midi::nn::embedded::EmbeddedModel;
use sp_midi::runtime::SamplingOptions;
use sp_midi::session::Voice;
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

fn sample(
    weights: &[u8],
    config: &str,
    seed: u64,
    count: usize,
    sampling: SamplingOptions,
) -> anyhow::Result<Vec<Note>> {
    let mut model = EmbeddedModel::from_bytes(weights, config)?;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut voice = Voice::new();
    let shaping = DensityShaping::new(0.0, DensityMode::Cap);
    let mut events = Vec::new();
    for _ in 0..count.div_ceil(CHUNK) {
        events.extend(voice.generate(&mut model, &mut rng, CHUNK, sampling, shaping, true)?);
    }
    Ok(notes_from_events(&events))
}

fn main() -> anyhow::Result<()> {
    let (mut samples, mut count) = (64u64, 896usize);
    let mut checkpoints = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--samples" => samples = args.next().unwrap_or_default().parse()?,
            "--count" => count = args.next().unwrap_or_default().parse()?,
            _ => checkpoints.push(arg),
        }
    }
    anyhow::ensure!(!checkpoints.is_empty(), "no checkpoints given");

    println!(
        "{:44} {:14} {:>6} {:>5} {:>5} {:>5} {:>6}",
        "checkpoint", "sampling", "n/abar", "poly", "rep1", "rep4", "stuck"
    );
    for checkpoint in &checkpoints {
        let path = Path::new(checkpoint);
        let weights = std::fs::read(path)?;
        let config = std::fs::read_to_string(path.with_extension("json"))?;
        for (label, temperature, repetition_penalty) in
            [("plugin default", 0.9, 1.08), ("drums", 0.8, 1.0)]
        {
            let sampling = SamplingOptions {
                temperature,
                top_k: 40,
                top_p: 0.92,
                repetition_penalty,
            };
            let streams = (1..=samples)
                .into_par_iter()
                .map(|seed| sample(&weights, &config, seed, count, sampling))
                .collect::<anyhow::Result<Vec<_>>>()?;
            let each: Vec<_> = streams
                .iter()
                .map(|notes| metrics::compute(std::slice::from_ref(notes)))
                .collect();
            let of = |field: fn(&metrics::Metrics) -> f64| median(each.iter().map(field).collect());
            let stuck = streams.iter().filter(|notes| is_stuck(notes)).count();
            let name = &checkpoint[checkpoint.len().saturating_sub(44)..];
            println!(
                "{name:44} {label:14} {:6.1} {:5.2} {:5.2} {:5.2} {:5.0}%",
                of(|m| m.notes_per_active_bar),
                of(|m| m.polyphony),
                of(|m| m.repeat_1),
                of(|m| m.repeat_4),
                100.0 * stuck as f64 / samples as f64,
            );
        }
    }
    Ok(())
}
