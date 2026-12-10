//! Generation harness: sample token streams from a checkpoint and render MIDI.

use anyhow::{bail, Context, Result};
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::fs;
use std::path::PathBuf;

use crate::midi::write_notes_midi_on_channel;
use crate::nn::{generate_shaped, load_incremental};
use crate::runtime::SamplingOptions;

#[derive(Clone, Debug)]
pub struct GenerateOptions {
    pub checkpoint: PathBuf,
    pub prompt: String,
    pub count: usize,
    pub sampling: SamplingOptions,
    pub seed: u64,
    pub output: PathBuf,
    /// Zero-based MIDI channel for the rendered file (9 = GM drums).
    pub channel: u8,
    /// Density shaping while sampling (event format).
    pub shaping: crate::density::DensityShaping,
}

/// Generate a token stream, write it to disk, and render it as a MIDI file.
pub fn generate(options: &GenerateOptions) -> Result<()> {
    let sampling = options.sampling;
    if !sampling.temperature.is_finite() || !(0.05..=2.0).contains(&sampling.temperature) {
        bail!("temperature must be between 0.05 and 2.0");
    }
    if !sampling.top_p.is_finite() || !(0.0..=1.0).contains(&sampling.top_p) {
        bail!("top_p must be between 0 and 1");
    }
    if !sampling.repetition_penalty.is_finite()
        || !(1.0..=2.0).contains(&sampling.repetition_penalty)
    {
        bail!("repetition_penalty must be between 1.0 and 2.0");
    }

    // Either core: femtoGPT recomputes its window per token, candle uses a
    // key-value cache.
    let (mut model, config) = load_incremental(&options.checkpoint)?;
    let mut rng = StdRng::seed_from_u64(options.seed);

    let codec = config.codec()?;
    let prompt = codec
        .parse(&options.prompt)
        .map_err(|error| anyhow::anyhow!("prompt: {error}"))?;
    if prompt.is_empty() {
        bail!("prompt must contain at least one token");
    }
    if prompt.len() > config.num_tokens {
        bail!("prompt is longer than the model context");
    }

    let tokens = generate_shaped(
        model.as_mut(),
        codec.as_ref(),
        &mut rng,
        &prompt,
        options.count,
        sampling,
        options.shaping,
    )?
    .tokens;
    let stream = codec.render(&tokens);

    if let Some(parent) = options.output.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&options.output, &stream)
        .with_context(|| format!("writing {}", options.output.display()))?;

    let notes = codec.decode(&tokens);
    let midi_path = options.output.with_extension("mid");
    write_notes_midi_on_channel(&notes, &midi_path, options.channel)?;

    println!(
        "Wrote {} tokens to {}",
        tokens.len(),
        options.output.display()
    );
    println!("Wrote {} notes to {}", notes.len(), midi_path.display());
    Ok(())
}
