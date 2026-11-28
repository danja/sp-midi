//! Generation harness: sample token streams from a checkpoint and render MIDI.

use anyhow::{bail, Context, Result};
use femto_gpt::tokenizer::Tokenizer;
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::fs;
use std::path::PathBuf;

use crate::midi::write_notes_midi;
use crate::model::{build_model, load_checkpoint, MidiTokenizer, ModelConfig};
use crate::tokens::{decode_stream, repair_tokens};

#[derive(Clone, Debug)]
pub struct GenerateOptions {
    pub checkpoint: PathBuf,
    pub prompt: String,
    pub count: usize,
    pub temperature: f32,
    pub seed: u64,
    pub output: PathBuf,
}

/// Generate a token stream, write it to disk, and render it as a MIDI file.
pub fn generate(options: &GenerateOptions) -> Result<()> {
    if !options.temperature.is_finite() || !(0.0..=1.0).contains(&options.temperature) {
        bail!("temperature must be between 0 and 1 (femtoGPT samples a CDF cutoff)");
    }

    let metadata_path = options.checkpoint.with_extension("json");
    let metadata = fs::read_to_string(&metadata_path)
        .with_context(|| format!("reading {}", metadata_path.display()))?;
    let config: ModelConfig = serde_json::from_str(&metadata)?;

    let mut rng = StdRng::seed_from_u64(options.seed);
    let mut model = build_model(&mut rng, &config)?;
    let loaded = load_checkpoint(&mut model, &options.checkpoint)?;
    if loaded != config {
        bail!("checkpoint config does not match its sidecar");
    }

    let tokenizer = MidiTokenizer::new();
    let prompt = tokenizer.tokenize(&options.prompt);
    if prompt.is_empty() {
        bail!("prompt must contain at least one token");
    }
    if prompt.len() > config.num_tokens {
        bail!("prompt is longer than the model context");
    }

    let tokens = model.infer(
        &mut rng,
        &prompt,
        options.count,
        options.temperature,
        |_| {},
    )?;
    let (repaired, dropped) = repair_tokens(&tokens);
    let stream = tokenizer.untokenize(&repaired);
    if dropped > 0 {
        println!("Dropped {dropped} tokens that did not form valid note/rest pairs");
    }

    if let Some(parent) = options.output.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&options.output, &stream)
        .with_context(|| format!("writing {}", options.output.display()))?;

    let notes = decode_stream(&stream).map_err(|error| anyhow::anyhow!(error))?;
    let midi_path = options.output.with_extension("mid");
    write_notes_midi(&notes, &midi_path)?;

    println!(
        "Wrote {} tokens to {}",
        repaired.len(),
        options.output.display()
    );
    println!("Wrote {} notes to {}", notes.len(), midi_path.display());
    Ok(())
}
