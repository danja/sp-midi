//! Generation harness: sample token streams from a checkpoint and render MIDI.

use anyhow::{bail, Context, Result};
use femto_gpt::tokenizer::Tokenizer;
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::fs;
use std::path::PathBuf;

use crate::midi::write_notes_midi_on_channel;
use crate::model::{build_model, load_checkpoint, MidiTokenizer, ModelConfig};
use crate::runtime::{sample_next_token, SamplingOptions};
use crate::tokens::{decode_stream, repair_tokens, VOCAB_SIZE};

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

    let mut counts = [0u32; VOCAB_SIZE];
    for &token in &prompt {
        if token < VOCAB_SIZE {
            counts[token] = counts[token].saturating_add(1);
        }
    }
    let mut last_token = *prompt.last().unwrap_or(&0);
    let tokens = model.infer_with_sampler(
        &mut rng,
        &prompt,
        options.count,
        |_| {},
        |rng, logits| {
            let token = sample_next_token(rng, logits, last_token, &counts, sampling);
            last_token = token;
            if token < VOCAB_SIZE {
                counts[token] = counts[token].saturating_add(1);
            }
            Ok(token)
        },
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
    write_notes_midi_on_channel(&notes, &midi_path, options.channel)?;

    println!(
        "Wrote {} tokens to {}",
        repaired.len(),
        options.output.display()
    );
    println!("Wrote {} notes to {}", notes.len(), midi_path.display());
    Ok(())
}
