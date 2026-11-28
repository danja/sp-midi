//! Training harness built on femtoGPT's CPU training loop.

use anyhow::{bail, Context, Result};
use femto_gpt::gpt::GPT;
use femto_gpt::graph::{CpuGraph, GraphError};
use femto_gpt::optimizer::AdamW;
use femto_gpt::tokenizer::Tokenizer;
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::cell::{Cell, RefCell};
use std::fs;
use std::path::{Path, PathBuf};

use crate::model::{
    build_model, load_checkpoint, save_checkpoint, LrSchedule, MidiTokenizer, ModelConfig,
};

#[derive(Clone, Debug)]
pub struct TrainOptions {
    pub steps: usize,
    pub batch_size: usize,
    pub max_streams: Option<usize>,
    pub tokens_dir: PathBuf,
    pub checkpoint: PathBuf,
    pub sample_tokens: usize,
    pub temperature: f32,
    pub checkpoint_every: usize,
    pub sample_every: usize,
    pub schedule: LrSchedule,
}

impl Default for TrainOptions {
    fn default() -> Self {
        Self {
            steps: 1_000,
            batch_size: 8,
            max_streams: None,
            tokens_dir: PathBuf::from("data/dev/tokens"),
            checkpoint: PathBuf::from("data/dev/model.bin"),
            sample_tokens: 64,
            temperature: 0.5,
            checkpoint_every: 1,
            sample_every: 5,
            schedule: LrSchedule::default(),
        }
    }
}

/// Flatten token streams into the single ID slice femtoGPT samples from.
pub fn load_dataset(
    dir: &Path,
    tokenizer: &MidiTokenizer,
    max_streams: Option<usize>,
) -> Result<Vec<usize>> {
    let mut paths: Vec<PathBuf> = fs::read_dir(dir)
        .with_context(|| format!("reading token directory {}", dir.display()))?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<std::io::Result<_>>()?;
    paths.retain(|path| {
        path.extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension == "tok")
    });
    paths.sort();
    if let Some(max) = max_streams {
        paths.truncate(max);
    }

    let mut dataset = Vec::new();
    for path in &paths {
        let stream =
            fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        dataset.extend(tokenizer.tokenize(&stream));
    }
    Ok(dataset)
}

/// Train (or resume) a model and save checkpoints along the way.
pub fn train(config: &ModelConfig, options: &TrainOptions) -> Result<()> {
    config.validate()?;
    if options.checkpoint_every == 0 || options.sample_every == 0 {
        bail!("checkpoint_every and sample_every must be positive");
    }
    if options.steps == 0 || options.batch_size == 0 {
        bail!("steps and batch_size must be positive");
    }
    if !options.temperature.is_finite() || !(0.0..=1.0).contains(&options.temperature) {
        bail!("temperature must be between 0 and 1 (femtoGPT samples a CDF cutoff)");
    }

    let mut init_rng = StdRng::seed_from_u64(config.seed);
    let mut model = build_model(&mut init_rng, config)?;
    if options.checkpoint.is_file() {
        let saved = load_checkpoint(&mut model, &options.checkpoint)?;
        if saved != *config {
            bail!(
                "checkpoint config {:?} does not match requested config {:?}",
                saved,
                config
            );
        }
        println!("Resumed from {}", options.checkpoint.display());
    }
    println!("Model parameters: {}", model.num_params());

    let tokenizer = MidiTokenizer::new();
    let dataset = load_dataset(&options.tokens_dir, &tokenizer, options.max_streams)?;
    if dataset.is_empty() {
        bail!("no token streams found for training");
    }
    println!("Training tokens: {}", dataset.len());

    let sample_rng = RefCell::new(StdRng::seed_from_u64(config.seed ^ 0x5eed));
    let callback_count = Cell::new(0usize);
    let checkpoint_path = options.checkpoint.clone();
    let checkpoint_every = options.checkpoint_every;
    let sample_every = options.sample_every;
    let sample_tokens = options.sample_tokens;
    let temperature = options.temperature;
    let schedule = options.schedule;

    let callback = |model: &mut GPT<CpuGraph>| -> Result<(), GraphError> {
        let count = callback_count.get() + 1;
        callback_count.set(count);
        if count.is_multiple_of(checkpoint_every) {
            save_checkpoint(model, config, &checkpoint_path).expect("checkpoint write failed");
            let step = model
                .get_training_state()
                .expect("reading training state")
                .optimizer
                .step;
            let numbered = checkpoint_path.with_file_name(format!("checkpoint-step-{step:06}.bin"));
            save_checkpoint(model, config, &numbered).expect("numbered checkpoint write failed");
            println!("Saved checkpoint at optimizer step {step}");
        }
        if count.is_multiple_of(sample_every) {
            let mut rng = sample_rng.borrow_mut();
            let tokens = model.infer(
                &mut *rng,
                &[tokenizer.bos_id()],
                sample_tokens,
                temperature,
                |_| {},
            )?;
            println!("Sample:\n{}\n", tokenizer.untokenize(&tokens));
        }
        Ok(())
    };

    model.train_cpu(
        &dataset,
        options.steps,
        options.batch_size,
        None,
        &AdamW::new(),
        |step| schedule.rate(step),
        callback,
    )?;

    save_checkpoint(&mut model, config, &options.checkpoint)?;
    println!("Saved final checkpoint to {}", options.checkpoint.display());
    Ok(())
}

#[derive(Clone, Debug)]
pub struct EvaluateOptions {
    pub checkpoint: PathBuf,
    pub tokens_dir: PathBuf,
    pub steps: usize,
    pub batch_size: usize,
}

/// Estimate sampled-window cross-entropy on a held-out token directory.
///
/// femtoGPT does not expose a teacher-forced evaluation API, so this reuses
/// `train_cpu` with a zero learning rate: windows are sampled and losses are
/// printed, but no parameter update is applied. The checkpoint is never saved
/// by this command, so the training state is unaffected.
pub fn evaluate_loss(options: &EvaluateOptions) -> Result<()> {
    if options.steps == 0 || options.batch_size == 0 {
        bail!("steps and batch_size must be positive");
    }

    let metadata_path = options.checkpoint.with_extension("json");
    let metadata = fs::read_to_string(&metadata_path)
        .with_context(|| format!("reading {}", metadata_path.display()))?;
    let config: ModelConfig = serde_json::from_str(&metadata)?;

    let mut rng = StdRng::seed_from_u64(config.seed);
    let mut model = build_model(&mut rng, &config)?;
    let _ = load_checkpoint(&mut model, &options.checkpoint)?;

    let tokenizer = MidiTokenizer::new();
    let dataset = load_dataset(&options.tokens_dir, &tokenizer, None)?;
    if dataset.is_empty() {
        bail!("no token streams found in {}", options.tokens_dir.display());
    }
    println!(
        "Evaluating {} tokens from {} over {} windows",
        dataset.len(),
        options.tokens_dir.display(),
        options.steps
    );

    model.train_cpu(
        &dataset,
        options.steps,
        options.batch_size,
        None,
        &AdamW::new(),
        |_| 0.0,
        |_| Ok(()),
    )?;
    Ok(())
}
