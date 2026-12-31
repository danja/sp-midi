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

use crate::codec::CodecSpec;
use crate::model::{
    build_model, load_checkpoint, save_checkpoint, LrSchedule, MidiTokenizer, ModelConfig,
};
use crate::nn::device::DeviceChoice;
use crate::runtime::{generate_tokens, SamplingOptions};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardOptions {
    pub index: usize,
    pub count: usize,
}

impl Default for ShardOptions {
    fn default() -> Self {
        Self { index: 0, count: 1 }
    }
}

impl ShardOptions {
    pub fn validate(&self) -> Result<()> {
        if self.count == 0 {
            bail!("shard count must be positive");
        }
        if self.index >= self.count {
            bail!(
                "shard index {} is out of range for {} shards",
                self.index,
                self.count
            );
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct TrainOptions {
    pub steps: usize,
    pub batch_size: usize,
    pub max_streams: Option<usize>,
    pub shard: ShardOptions,
    pub tokens_dir: PathBuf,
    pub checkpoint: PathBuf,
    pub sample_tokens: usize,
    pub sampling: SamplingOptions,
    /// In steps for the candle cores, in tens of steps for femtoGPT.
    pub checkpoint_every: usize,
    /// Keep a numbered copy of each checkpoint (femtoGPT always does).
    pub keep_checkpoints: bool,
    pub sample_every: usize,
    pub schedule: LrSchedule,
    /// For the candle cores; femtoGPT always trains on the CPU.
    pub device: DeviceChoice,
}

impl Default for TrainOptions {
    fn default() -> Self {
        Self {
            steps: 1_000,
            batch_size: 8,
            max_streams: None,
            shard: ShardOptions::default(),
            tokens_dir: PathBuf::from("data/dev/tokens"),
            checkpoint: PathBuf::from("data/dev/model.bin"),
            sample_tokens: 64,
            sampling: SamplingOptions {
                temperature: 0.95,
                ..SamplingOptions::default()
            },
            checkpoint_every: 1,
            keep_checkpoints: false,
            sample_every: 5,
            schedule: LrSchedule::default(),
            device: DeviceChoice::default(),
        }
    }
}

/// Flatten one shard of token streams into the ID slice femtoGPT samples from.
///
/// Streams are assigned to shards by their index in the sorted file list
/// (`index % count`), so shards are disjoint, reproducible, and balanced by
/// file count. The returned tuple is `(tokens, stream_count)`.
pub fn load_dataset(
    dir: &Path,
    tokenizer: &MidiTokenizer,
    max_streams: Option<usize>,
    shard: &ShardOptions,
) -> Result<(Vec<usize>, usize)> {
    load_dataset_as(dir, tokenizer, max_streams, shard)
}

/// [`load_dataset`] with a choice of integer type: `u16` takes a quarter of the
/// memory, which matters for the hundreds of millions of tokens in full Lakh.
pub fn load_dataset_as<T: TryFrom<usize>>(
    dir: &Path,
    tokenizer: &MidiTokenizer,
    max_streams: Option<usize>,
    shard: &ShardOptions,
) -> Result<(Vec<T>, usize)> {
    shard.validate()?;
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
    let paths: Vec<PathBuf> = paths
        .into_iter()
        .enumerate()
        .filter(|(index, _)| index % shard.count == shard.index)
        .map(|(_, path)| path)
        .collect();

    let mut dataset = Vec::new();
    for path in &paths {
        let stream =
            fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        for token in tokenizer.tokenize(&stream) {
            let token = T::try_from(token)
                .map_err(|_| anyhow::anyhow!("token {token} doesn't fit the dataset type"))?;
            dataset.push(token);
        }
    }
    Ok((dataset, paths.len()))
}

/// Refuse to train or evaluate on tokens written with a different layout.
pub(crate) fn check_tokens_codec(dir: &Path, codec: &CodecSpec) -> Result<()> {
    let found = CodecSpec::for_tokens_dir(dir)?;
    if !found.same_layout(codec) {
        bail!(
            "{} was encoded with {:?}, but the model uses {:?}",
            dir.display(),
            found,
            codec
        );
    }
    Ok(())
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
    if !options.sampling.temperature.is_finite()
        || !(0.05..=2.0).contains(&options.sampling.temperature)
    {
        bail!("sampling temperature must be between 0.05 and 2.0");
    }
    if !options.sampling.top_p.is_finite() || !(0.0..=1.0).contains(&options.sampling.top_p) {
        bail!("sampling top_p must be between 0 and 1");
    }
    if !options.sampling.repetition_penalty.is_finite()
        || !(1.0..=2.0).contains(&options.sampling.repetition_penalty)
    {
        bail!("sampling repetition_penalty must be between 1.0 and 2.0");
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

    check_tokens_codec(&options.tokens_dir, &config.codec)?;
    let codec = config.codec()?;
    let tokenizer = MidiTokenizer::for_config(config)?;
    let (dataset, streams) = load_dataset(
        &options.tokens_dir,
        &tokenizer,
        options.max_streams,
        &options.shard,
    )?;
    if dataset.is_empty() {
        bail!("no token streams found for training shard");
    }
    println!(
        "Shard {}/{}: {} streams, {} tokens",
        options.shard.index,
        options.shard.count,
        streams,
        dataset.len()
    );

    let sample_rng = RefCell::new(StdRng::seed_from_u64(config.seed ^ 0x5eed));
    let callback_count = Cell::new(0usize);
    let checkpoint_path = options.checkpoint.clone();
    let checkpoint_every = options.checkpoint_every;
    let sample_every = options.sample_every;
    let sample_tokens = options.sample_tokens;
    let sampling = options.sampling;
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
            let prompt = [tokenizer.bos_id()];
            let tokens = generate_tokens(
                model,
                codec.as_ref(),
                &mut *rng,
                &prompt,
                sample_tokens,
                sampling,
            )
            .expect("sampling during training failed");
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
    /// For the candle cores, as in [`TrainOptions`].
    pub device: DeviceChoice,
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

    check_tokens_codec(&options.tokens_dir, &config.codec)?;
    let tokenizer = MidiTokenizer::for_config(&config)?;
    let (dataset, _) = load_dataset(
        &options.tokens_dir,
        &tokenizer,
        None,
        &ShardOptions::default(),
    )?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shards_partition_the_dataset() {
        let base = std::env::temp_dir().join(format!("sp-midi-shards-{}", std::process::id()));
        fs::remove_dir_all(&base).ok();
        let tokens = base.join("tokens");
        fs::create_dir_all(&tokens).unwrap();
        for i in 0..10 {
            fs::write(tokens.join(format!("f{i:02}.tok")), "<BOS> N60 D4 <EOS>").unwrap();
        }

        let tokenizer = MidiTokenizer::new();
        let (full, full_streams) =
            load_dataset(&tokens, &tokenizer, None, &ShardOptions::default()).unwrap();
        assert_eq!(full_streams, 10);
        assert_eq!(full.len(), 40);

        let mut streams = 0;
        let mut ids = 0;
        for index in 0..3 {
            let shard = ShardOptions { index, count: 3 };
            let (data, count) = load_dataset(&tokens, &tokenizer, None, &shard).unwrap();
            assert!(!data.is_empty());
            streams += count;
            ids += data.len();
        }
        assert_eq!(streams, full_streams);
        assert_eq!(ids, full.len());

        assert!(load_dataset(
            &tokens,
            &tokenizer,
            None,
            &ShardOptions { index: 3, count: 3 }
        )
        .is_err());
        assert!(load_dataset(
            &tokens,
            &tokenizer,
            None,
            &ShardOptions { index: 0, count: 0 }
        )
        .is_err());
        fs::remove_dir_all(&base).ok();
    }
}
