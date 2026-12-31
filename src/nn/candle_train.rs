//! Training and evaluation shared by the candle-based cores (transformer,
//! LSTM). A core implements [`CandleTrainable`]; the loop, batching, LR
//! schedule, checkpoints and `Step: N Loss: X` output are the same for all, so
//! runs compare directly.

use anyhow::{bail, ensure, Result};
use candle_core::{Device, Tensor, Var};
use candle_nn::loss::cross_entropy;
use candle_nn::{AdamW, Optimizer, ParamsAdamW};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use super::candle::token_ticks;
use crate::model::{MidiTokenizer, ModelConfig};
use crate::train::{
    check_tokens_codec, load_dataset_as, EvaluateOptions, ShardOptions, TrainOptions,
};

/// What the shared loop needs from a candle core.
pub trait CandleTrainable: Sized {
    /// A freshly initialised model; sets `config.core` to this core.
    fn create(config: &ModelConfig, device: &Device) -> Result<Self>;
    fn load(checkpoint: &Path, device: &Device) -> Result<Self>;
    fn save(&self, checkpoint: &Path) -> Result<()>;
    fn model_config(&self) -> &ModelConfig;
    fn vars(&self) -> Vec<Var>;
    /// Mean next-token cross-entropy over `batch` windows laid out row by row.
    fn loss(
        &mut self,
        inputs: &[usize],
        ticks: &[u64],
        targets: &[usize],
        batch: usize,
    ) -> Result<Tensor>;

    fn parameter_count(&self) -> usize {
        self.vars().iter().map(|var| var.elem_count()).sum()
    }
}

/// A target training should not learn from ([`crate::codec::Codec::scored`]).
pub(crate) const NOT_SCORED: usize = usize::MAX;

/// Mean cross-entropy of `(windows, time, vocab)` logits over the targets that
/// are scored. Without any [`NOT_SCORED`] it is over all of them.
pub(crate) fn next_token_loss(logits: &Tensor, targets: &[usize], vocab: usize) -> Result<Tensor> {
    let mut logits = logits.reshape(((), vocab))?;
    let device = logits.device().clone();
    let scored = |target: &usize| *target != NOT_SCORED;
    if !targets.iter().all(scored) {
        let rows: Vec<u32> = (0u32..)
            .zip(targets)
            .filter_map(|(row, target)| scored(target).then_some(row))
            .collect();
        if rows.is_empty() {
            return Ok((logits.sum_all()? * 0.0)?);
        }
        let count = rows.len();
        logits = logits.index_select(&Tensor::from_vec(rows, count, &device)?, 0)?;
    }
    let targets: Vec<u32> = targets
        .iter()
        .filter(|target| scored(target))
        .map(|&target| target as u32)
        .collect();
    let count = targets.len();
    Ok(cross_entropy(
        &logits,
        &Tensor::from_vec(targets, count, &device)?,
    )?)
}

/// Which tokens of the dataset are scored; empty if all are.
fn dataset_scored(config: &ModelConfig, dataset: &[u16]) -> Result<Vec<bool>> {
    let codec = config.codec()?;
    if codec.scored(&[]).is_none() {
        return Ok(Vec::new());
    }
    let tokens: Vec<usize> = dataset.iter().map(|&token| usize::from(token)).collect();
    Ok(codec.scored(&tokens).unwrap_or_default())
}

/// Random windows with the targets that aren't scored marked.
fn scored_windows<R: Rng>(
    data: (&[u16], &[u64], &[bool]),
    batch: usize,
    context: usize,
    rng: &mut R,
) -> (Vec<usize>, Vec<u64>, Vec<usize>) {
    let (dataset, ticks, scored) = data;
    let (inputs, input_ticks, mut targets, starts) = windows(dataset, ticks, batch, context, rng);
    if !scored.is_empty() {
        for (row, start) in targets.chunks_mut(context).zip(starts) {
            for (offset, target) in row.iter_mut().enumerate() {
                if !scored[(start + offset + 1) % dataset.len()] {
                    *target = NOT_SCORED;
                }
            }
        }
    }
    (inputs, input_ticks, targets)
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct TrainState {
    step: usize,
}

fn state_path(checkpoint: &Path) -> PathBuf {
    checkpoint.with_extension("train.json")
}

/// Song time of every token, or nothing for a model that doesn't use it: at
/// 8 bytes a token it would be most of the memory on a large corpus.
fn dataset_ticks(config: &ModelConfig, dataset: &[u16]) -> Result<Vec<u64>> {
    if !config.phase_features && config.time_heads == 0 {
        return Ok(Vec::new());
    }
    Ok(token_ticks(
        config.codec()?.as_ref(),
        dataset.iter().map(|&token| usize::from(token)),
    ))
}

/// [`windows`] without their starts.
#[cfg(test)]
pub(crate) fn sample_windows<R: Rng>(
    dataset: &[u16],
    ticks: &[u64],
    batch: usize,
    context: usize,
    rng: &mut R,
) -> (Vec<usize>, Vec<u64>, Vec<usize>) {
    let (inputs, ticks, targets, _) = windows(dataset, ticks, batch, context, rng);
    (inputs, ticks, targets)
}

/// Random windows of `context + 1` tokens (wrapping at the end), as femtoGPT
/// samples them, with the song time of each input token and where they start.
fn windows<R: Rng>(
    dataset: &[u16],
    ticks: &[u64],
    batch: usize,
    context: usize,
    rng: &mut R,
) -> (Vec<usize>, Vec<u64>, Vec<usize>, Vec<usize>) {
    let mut starts = Vec::with_capacity(batch);
    let mut inputs = Vec::with_capacity(batch * context);
    let mut input_ticks = Vec::with_capacity(batch * context);
    let mut targets = Vec::with_capacity(batch * context);
    for _ in 0..batch {
        let start = rng.gen_range(0..dataset.len());
        starts.push(start);
        for offset in 0..context {
            let index = (start + offset) % dataset.len();
            inputs.push(usize::from(dataset[index]));
            input_ticks.push(ticks.get(index).copied().unwrap_or(0));
            targets.push(usize::from(dataset[(index + 1) % dataset.len()]));
        }
    }
    (inputs, input_ticks, targets, starts)
}

/// Train (or resume) a candle-based model. Resuming restores weights and the
/// step count; AdamW moments start fresh.
pub fn train<M: CandleTrainable>(config: &ModelConfig, options: &TrainOptions) -> Result<()> {
    if options.steps == 0 || options.batch_size == 0 {
        bail!("steps and batch_size must be positive");
    }
    let device = options.device.open()?;
    check_tokens_codec(&options.tokens_dir, &config.codec)?;
    let tokenizer = MidiTokenizer::for_config(config)?;
    let (dataset, streams) = load_dataset_as::<u16>(
        &options.tokens_dir,
        &tokenizer,
        options.max_streams,
        &options.shard,
    )?;
    ensure!(
        dataset.len() > config.num_tokens,
        "not enough tokens to train on"
    );
    let dataset_ticks = dataset_ticks(config, &dataset)?;
    let scored = dataset_scored(config, &dataset)?;

    let mut model = M::create(config, &device)?;
    let mut state = TrainState::default();
    if options.checkpoint.is_file() {
        let saved = super::read_config(&options.checkpoint)?;
        let mut wanted = model.model_config().clone();
        wanted.seed = saved.seed;
        if saved != wanted {
            bail!(
                "checkpoint {} has a different config; use a new path",
                options.checkpoint.display()
            );
        }
        model = M::load(&options.checkpoint, &device)?;
        if let Ok(text) = fs::read_to_string(state_path(&options.checkpoint)) {
            state = serde_json::from_str(&text)?;
        }
        println!(
            "Resuming {} at step {}",
            options.checkpoint.display(),
            state.step
        );
    }
    println!(
        "{:?} core on {:?}: {} parameters, {} tokens from {} streams",
        model.model_config().core,
        options.device,
        model.parameter_count(),
        dataset.len(),
        streams
    );

    let mut optimizer = AdamW::new(
        model.vars(),
        ParamsAdamW {
            lr: f64::from(options.schedule.rate(state.step)),
            weight_decay: 0.01,
            ..ParamsAdamW::default()
        },
    )?;
    let mut rng = StdRng::seed_from_u64(config.seed ^ state.step as u64);
    let save = |model: &M, state: &TrainState| -> Result<()> {
        model.save(&options.checkpoint)?;
        fs::write(
            state_path(&options.checkpoint),
            serde_json::to_string(state)?,
        )?;
        Ok(())
    };

    for _ in 0..options.steps {
        let started = Instant::now();
        optimizer.set_learning_rate(f64::from(options.schedule.rate(state.step)));
        let (inputs, ticks, targets) = scored_windows(
            (&dataset, &dataset_ticks, &scored),
            options.batch_size,
            config.num_tokens,
            &mut rng,
        );
        let loss = model.loss(&inputs, &ticks, &targets, options.batch_size)?;
        optimizer.backward_step(&loss)?;
        state.step += 1;
        println!(
            "Step: {} Loss: {} (Elapsed: {}ms)",
            state.step,
            loss.to_scalar::<f32>()?,
            started.elapsed().as_millis()
        );
        if state.step.is_multiple_of(options.checkpoint_every.max(1)) {
            save(&model, &state)?;
            if options.keep_checkpoints {
                let name = format!("checkpoint-step-{:06}.safetensors", state.step);
                model.save(&options.checkpoint.with_file_name(name))?;
            }
            println!("Saved checkpoint at optimizer step {}", state.step);
        }
    }
    save(&model, &state)?;
    println!("Saved final checkpoint to {}", options.checkpoint.display());
    Ok(())
}

/// Held-out loss over random windows, printed as `Step: N Loss: X` lines.
pub fn evaluate_loss<M: CandleTrainable>(options: &EvaluateOptions) -> Result<()> {
    let mut model = M::load(&options.checkpoint, &options.device.open()?)?;
    let config = model.model_config().clone();
    check_tokens_codec(&options.tokens_dir, &config.codec)?;
    let tokenizer = MidiTokenizer::for_config(&config)?;
    let (dataset, _) = load_dataset_as::<u16>(
        &options.tokens_dir,
        &tokenizer,
        None,
        &ShardOptions::default(),
    )?;
    let dataset_ticks = dataset_ticks(&config, &dataset)?;
    let scored = dataset_scored(&config, &dataset)?;
    let mut rng = StdRng::seed_from_u64(0xe7a1);
    for step in 1..=options.steps {
        let (inputs, ticks, targets) = scored_windows(
            (&dataset, &dataset_ticks, &scored),
            options.batch_size,
            config.num_tokens,
            &mut rng,
        );
        let loss = model.loss(&inputs, &ticks, &targets, options.batch_size)?;
        println!("Step: {step} Loss: {}", loss.to_scalar::<f32>()?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unscored_targets_leave_the_loss_alone() {
        let logits = [0.5f32, 1.0, -1.0, 9.0, 0.0, 2.0, 0.1, 0.2, 0.3];
        let all = Tensor::new(&logits, &Device::Cpu).unwrap();
        let kept: Vec<f32> = [&logits[..3], &logits[6..]].concat();
        let kept = Tensor::new(kept, &Device::Cpu).unwrap();
        let loss = |logits: &Tensor, targets: &[usize]| {
            let loss = next_token_loss(logits, targets, 3).unwrap();
            loss.to_scalar::<f32>().unwrap()
        };
        assert_eq!(loss(&all, &[1, NOT_SCORED, 2]), loss(&kept, &[1, 2]));
        assert_eq!(loss(&all, &[NOT_SCORED; 3]), 0.0);
    }

    #[test]
    fn windows_mark_the_tokens_that_are_not_scored() {
        let dataset: Vec<u16> = (0..50).collect();
        let scored: Vec<bool> = dataset.iter().map(|token| token % 3 == 0).collect();
        let mut rng = StdRng::seed_from_u64(2);
        let (inputs, _, targets) = scored_windows((&dataset, &[], &scored), 4, 20, &mut rng);
        for (input, target) in inputs.into_iter().zip(targets) {
            let next = (input + 1) % 50;
            assert_eq!(target, if next % 3 == 0 { next } else { NOT_SCORED });
        }
    }
}

/// These need an NVIDIA card: `cargo test --release --features cuda`.
#[cfg(all(test, feature = "cuda"))]
mod gpu_tests {
    use super::super::{candle::CandleGpt, device::DeviceChoice, lstm::LstmLm, Core};
    use super::*;
    use crate::codec::CodecSpec;

    /// Losses of a few optimizer steps from the checkpoint, on one repeated batch.
    fn losses<M: CandleTrainable>(checkpoint: &Path, device: DeviceChoice) -> Vec<f32> {
        let mut model = M::load(checkpoint, &device.open().unwrap()).unwrap();
        let config = model.model_config().clone();
        let mut optimizer = AdamW::new_lr(model.vars(), 1e-3).unwrap();
        let batch = 4;
        let count = batch * config.num_tokens;
        let token = |i: usize| (i * 37 + i / 5) % config.vocab_size;
        let inputs: Vec<usize> = (0..count).map(token).collect();
        let targets: Vec<usize> = (1..=count).map(token).collect();
        let ticks = vec![0; count];
        (0..20)
            .map(|_| {
                let loss = model.loss(&inputs, &ticks, &targets, batch).unwrap();
                optimizer.backward_step(&loss).unwrap();
                loss.to_scalar::<f32>().unwrap()
            })
            .collect()
    }

    /// The same weights and batch have to train the same way on both devices,
    /// which also shows that gradients reach the parameters on the GPU.
    fn trains_alike<M: CandleTrainable>(core: Core) {
        let config = ModelConfig {
            embedding_degree: 32,
            num_tokens: 16,
            num_layers: 2,
            num_heads: 2,
            head_size: 16,
            core,
            ..ModelConfig::for_codec(CodecSpec::default()).unwrap()
        };
        let name = format!("sp-midi-gpu-{core:?}-{}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        let path = dir.join("model.safetensors");
        let gpu = DeviceChoice::Cuda.open().unwrap();
        M::create(&config, &gpu).unwrap().save(&path).unwrap();
        let on_cpu = losses::<M>(&path, DeviceChoice::Cpu);
        let on_gpu = losses::<M>(&path, DeviceChoice::Cuda);
        std::fs::remove_dir_all(dir).ok();
        assert!(on_cpu[19] < on_cpu[0] - 0.1, "not learning: {on_cpu:?}");
        for (a, b) in on_cpu.iter().zip(&on_gpu) {
            assert!((a - b).abs() < 1e-2, "cpu {on_cpu:?}\ngpu {on_gpu:?}");
        }
    }

    #[test]
    fn transformer_trains_alike_on_gpu_and_cpu() {
        trains_alike::<CandleGpt>(Core::Candle);
    }

    #[test]
    fn lstm_trains_alike_on_gpu_and_cpu() {
        trains_alike::<LstmLm>(Core::Lstm);
    }
}
