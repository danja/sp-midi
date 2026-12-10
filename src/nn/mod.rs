//! Model cores behind one interface.
//!
//! Generation, evaluation and (later) the plugin talk to [`LanguageModel`] /
//! [`IncrementalModel`], so femtoGPT and the candle transformer are
//! interchangeable and can be compared on the same data.
//!
//! - [`femto`]: the vendored femtoGPT, wrapped. Recomputes the window for
//!   every token.
//! - `candle` (cargo feature `candle`): pre-norm transformer with rotary
//!   positions, weight-tied embeddings and a key-value cache.

#[cfg(feature = "candle")]
pub mod candle;
#[cfg(feature = "candle")]
pub mod candle_train;
pub mod embedded;
pub mod femto;
#[cfg(feature = "candle")]
pub mod lstm;
pub mod lstm_cpu;

use anyhow::{Context, Result};
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

use crate::codec::{Codec, EOS_ID};
use crate::density::DensityShaping;
use crate::model::ModelConfig;
use crate::runtime::{sample_masked, SamplingOptions};

/// Which implementation a checkpoint belongs to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Core {
    /// Vendored femtoGPT (`.bin` checkpoints, bincode).
    #[default]
    Femto,
    /// candle transformer (`.safetensors` checkpoints). Needs the `candle`
    /// cargo feature.
    Candle,
    /// LSTM (`.safetensors` checkpoints): constant cost per token, fixed-size
    /// state. Training needs the `candle` cargo feature; inference
    /// (`lstm_cpu`) doesn't.
    Lstm,
}

/// Feed-forward activation ("transfer function") of the candle core.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Activation {
    #[default]
    Gelu,
    /// Snake, `x + sin²(a·x)/a` with a learnable frequency `a` per channel
    /// (Liu Ziyin et al. 2020; per-channel `a` as in BigVGAN). Periodic but
    /// monotonic, so it trains like ReLU-family activations.
    Snake,
}

/// A next-token model over a fixed context window.
pub trait LanguageModel {
    fn config(&self) -> &ModelConfig;
    /// Logits for the token after `tokens` (at most `num_tokens` of them).
    fn next_logits(&mut self, tokens: &[usize]) -> Result<Vec<f32>>;
}

/// Token-by-token inference. Cores with a cache make each step cheap.
pub trait IncrementalModel: LanguageModel {
    /// Forget all state.
    fn reset(&mut self);
    /// Feed one token; returns logits for the next one.
    fn push(&mut self, token: usize) -> Result<Vec<f32>>;
}

/// Incremental inference for any [`LanguageModel`] by keeping the last
/// `num_tokens` tokens and recomputing them each step.
pub struct Windowed<M> {
    pub model: M,
    window: Vec<usize>,
}

impl<M: LanguageModel> Windowed<M> {
    pub fn new(model: M) -> Self {
        Self {
            model,
            window: Vec::new(),
        }
    }
}

impl<M: LanguageModel> LanguageModel for Windowed<M> {
    fn config(&self) -> &ModelConfig {
        self.model.config()
    }

    fn next_logits(&mut self, tokens: &[usize]) -> Result<Vec<f32>> {
        self.model.next_logits(tokens)
    }
}

impl<M: LanguageModel> IncrementalModel for Windowed<M> {
    fn reset(&mut self) {
        self.window.clear();
    }

    fn push(&mut self, token: usize) -> Result<Vec<f32>> {
        self.window.push(token);
        let context = self.model.config().num_tokens;
        if self.window.len() > context {
            self.window.drain(..self.window.len() - context);
        }
        self.model.next_logits(&self.window)
    }
}

/// Generate `count` tokens after `prompt` under the codec's grammar.
/// Returns prompt plus generated tokens.
pub fn generate_with<R: Rng>(
    model: &mut dyn IncrementalModel,
    codec: &dyn Codec,
    rng: &mut R,
    prompt: &[usize],
    count: usize,
    options: SamplingOptions,
) -> Result<Vec<usize>> {
    Ok(generate_shaped(
        model,
        codec,
        rng,
        prompt,
        count,
        options,
        DensityShaping::OFF,
    )?
    .tokens)
}

/// Tokens from [`generate_shaped`] and how likely the *unshaped* model finds
/// the generated part: mean log-probability per generated token. Shaping that
/// pushes the model far from its own distribution shows up as a drop.
pub struct Generated {
    pub tokens: Vec<usize>,
    pub mean_log_prob: f64,
}

/// [`generate_with`] plus density shaping (event format only; other codecs
/// ignore it).
pub fn generate_shaped<R: Rng>(
    model: &mut dyn IncrementalModel,
    codec: &dyn Codec,
    rng: &mut R,
    prompt: &[usize],
    count: usize,
    options: SamplingOptions,
    shaping: DensityShaping,
) -> Result<Generated> {
    anyhow::ensure!(!prompt.is_empty(), "prompt must not be empty");
    let shaping = if matches!(codec.spec(), crate::codec::CodecSpec::Event { .. }) {
        shaping
    } else {
        DensityShaping::OFF
    };
    let vocab_size = codec.vocab().len();
    let mut grammar = codec.grammar();
    let mut counts = vec![0u32; vocab_size];
    let mut tokens = Vec::with_capacity(prompt.len() + count);
    model.reset();
    let mut logits = Vec::new();
    for &token in prompt {
        if grammar.allowed(token) {
            grammar.push(token);
        }
        counts[token.min(vocab_size - 1)] += 1;
        tokens.push(token);
        logits = model.push(token)?;
    }
    let mut log_prob_sum = 0.0f64;
    for _ in 0..count {
        let last = *tokens.last().expect("prompt is not empty");
        let mut shaped = logits.clone();
        shaping.shape(last, &mut shaped);
        let token = sample_masked(
            rng,
            &shaped,
            |id| grammar.allowed(id) && shaping.allows(last, id),
            &counts,
            options,
        )
        .unwrap_or(EOS_ID);
        log_prob_sum += log_softmax_at(&logits, token);
        grammar.push(token);
        counts[token] = counts[token].saturating_add(1);
        tokens.push(token);
        logits = model.push(token)?;
    }
    Ok(Generated {
        tokens,
        mean_log_prob: if count == 0 {
            0.0
        } else {
            log_prob_sum / count as f64
        },
    })
}

/// `log softmax(logits)[index]`.
fn log_softmax_at(logits: &[f32], index: usize) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&x| f64::from(x - max).exp()).sum();
    f64::from(logits.get(index).copied().unwrap_or(f32::NEG_INFINITY) - max) - sum.ln()
}

/// Config sidecar of a checkpoint: `model.bin` / `model.safetensors` →
/// `model.json`.
pub fn config_path(checkpoint: &Path) -> PathBuf {
    checkpoint.with_extension("json")
}

pub fn read_config(checkpoint: &Path) -> Result<ModelConfig> {
    let path = config_path(checkpoint);
    let text = std::fs::read_to_string(&path)
        .with_context(|| format!("reading model config {}", path.display()))?;
    let config: ModelConfig = serde_json::from_str(&text)?;
    config.validate()?;
    Ok(config)
}

/// Load a checkpoint of either core for inference.
pub fn load_incremental(checkpoint: &Path) -> Result<(Box<dyn IncrementalModel>, ModelConfig)> {
    let config = read_config(checkpoint)?;
    let model: Box<dyn IncrementalModel> = match config.core {
        Core::Femto => Box::new(Windowed::new(femto::FemtoModel::load(checkpoint)?)),
        #[cfg(feature = "candle")]
        Core::Candle => Box::new(candle::CandleGpt::load(checkpoint)?),
        // Inference uses the plain-Rust LSTM (same results, tested, faster,
        // and available without candle).
        Core::Lstm => Box::new(lstm_cpu::LstmCpu::load(checkpoint)?),
        #[cfg(not(feature = "candle"))]
        Core::Candle => anyhow::bail!(
            "{} is a candle checkpoint; rebuild with default features (`cargo build --release`)",
            checkpoint.display()
        ),
    };
    Ok((model, config))
}
