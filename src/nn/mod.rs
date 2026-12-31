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
pub mod device;
pub mod embedded;
pub mod femto;
#[cfg(feature = "candle")]
pub mod lstm;
pub mod lstm_cpu;
pub mod time_rope;
pub mod transformer_cpu;

use anyhow::{bail, Context, Result};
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
    // The default is for configs from before there was a choice. `train` picks
    // the core of a new model with `training_core`.
    /// Vendored femtoGPT (`.bin` checkpoints, bincode).
    #[default]
    Femto,
    /// candle transformer (`.safetensors` checkpoints). Training needs the
    /// `candle` cargo feature; inference (`transformer_cpu`) doesn't.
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

impl LanguageModel for Box<dyn IncrementalModel> {
    fn config(&self) -> &ModelConfig {
        (**self).config()
    }

    fn next_logits(&mut self, tokens: &[usize]) -> Result<Vec<f32>> {
        (**self).next_logits(tokens)
    }
}

impl IncrementalModel for Box<dyn IncrementalModel> {
    fn reset(&mut self) {
        (**self).reset();
    }

    fn push(&mut self, token: usize) -> Result<Vec<f32>> {
        (**self).push(token)
    }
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

/// Keeps a model within its training context while streaming: after
/// `num_tokens` tokens the state is cleared and rebuilt from the last `keep`.
///
/// Models are trained on windows of `num_tokens` from an empty state. A
/// transformer whose key-value cache just slides on past that point works with
/// keys and values computed from tokens that have since left the window, which
/// training never showed it, and its loss on real music climbs steeply
/// (`examples/window_eval.rs`, `docs/model-core.md`).
pub struct Refreshed<M> {
    pub model: M,
    keep: usize,
    /// Tokens fed since the last rebuild, including the rebuilt ones.
    fed: Vec<usize>,
}

impl<M: IncrementalModel> Refreshed<M> {
    /// Rebuild from half the context: one extra token of work per token.
    pub fn new(model: M) -> Self {
        let keep = model.config().num_tokens / 2;
        Self::keeping(model, keep)
    }

    /// How many tokens a rebuild keeps.
    pub fn keep(&self) -> usize {
        self.keep
    }

    /// `keep` must be below the model's context; it is clamped to it.
    pub fn keeping(model: M, keep: usize) -> Self {
        let keep = keep.min(model.config().num_tokens.saturating_sub(1));
        Self {
            model,
            keep,
            fed: Vec::new(),
        }
    }
}

impl<M: IncrementalModel> LanguageModel for Refreshed<M> {
    fn config(&self) -> &ModelConfig {
        self.model.config()
    }

    /// Computed on the model directly, so the stream starts afresh after it.
    fn next_logits(&mut self, tokens: &[usize]) -> Result<Vec<f32>> {
        self.fed.clear();
        let logits = self.model.next_logits(tokens);
        self.model.reset();
        logits
    }
}

impl<M: IncrementalModel> IncrementalModel for Refreshed<M> {
    fn reset(&mut self) {
        self.fed.clear();
        self.model.reset();
    }

    fn push(&mut self, token: usize) -> Result<Vec<f32>> {
        if self.fed.len() >= self.model.config().num_tokens {
            self.fed.drain(..self.fed.len() - self.keep);
            self.model.reset();
            for &past in &self.fed {
                self.model.push(past)?;
            }
        }
        self.fed.push(token);
        self.model.push(token)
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

/// The core to train at `checkpoint`. Without a request, an existing
/// checkpoint keeps its own core and a new one is a candle transformer.
pub fn training_core(requested: Option<Core>, checkpoint: &Path) -> Result<Core> {
    let saved = match config_path(checkpoint).is_file() {
        true => Some(read_config(checkpoint)?.core),
        false => None,
    };
    if checkpoint.is_file() {
        if let (None, Some(saved)) = (requested, saved) {
            return Ok(saved);
        }
    }
    let core = requested.unwrap_or(Core::Candle);
    if requested.is_none() && checkpoint.extension().is_some_and(|ext| ext == "bin") {
        bail!(
            "{} looks like a femtoGPT checkpoint, but the default core is candle: \
             use a .safetensors path, or --core femto",
            checkpoint.display()
        );
    }
    // The config sits next to the weights under the same name, whatever the
    // core, so `model.safetensors` would take over `model.bin`'s.
    if let Some(saved) = saved.filter(|saved| *saved != core) {
        bail!(
            "{} belongs to a {saved:?} checkpoint; use a new path",
            config_path(checkpoint).display()
        );
    }
    Ok(core)
}

/// Load a checkpoint of any core for inference.
pub fn load_incremental(checkpoint: &Path) -> Result<(Box<dyn IncrementalModel>, ModelConfig)> {
    let config = read_config(checkpoint)?;
    let model: Box<dyn IncrementalModel> = match config.core {
        Core::Femto => Box::new(Windowed::new(femto::FemtoModel::load(checkpoint)?)),
        // Phase features need song time, which only the candle core tracks. Its
        // cache still slides past the context, with the cost described at
        // `Refreshed`.
        #[cfg(feature = "candle")]
        Core::Candle if config.phase_features => Box::new(candle::CandleGpt::load(checkpoint)?),
        // Inference uses the plain-Rust LSTM (same results, tested, faster,
        // and available without candle).
        Core::Lstm => Box::new(lstm_cpu::LstmCpu::load(checkpoint)?),
        Core::Candle => Box::new(Refreshed::new(transformer_cpu::TransformerCpu::load(
            checkpoint,
        )?)),
    };
    Ok((model, config))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_models_are_transformers_and_old_ones_keep_their_core() {
        let dir = std::env::temp_dir().join(format!("sp-midi-core-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let new = dir.join("new.safetensors");
        assert_eq!(training_core(None, &new).unwrap(), Core::Candle);
        assert_eq!(training_core(Some(Core::Lstm), &new).unwrap(), Core::Lstm);
        // The default core doesn't write femtoGPT files.
        assert!(training_core(None, &dir.join("new.bin")).is_err());

        // A femtoGPT checkpoint from before configs named the core.
        let old = dir.join("old.bin");
        let mut config = serde_json::to_value(ModelConfig::default()).unwrap();
        config.as_object_mut().unwrap().remove("core");
        std::fs::write(config_path(&old), config.to_string()).unwrap();
        std::fs::write(&old, b"").unwrap();
        assert_eq!(training_core(None, &old).unwrap(), Core::Femto);
        // It shares its config's name with this one.
        assert!(training_core(None, &dir.join("old.safetensors")).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
