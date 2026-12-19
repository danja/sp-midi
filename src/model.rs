//! Wrapper around femtoGPT: vocabulary adapter, config, checkpoints, and LR schedule.

use anyhow::{bail, Context, Result};
use femto_gpt::gpt::{TrainingState, GPT};
use femto_gpt::graph::CpuGraph;
use femto_gpt::tokenizer::Tokenizer;
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

use crate::codec::{Codec, CodecSpec, Vocab};
use crate::tokens::BOS_TOKEN;

pub const CONFIG_VERSION: u32 = 1;
/// Layout version of the default (event) codec.
pub const VOCAB_VERSION: u32 = 3;

/// Hyperparameters needed to reconstruct a model from a checkpoint.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct ModelConfig {
    pub config_version: u32,
    pub vocab_version: u32,
    pub vocab_size: usize,
    pub embedding_degree: usize,
    pub num_tokens: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_size: usize,
    pub dropout: f32,
    pub seed: u64,
    /// Token layout the model was trained on. Configs written before codecs
    /// existed have no field and use the event codec.
    #[serde(default)]
    pub codec: CodecSpec,
    /// Which model implementation the checkpoint belongs to.
    #[serde(default)]
    pub core: crate::nn::Core,
    /// Feed-forward activation (candle core only; femtoGPT is GELU).
    #[serde(default)]
    pub activation: crate::nn::Activation,
    /// Add musical phase features (sin/cos of song time at beat and bar
    /// periods) to every token's input. Candle core only.
    #[serde(default)]
    pub phase_features: bool,
    /// Attention heads whose rotary positions follow song time instead of
    /// token position (`nn::time_rope`). Transformer cores only; 0 is plain
    /// RoPE, as before the field existed.
    #[serde(default)]
    pub time_heads: usize,
    /// LSTM units per layer (LSTM core only); 0 means 2 × `embedding_degree`.
    #[serde(default)]
    pub hidden_size: usize,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self::for_codec(CodecSpec::default()).expect("default codec builds")
    }
}

impl ModelConfig {
    /// Default hyperparameters with vocabulary fields filled from `codec`.
    pub fn for_codec(codec: CodecSpec) -> Result<Self> {
        let vocab_size = codec.build()?.vocab().len();
        Ok(Self {
            config_version: CONFIG_VERSION,
            vocab_version: codec.vocab_version(),
            vocab_size,
            embedding_degree: 64,
            num_tokens: 64,
            num_layers: 4,
            num_heads: 4,
            head_size: 16,
            dropout: 0.0,
            seed: 42,
            codec,
            core: crate::nn::Core::Femto,
            activation: crate::nn::Activation::Gelu,
            phase_features: false,
            time_heads: 0,
            hidden_size: 0,
        })
    }

    pub fn codec(&self) -> Result<Box<dyn Codec>> {
        self.codec.build()
    }

    pub fn validate(&self) -> Result<()> {
        if self.core == crate::nn::Core::Femto && self.activation != crate::nn::Activation::Gelu {
            bail!("femtoGPT only supports the GELU activation; use --core candle");
        }
        if self.core == crate::nn::Core::Femto && self.phase_features {
            bail!("phase features need --core candle");
        }
        if self.time_heads > 0 && self.core != crate::nn::Core::Candle {
            bail!("time heads need --core candle");
        }
        if self.time_heads > self.num_heads {
            bail!("--time-heads can't be more than --heads");
        }
        if self.config_version != CONFIG_VERSION {
            bail!("unsupported config version {}", self.config_version);
        }
        if self.vocab_version != self.codec.vocab_version() {
            bail!(
                "vocabulary version {} does not match codec version {}",
                self.vocab_version,
                self.codec.vocab_version()
            );
        }
        let vocab_len = self.codec()?.vocab().len();
        if self.vocab_size != vocab_len {
            bail!(
                "vocab size {} does not match the codec's {}",
                self.vocab_size,
                vocab_len
            );
        }
        if self.num_heads == 0 || !self.embedding_degree.is_multiple_of(self.num_heads) {
            bail!("embedding_degree must be divisible by num_heads");
        }
        if self.head_size * self.num_heads != self.embedding_degree {
            bail!("head_size * num_heads must equal embedding_degree");
        }
        Ok(())
    }
}

/// Adapter from the fixed symbol table to femtoGPT's text-based Tokenizer trait.
pub struct MidiTokenizer {
    symbols: Vec<String>,
    ids: HashMap<String, usize>,
}

impl Default for MidiTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl MidiTokenizer {
    /// Tokenizer for the default event codec.
    pub fn new() -> Self {
        Self::from_vocab(CodecSpec::default().build().expect("event codec").vocab())
    }

    pub fn for_config(config: &ModelConfig) -> Result<Self> {
        Ok(Self::from_vocab(config.codec()?.vocab()))
    }

    pub fn from_vocab(vocab: &Vocab) -> Self {
        let symbols = vocab.symbols().to_vec();
        let ids = symbols
            .iter()
            .enumerate()
            .map(|(id, symbol)| (symbol.clone(), id))
            .collect();
        Self { symbols, ids }
    }

    pub fn bos_id(&self) -> usize {
        self.ids[BOS_TOKEN]
    }
}

impl Tokenizer for MidiTokenizer {
    fn vocab_size(&self) -> usize {
        self.symbols.len()
    }

    fn tokenize(&self, string: &str) -> Vec<usize> {
        string
            .split_whitespace()
            .map(|symbol| {
                *self
                    .ids
                    .get(symbol)
                    .unwrap_or_else(|| panic!("unknown token symbol: {symbol}"))
            })
            .collect()
    }

    fn untokenize(&self, tokens: &[usize]) -> String {
        tokens
            .iter()
            .map(|id| {
                self.symbols
                    .get(*id)
                    .unwrap_or_else(|| panic!("token ID out of range: {id}"))
                    .as_str()
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Construct a fresh CPU model from a validated config.
pub fn build_model<R: Rng>(rng: &mut R, config: &ModelConfig) -> Result<GPT<CpuGraph>> {
    config.validate()?;
    let model = GPT::new(
        rng,
        CpuGraph::new(),
        None, // CPU training parallelises over graph clones.
        config.vocab_size,
        config.embedding_degree,
        config.num_tokens,
        config.num_layers,
        config.num_heads,
        config.head_size,
        config.dropout,
    )?;
    Ok(model)
}

fn write_bytes_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut temporary = OsString::from(path.as_os_str());
    temporary.push(".tmp");
    let temporary = PathBuf::from(temporary);
    fs::write(&temporary, bytes).with_context(|| format!("writing {}", temporary.display()))?;
    fs::rename(&temporary, path).with_context(|| format!("renaming to {}", path.display()))?;
    Ok(())
}

/// Save weights, optimizer state, and the config sidecar.
pub fn save_checkpoint(model: &mut GPT<CpuGraph>, config: &ModelConfig, path: &Path) -> Result<()> {
    model.sync()?;
    let state: TrainingState = model.get_training_state()?;
    let bytes = bincode::serialize(&state)?;
    write_bytes_atomic(path, &bytes)?;
    let sidecar = path.with_extension("json");
    let metadata = serde_json::to_string_pretty(config)?;
    write_bytes_atomic(&sidecar, metadata.as_bytes())?;
    Ok(())
}

/// Load weights into a model and return the config stored with the checkpoint.
pub fn load_checkpoint(model: &mut GPT<CpuGraph>, path: &Path) -> Result<ModelConfig> {
    let sidecar = path.with_extension("json");
    let metadata = fs::read_to_string(&sidecar)
        .with_context(|| format!("reading checkpoint config {}", sidecar.display()))?;
    let config: ModelConfig = serde_json::from_str(&metadata)?;
    config.validate()?;

    let bytes = fs::read(path).with_context(|| format!("reading checkpoint {}", path.display()))?;
    let state: TrainingState = bincode::deserialize(&bytes)?;
    model.set_training_state(state, true)?;
    model.sync()?;
    Ok(config)
}

/// Linear warmup then linear decay, matching femtoGPT's own example.
#[derive(Clone, Copy, Debug)]
pub struct LrSchedule {
    pub base: f32,
    pub minimum: f32,
    pub warmup_steps: usize,
    pub decay_steps: usize,
}

impl Default for LrSchedule {
    fn default() -> Self {
        Self {
            base: 0.001,
            minimum: 0.00001,
            warmup_steps: 100,
            decay_steps: 50_000,
        }
    }
}

impl LrSchedule {
    pub fn rate(&self, step: usize) -> f32 {
        if step < self.warmup_steps {
            (self.base / self.warmup_steps as f32) * step as f32
        } else {
            self.base
                - (self.base - self.minimum)
                    * ((step - self.warmup_steps) as f32 / self.decay_steps as f32)
        }
        .max(self.minimum)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizer_round_trip() {
        let tokenizer = MidiTokenizer::new();
        let stream = "<BOS> N60 D12 R D4 <EOS>";
        let tokens = tokenizer.tokenize(stream);
        assert_eq!(tokens.len(), 6);
        assert_eq!(tokenizer.bos_id(), 0);
        assert_eq!(tokenizer.untokenize(&tokens), stream);
    }

    #[test]
    fn learning_rate_warms_up_then_decays() {
        let schedule = LrSchedule::default();
        assert!(schedule.rate(0) < schedule.rate(50));
        assert!(schedule.rate(50) < schedule.rate(100));
        assert!(schedule.rate(100) > schedule.rate(1_000));
    }
}
