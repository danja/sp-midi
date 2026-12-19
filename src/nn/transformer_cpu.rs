//! Inference for the candle transformer in plain Rust: no candle, one token at
//! a time with a key-value cache. Reads the same `.safetensors` checkpoint
//! `candle.rs` trains, and a test checks both give the same logits. With this
//! the plugin, which builds without candle, can run those models.
//!
//! The cache is a ring of the last `num_tokens` keys and values per layer, so
//! it slides like the candle core's and never grows. For generation, wrap it in
//! [`super::Refreshed`]: predictions get much worse once the cache slides past
//! the training context. Phase features aren't
//! supported.

use anyhow::{ensure, Context, Result};
use safetensors::SafeTensors;
use std::path::Path;

use super::lstm_cpu::{add_matvec, tensor};
use super::time_rope::{self, TickTracker};
use super::{Activation, Core, IncrementalModel, LanguageModel};
use crate::model::ModelConfig;

const ROPE_BASE: f32 = 10_000.0;
const NORM_EPSILON: f32 = 1e-5;

#[derive(Clone)]
struct LayerNorm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl LayerNorm {
    fn load(tensors: &SafeTensors, name: &str, size: usize) -> Result<Self> {
        Ok(Self {
            weight: tensor(tensors, &format!("{name}.weight"), &[size])?,
            bias: tensor(tensors, &format!("{name}.bias"), &[size])?,
        })
    }

    fn apply(&self, x: &[f32], out: &mut [f32]) {
        let count = x.len() as f32;
        let mean = x.iter().sum::<f32>() / count;
        let variance = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / count;
        let scale = 1.0 / (variance + NORM_EPSILON).sqrt();
        for (i, o) in out.iter_mut().enumerate() {
            *o = (x[i] - mean) * scale * self.weight[i] + self.bias[i];
        }
    }
}

#[derive(Clone)]
struct Block {
    ln1: LayerNorm,
    /// `(3·inner, embed)` row-major: queries, keys, values.
    qkv: Vec<f32>,
    /// `(embed, inner)`.
    proj: Vec<f32>,
    ln2: LayerNorm,
    /// `(4·embed, embed)`.
    fc: Vec<f32>,
    /// `(embed, 4·embed)`.
    out: Vec<f32>,
    /// Per-channel frequencies when the activation is Snake.
    snake_alpha: Option<Vec<f32>>,
    /// Rings of `num_tokens` rows of `inner` floats.
    keys: Vec<f32>,
    values: Vec<f32>,
}

pub struct TransformerCpu {
    config: ModelConfig,
    /// `(vocab, embed)`, also the output head.
    wte: Vec<f32>,
    blocks: Vec<Block>,
    ln_f: LayerNorm,
    /// Rotary frequencies, one per pair of head dimensions.
    frequencies: Vec<f32>,
    /// Tokens read since the last reset.
    position: usize,
    /// Song time, for the time heads (the first `time_heads` heads).
    ticks: TickTracker,
    periods: Vec<u64>,
    x: Vec<f32>,
    normed: Vec<f32>,
    projected: Vec<f32>,
    attended: Vec<f32>,
    weights: Vec<f32>,
    hidden: Vec<f32>,
    logits: Vec<f32>,
}

/// The tanh form of GELU, which candle's `gelu` uses.
fn gelu(x: f32) -> f32 {
    let inner = std::f32::consts::FRAC_2_SQRT_PI * std::f32::consts::FRAC_1_SQRT_2;
    0.5 * x * (1.0 + (inner * (x + 0.044715 * x * x * x)).tanh())
}

/// Rotate one head's vector to `position`; pairs are `(i, i + half)`.
fn rotate(head: &mut [f32], position: usize, frequencies: &[f32]) {
    let (a, b) = head.split_at_mut(frequencies.len());
    for (i, frequency) in frequencies.iter().enumerate() {
        let (sin, cos) = (position as f32 * frequency).sin_cos();
        let (x, y) = (a[i], b[i]);
        a[i] = x * cos - y * sin;
        b[i] = x * sin + y * cos;
    }
}

/// Rotate one time head's vector to song time `tick`.
fn rotate_time(head: &mut [f32], tick: u64, periods: &[u64]) {
    let (a, b) = head.split_at_mut(periods.len());
    for (i, &period) in periods.iter().enumerate() {
        let (sin, cos) = time_rope::angle(tick, period).sin_cos();
        let (x, y) = (a[i], b[i]);
        a[i] = x * cos - y * sin;
        b[i] = x * sin + y * cos;
    }
}

impl TransformerCpu {
    pub fn load(checkpoint: &Path) -> Result<Self> {
        let config = super::read_config(checkpoint)?;
        let bytes = std::fs::read(checkpoint)
            .with_context(|| format!("reading {}", checkpoint.display()))?;
        Self::from_bytes(&bytes, config)
    }

    /// Build from safetensors bytes and the checkpoint's config (for
    /// embedding with `include_bytes!`).
    pub fn from_bytes(weights: &[u8], config: ModelConfig) -> Result<Self> {
        ensure!(
            config.core == Core::Candle,
            "not a candle transformer config"
        );
        ensure!(
            !config.phase_features,
            "phase features need the candle core"
        );
        ensure!(
            config.head_size.is_multiple_of(2),
            "head_size must be even for RoPE"
        );
        let tensors = SafeTensors::deserialize(weights)?;
        let embed = config.embedding_degree;
        let inner = config.num_heads * config.head_size;
        let context = config.num_tokens;
        let blocks = (0..config.num_layers)
            .map(|layer| {
                let matrix = |name: &str, rows: usize, cols: usize| {
                    tensor(&tensors, &format!("h{layer}.{name}.weight"), &[rows, cols])
                };
                Ok(Block {
                    ln1: LayerNorm::load(&tensors, &format!("h{layer}.ln1"), embed)?,
                    qkv: matrix("qkv", 3 * inner, embed)?,
                    proj: matrix("proj", embed, inner)?,
                    ln2: LayerNorm::load(&tensors, &format!("h{layer}.ln2"), embed)?,
                    fc: matrix("fc", 4 * embed, embed)?,
                    out: matrix("out", embed, 4 * embed)?,
                    snake_alpha: match config.activation {
                        Activation::Gelu => None,
                        Activation::Snake => Some(tensor(
                            &tensors,
                            &format!("h{layer}.snake_alpha"),
                            &[4 * embed],
                        )?),
                    },
                    keys: vec![0.0; context * inner],
                    values: vec![0.0; context * inner],
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let half = config.head_size / 2;
        Ok(Self {
            wte: tensor(&tensors, "wte", &[config.vocab_size, embed])?,
            blocks,
            ln_f: LayerNorm::load(&tensors, "ln_f", embed)?,
            frequencies: (0..half)
                .map(|i| 1.0 / ROPE_BASE.powf(2.0 * i as f32 / config.head_size as f32))
                .collect(),
            position: 0,
            ticks: TickTracker::new(config.codec()?),
            periods: time_rope::periods(half),
            x: vec![0.0; embed],
            normed: vec![0.0; embed],
            projected: vec![0.0; 3 * inner],
            attended: vec![0.0; inner],
            weights: vec![0.0; context],
            hidden: vec![0.0; 4 * embed],
            logits: vec![0.0; config.vocab_size],
            config,
        })
    }

    /// Another model with the same weights and a fresh state, for a voice
    /// that keeps its own state (`embedded::Carry`).
    pub fn fresh_copy(&self) -> Result<Self> {
        let mut copy = Self {
            config: self.config.clone(),
            wte: self.wte.clone(),
            blocks: self.blocks.clone(),
            ln_f: self.ln_f.clone(),
            frequencies: self.frequencies.clone(),
            position: 0,
            ticks: TickTracker::new(self.config.codec()?),
            periods: self.periods.clone(),
            x: self.x.clone(),
            normed: self.normed.clone(),
            projected: self.projected.clone(),
            attended: self.attended.clone(),
            weights: self.weights.clone(),
            hidden: self.hidden.clone(),
            logits: self.logits.clone(),
        };
        copy.reset();
        Ok(copy)
    }

    /// Feed one token and return the next-token logits, without allocating.
    pub fn step(&mut self, token: usize) -> &[f32] {
        let embed = self.config.embedding_degree;
        let head = self.config.head_size;
        let inner = self.config.num_heads * head;
        let context = self.config.num_tokens;
        let scale = 1.0 / (head as f32).sqrt();
        let token = token.min(self.config.vocab_size - 1);
        let slot = self.position % context;
        let cached = (self.position + 1).min(context);
        let tick = self.ticks.push(token);
        let time_dims = self.config.time_heads * head;

        self.x
            .copy_from_slice(&self.wte[token * embed..(token + 1) * embed]);
        for block in &mut self.blocks {
            block.ln1.apply(&self.x, &mut self.normed);
            self.projected.fill(0.0);
            add_matvec(&mut self.projected, &block.qkv, &self.normed);
            let (queries, rest) = self.projected.split_at_mut(inner);
            let (keys, values) = rest.split_at_mut(inner);
            for h in (0..inner).step_by(head) {
                if h < time_dims {
                    rotate_time(&mut queries[h..h + head], tick, &self.periods);
                    rotate_time(&mut keys[h..h + head], tick, &self.periods);
                } else {
                    rotate(&mut queries[h..h + head], self.position, &self.frequencies);
                    rotate(&mut keys[h..h + head], self.position, &self.frequencies);
                }
            }
            block.keys[slot * inner..(slot + 1) * inner].copy_from_slice(keys);
            block.values[slot * inner..(slot + 1) * inner].copy_from_slice(values);

            self.attended.fill(0.0);
            for h in (0..inner).step_by(head) {
                let weights = &mut self.weights[..cached];
                let query = &queries[h..h + head];
                let mut highest = f32::NEG_INFINITY;
                for (row, weight) in weights.iter_mut().enumerate() {
                    let key = &block.keys[row * inner + h..row * inner + h + head];
                    *weight = scale * query.iter().zip(key).map(|(q, k)| q * k).sum::<f32>();
                    highest = highest.max(*weight);
                }
                let mut total = 0.0;
                for weight in weights.iter_mut() {
                    *weight = (*weight - highest).exp();
                    total += *weight;
                }
                let attended = &mut self.attended[h..h + head];
                for (row, weight) in weights.iter().enumerate() {
                    let value = &block.values[row * inner + h..row * inner + h + head];
                    for (o, v) in attended.iter_mut().zip(value) {
                        *o += weight / total * v;
                    }
                }
            }
            add_matvec(&mut self.x, &block.proj, &self.attended);

            block.ln2.apply(&self.x, &mut self.normed);
            self.hidden.fill(0.0);
            add_matvec(&mut self.hidden, &block.fc, &self.normed);
            match &block.snake_alpha {
                None => self.hidden.iter_mut().for_each(|h| *h = gelu(*h)),
                Some(alpha) => {
                    for (h, a) in self.hidden.iter_mut().zip(alpha) {
                        *h += (*h * a).sin().powi(2) / (a + 1e-9);
                    }
                }
            }
            add_matvec(&mut self.x, &block.out, &self.hidden);
        }
        self.position += 1;
        self.ln_f.apply(&self.x, &mut self.normed);
        self.logits.fill(0.0);
        add_matvec(&mut self.logits, &self.wte, &self.normed);
        &self.logits
    }
}

impl LanguageModel for TransformerCpu {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Over the last `num_tokens` tokens, as in training.
    fn next_logits(&mut self, tokens: &[usize]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "no tokens");
        self.reset();
        let start = tokens.len().saturating_sub(self.config.num_tokens);
        for &token in &tokens[start..tokens.len() - 1] {
            self.step(token);
        }
        Ok(self.step(tokens[tokens.len() - 1]).to_vec())
    }
}

impl IncrementalModel for TransformerCpu {
    fn reset(&mut self) {
        self.position = 0;
        self.ticks.reset();
    }

    fn push(&mut self, token: usize) -> Result<Vec<f32>> {
        Ok(self.step(token).to_vec())
    }
}

#[cfg(all(test, feature = "candle"))]
mod tests {
    use super::*;
    use crate::codec::CodecSpec;
    use crate::nn::candle::CandleGpt;

    /// A groove long enough to pass the context, so song time moves.
    fn groove(config: &ModelConfig) -> Vec<usize> {
        let notes: Vec<crate::midi::Note> = (0..24u32)
            .map(|i| crate::midi::Note {
                onset: i * 48,
                pitch: [36, 42, 38, 42][i as usize % 4],
                duration: 24,
                velocity: 90,
            })
            .collect();
        config.codec().unwrap().encode(&notes)
    }

    fn check_against_candle(activation: Activation) {
        check_against_candle_with(activation, 0);
    }

    fn check_against_candle_with(activation: Activation, time_heads: usize) {
        let config = ModelConfig {
            embedding_degree: 16,
            num_tokens: 12,
            num_layers: 2,
            num_heads: 2,
            head_size: 8,
            core: Core::Candle,
            activation,
            time_heads,
            ..ModelConfig::for_codec(CodecSpec::default()).unwrap()
        };
        let tokens = groove(&config);
        assert!(tokens.len() > 40);
        let mut reference = CandleGpt::new(&config).unwrap();
        let dir = std::env::temp_dir().join(format!(
            "sp-midi-transformer-cpu-{activation:?}-{time_heads}-{}",
            std::process::id()
        ));
        let path = dir.join("model.safetensors");
        reference.save(&path).unwrap();
        let mut cpu = TransformerCpu::load(&path).unwrap();
        // Well past the context, so the sliding cache is covered, and twice,
        // so a reset is too.
        for _ in 0..2 {
            reference.reset();
            cpu.reset();
            for (i, &token) in tokens.iter().enumerate() {
                let a = reference.push(token).unwrap();
                let b = cpu.push(token).unwrap();
                let worst = a
                    .iter()
                    .zip(&b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                assert!(worst < 1e-4, "token {i}: max difference {worst}");
            }
        }
        std::fs::remove_dir_all(dir).ok();
    }

    /// Streaming past the context gives what a fresh pass over the tokens kept
    /// at the last rebuild gives.
    #[test]
    fn refreshed_streams_stay_within_the_context() {
        let config = ModelConfig {
            embedding_degree: 16,
            num_tokens: 12,
            num_layers: 2,
            num_heads: 2,
            head_size: 8,
            core: Core::Candle,
            ..ModelConfig::for_codec(CodecSpec::default()).unwrap()
        };
        let dir = std::env::temp_dir().join(format!("sp-midi-refresh-{}", std::process::id()));
        let path = dir.join("model.safetensors");
        CandleGpt::new(&config).unwrap().save(&path).unwrap();
        let mut fresh = TransformerCpu::load(&path).unwrap();
        let mut stream = crate::nn::Refreshed::new(TransformerCpu::load(&path).unwrap());
        let tokens: Vec<usize> = (0..50).map(|i| (i * 37) % config.vocab_size).collect();
        let mut start = 0;
        for at in 0..tokens.len() {
            // A full window of 12 is rebuilt from its last 6 tokens.
            if at - start == 12 {
                start = at - 6;
            }
            let streamed = stream.push(tokens[at]).unwrap();
            let expected = fresh.next_logits(&tokens[start..=at]).unwrap();
            for (a, b) in streamed.iter().zip(&expected) {
                assert!((a - b).abs() < 1e-5, "differs at token {at}");
            }
        }
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn matches_the_candle_transformer() {
        check_against_candle(Activation::Gelu);
    }

    #[test]
    fn matches_the_candle_transformer_with_time_heads() {
        check_against_candle_with(Activation::Gelu, 1);
        check_against_candle_with(Activation::Gelu, 2);
    }

    #[test]
    fn matches_the_candle_transformer_with_snake() {
        check_against_candle(Activation::Snake);
    }
}
