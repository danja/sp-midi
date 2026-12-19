//! LSTM inference in plain Rust: no candle, no allocation per token. Reads
//! the same `.safetensors` checkpoint the candle LSTM (`lstm.rs`) trains, and
//! a test checks both give the same logits.
//!
//! This is the shape an LSTM would take in the plugin, which builds without
//! candle: about 2 · (4·hidden·(input + hidden) + vocab·hidden) multiply-adds
//! per token, a fixed state of `2 · layers · hidden` floats, and no window or
//! cache that grows.

use anyhow::{ensure, Context, Result};
use safetensors::{Dtype, SafeTensors};
use std::path::Path;

use super::{Core, IncrementalModel, LanguageModel};
use crate::model::ModelConfig;

/// Hidden units for a config (`hidden_size`, or 2 × embedding when 0). Same
/// rule as the candle LSTM.
pub fn hidden_units(config: &ModelConfig) -> usize {
    if config.hidden_size == 0 {
        2 * config.embedding_degree
    } else {
        config.hidden_size
    }
}

#[derive(Clone)]
struct Layer {
    input: usize,
    /// `(4·hidden, input)` row-major, gates i, f, g, o.
    w_ih: Vec<f32>,
    /// `(4·hidden, hidden)` row-major.
    w_hh: Vec<f32>,
    /// Trained bias with the constant +1 forget-gate offset folded in.
    bias: Vec<f32>,
    h: Vec<f32>,
    c: Vec<f32>,
}

#[derive(Clone)]
pub struct LstmCpu {
    config: ModelConfig,
    hidden: usize,
    embed: usize,
    /// `(vocab, embed)` row-major.
    embedding: Vec<f32>,
    layers: Vec<Layer>,
    /// `(vocab, hidden)` row-major.
    head: Vec<f32>,
    gates: Vec<f32>,
    input: Vec<f32>,
    logits: Vec<f32>,
}

pub(super) fn tensor(tensors: &SafeTensors, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let view = tensors
        .tensor(name)
        .with_context(|| format!("missing tensor {name}"))?;
    ensure!(view.dtype() == Dtype::F32, "{name} is not f32");
    ensure!(
        view.shape() == shape,
        "{name} has shape {:?}, expected {shape:?}",
        view.shape()
    );
    Ok(view
        .data()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `out[r] += Σ_k m[r, k] · v[k]` for a row-major `(rows, v.len())` matrix.
pub(super) fn add_matvec(out: &mut [f32], m: &[f32], v: &[f32]) {
    let cols = v.len();
    for (row, o) in out.iter_mut().enumerate() {
        let weights = &m[row * cols..(row + 1) * cols];
        *o += weights.iter().zip(v).map(|(w, x)| w * x).sum::<f32>();
    }
}

impl LstmCpu {
    pub fn load(checkpoint: &Path) -> Result<Self> {
        let config = super::read_config(checkpoint)?;
        let bytes = std::fs::read(checkpoint)
            .with_context(|| format!("reading {}", checkpoint.display()))?;
        Self::from_bytes(&bytes, config)
    }

    /// Build from safetensors bytes and the checkpoint's config (for
    /// embedding with `include_bytes!`).
    pub fn from_bytes(weights: &[u8], config: ModelConfig) -> Result<Self> {
        ensure!(config.core == Core::Lstm, "not an LSTM config");
        let tensors = SafeTensors::deserialize(weights)?;
        let (vocab, embed, hidden) = (
            config.vocab_size,
            config.embedding_degree,
            hidden_units(&config),
        );
        let embedding = tensor(&tensors, "embedding", &[vocab, embed])?;
        let layers = (0..config.num_layers)
            .map(|layer| {
                let input = if layer == 0 { embed } else { hidden };
                let mut bias = tensor(&tensors, &format!("lstm{layer}.bias"), &[4 * hidden])?;
                for b in &mut bias[hidden..2 * hidden] {
                    *b += 1.0;
                }
                Ok(Layer {
                    input,
                    w_ih: tensor(&tensors, &format!("lstm{layer}.w_ih"), &[4 * hidden, input])?,
                    w_hh: tensor(
                        &tensors,
                        &format!("lstm{layer}.w_hh"),
                        &[4 * hidden, hidden],
                    )?,
                    bias,
                    h: vec![0.0; hidden],
                    c: vec![0.0; hidden],
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let head = tensor(&tensors, "head", &[vocab, hidden])?;
        Ok(Self {
            config,
            hidden,
            embed,
            embedding,
            layers,
            head,
            gates: vec![0.0; 4 * hidden],
            input: vec![0.0; embed.max(hidden)],
            logits: vec![0.0; vocab],
        })
    }

    /// Feed one token and return the next-token logits, without allocating.
    pub fn step(&mut self, token: usize) -> &[f32] {
        let token = token.min(self.config.vocab_size - 1);
        let hidden = self.hidden;
        self.input[..self.embed]
            .copy_from_slice(&self.embedding[token * self.embed..(token + 1) * self.embed]);
        for layer in &mut self.layers {
            self.gates.copy_from_slice(&layer.bias);
            add_matvec(&mut self.gates, &layer.w_ih, &self.input[..layer.input]);
            add_matvec(&mut self.gates, &layer.w_hh, &layer.h);
            for u in 0..hidden {
                let i = sigmoid(self.gates[u]);
                let f = sigmoid(self.gates[hidden + u]);
                let g = self.gates[2 * hidden + u].tanh();
                let o = sigmoid(self.gates[3 * hidden + u]);
                layer.c[u] = f * layer.c[u] + i * g;
                layer.h[u] = o * layer.c[u].tanh();
            }
            self.input[..hidden].copy_from_slice(&layer.h);
        }
        self.logits.fill(0.0);
        add_matvec(&mut self.logits, &self.head, &self.input[..hidden]);
        &self.logits
    }

    fn reset_state(&mut self) {
        for layer in &mut self.layers {
            layer.h.fill(0.0);
            layer.c.fill(0.0);
        }
    }
}

impl LanguageModel for LstmCpu {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// From a zero state over the last `num_tokens` tokens, as in training.
    fn next_logits(&mut self, tokens: &[usize]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "no tokens");
        self.reset_state();
        let start = tokens.len().saturating_sub(self.config.num_tokens);
        for &token in &tokens[start..tokens.len() - 1] {
            self.step(token);
        }
        Ok(self.step(tokens[tokens.len() - 1]).to_vec())
    }
}

impl IncrementalModel for LstmCpu {
    fn reset(&mut self) {
        self.reset_state();
    }

    fn push(&mut self, token: usize) -> Result<Vec<f32>> {
        Ok(self.step(token).to_vec())
    }
}

#[cfg(all(test, feature = "candle"))]
mod tests {
    use super::*;
    use crate::codec::CodecSpec;
    use crate::nn::lstm::LstmLm;

    #[test]
    fn matches_the_candle_lstm() {
        let config = ModelConfig {
            embedding_degree: 16,
            hidden_size: 24,
            num_tokens: 12,
            num_layers: 2,
            num_heads: 2,
            head_size: 8,
            core: Core::Lstm,
            ..ModelConfig::for_codec(CodecSpec::default()).unwrap()
        };
        let mut reference = LstmLm::new(&config).unwrap();
        let dir = std::env::temp_dir().join(format!("sp-midi-lstm-cpu-{}", std::process::id()));
        let path = dir.join("model.safetensors");
        reference.save(&path).unwrap();
        let mut cpu = LstmCpu::load(&path).unwrap();
        let tokens = [0, 5, 9, 140, 3, 17, 42, 42, 7, 166, 1, 0];
        reference.reset();
        cpu.reset();
        for &t in &tokens {
            let a = reference.push(t).unwrap();
            let b = cpu.push(t).unwrap();
            let worst = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(worst < 1e-4, "token {t}: max difference {worst}");
        }
        std::fs::remove_dir_all(dir).ok();
    }
}
