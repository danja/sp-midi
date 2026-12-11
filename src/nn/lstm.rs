//! LSTM core on candle, for comparison with the transformer and as a
//! candidate for the plugin.
//!
//! An LSTM carries its context as a fixed-size state (`h`, `c` per layer)
//! instead of a window of keys and values, so each new token costs the same
//! whatever came before, memory doesn't grow, and in principle it can remember
//! further back than a 64-token window. Inference is a few matrix-vector
//! products per token, simple enough to hand-write without candle.
//!
//! Shape from `ModelConfig`: token embedding of `embedding_degree`,
//! `num_layers` LSTM layers of `hidden_size` units (0 means 2 × the
//! embedding), and a linear head to the vocabulary. Training uses the shared
//! window sampler (`candle_train`), so each window starts from a zero state
//! (truncated backprop through `num_tokens` steps); streaming keeps the state
//! going.
//!
//! The cell is written from plain tensor ops (sigmoid as `1 / (1 + e^-x)`),
//! not candle_nn's fused kernels, after `LayerNorm` showed those can lack a
//! backward pass. The input projection is one matmul for the whole window;
//! only the recurrent part loops over time.

use anyhow::{ensure, Context, Result};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{loss::cross_entropy, Init, Linear, VarBuilder, VarMap};
use std::fs;
use std::path::Path;

use super::candle_train::{self, CandleTrainable};
use super::{config_path, Core, IncrementalModel, LanguageModel};
use crate::model::ModelConfig;
use crate::train::{EvaluateOptions, TrainOptions};

pub use super::lstm_cpu::hidden_units;

struct Layer {
    /// Input weights, `(4·hidden, input)`, gates in order i, f, g, o.
    w_ih: Tensor,
    /// Recurrent weights, `(4·hidden, hidden)`.
    w_hh: Tensor,
    /// Trainable bias, `(4·hidden)`, initialised to 0.
    bias: Tensor,
    /// Constant +1 on the forget gate, added on every pass. (Folding it into
    /// the bias at construction would make a copy that training and loading
    /// never update.)
    forget_offset: Tensor,
}

pub struct LstmLm {
    config: ModelConfig,
    varmap: VarMap,
    device: Device,
    hidden: usize,
    embedding: Tensor,
    layers: Vec<Layer>,
    head: Linear,
    /// Streaming state: `(h, c)` per layer, each `(1, hidden)`.
    state: Vec<(Tensor, Tensor)>,
}

fn sigmoid(x: &Tensor) -> Result<Tensor> {
    Ok(((x.neg()?.exp()? + 1.0)?).recip()?)
}

impl LstmLm {
    pub fn new(config: &ModelConfig) -> Result<Self> {
        Self::new_on(config, &Device::Cpu)
    }

    pub fn new_on(config: &ModelConfig, device: &Device) -> Result<Self> {
        let mut config = config.clone();
        config.core = Core::Lstm;
        config.validate()?;
        ensure!(
            !config.phase_features && config.activation == super::Activation::Gelu,
            "the LSTM core supports neither --phase nor --activation"
        );
        let device = device.clone();
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let embed = config.embedding_degree;
        let hidden = hidden_units(&config);
        let randn = |stdev: f64| Init::Randn { mean: 0.0, stdev };

        // N(0, 1) as usual for embeddings. With no normalisation layer, a
        // 0.1 scale left the input signal so faint that training settled on
        // token frequencies and never used the input.
        let embedding = vb.get_with_hints((config.vocab_size, embed), "embedding", randn(1.0))?;
        let layers = (0..config.num_layers)
            .map(|layer| {
                let vb = vb.pp(format!("lstm{layer}"));
                let input = if layer == 0 { embed } else { hidden };
                // Uniform-ish scale 1/sqrt(hidden), the usual LSTM init.
                let scale = 1.0 / (hidden as f64).sqrt();
                let mut bias = vec![0f32; 4 * hidden];
                bias[hidden..2 * hidden].fill(1.0); // forget gate
                Ok(Layer {
                    w_ih: vb.get_with_hints((4 * hidden, input), "w_ih", randn(scale))?,
                    w_hh: vb.get_with_hints((4 * hidden, hidden), "w_hh", randn(scale))?,
                    bias: vb.get_with_hints(4 * hidden, "bias", Init::Const(0.0))?,
                    forget_offset: Tensor::from_vec(bias, 4 * hidden, &device)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        // 1/sqrt(hidden), like the LSTM weights. At 0.02 the head shrank the
        // gradient reaching the LSTM and learning crawled.
        let head_weight = vb.get_with_hints(
            (config.vocab_size, hidden),
            "head",
            randn(1.0 / (hidden as f64).sqrt()),
        )?;
        let head = Linear::new(head_weight, None);
        let mut model = Self {
            config,
            varmap,
            device,
            hidden,
            embedding,
            layers,
            head,
            state: Vec::new(),
        };
        model.reset_state()?;
        Ok(model)
    }

    pub fn load(checkpoint: &Path) -> Result<Self> {
        Self::load_on(checkpoint, &Device::Cpu)
    }

    pub fn load_on(checkpoint: &Path, device: &Device) -> Result<Self> {
        let config = super::read_config(checkpoint)?;
        ensure!(
            config.core == Core::Lstm,
            "{} is not an LSTM checkpoint",
            checkpoint.display()
        );
        let mut model = Self::new_on(&config, device)?;
        model
            .varmap
            .load(checkpoint)
            .with_context(|| format!("loading {}", checkpoint.display()))?;
        model.reset_state()?;
        Ok(model)
    }

    pub fn save(&self, checkpoint: &Path) -> Result<()> {
        if let Some(parent) = checkpoint.parent() {
            fs::create_dir_all(parent)?;
        }
        self.varmap.save(checkpoint)?;
        fs::write(
            config_path(checkpoint),
            serde_json::to_string_pretty(&self.config)?,
        )?;
        Ok(())
    }

    fn reset_state(&mut self) -> Result<()> {
        let zeros = Tensor::zeros((1, self.hidden), DType::F32, &self.device)?;
        self.state = vec![(zeros.clone(), zeros); self.layers.len()];
        Ok(())
    }

    /// Effective bias: the trainable part plus the forget-gate offset.
    fn bias(&self, layer: usize) -> Result<Tensor> {
        let layer = &self.layers[layer];
        Ok(layer.bias.broadcast_add(&layer.forget_offset)?)
    }

    /// One LSTM step for a batch: `x` is `(batch, 4·hidden)` already
    /// projected from the input; returns new `(h, c)`.
    fn cell(
        &self,
        layer: usize,
        x_proj: &Tensor,
        h: &Tensor,
        c: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let hidden = self.hidden;
        let gates = (x_proj + h.matmul(&self.layers[layer].w_hh.t()?)?)?;
        let i = sigmoid(&gates.narrow(1, 0, hidden)?)?;
        let f = sigmoid(&gates.narrow(1, hidden, hidden)?)?;
        let g = gates.narrow(1, 2 * hidden, hidden)?.tanh()?;
        let o = sigmoid(&gates.narrow(1, 3 * hidden, hidden)?)?;
        let c = ((f * c)? + (i * g)?)?;
        let h = (o * c.tanh()?)?;
        Ok((h, c))
    }

    /// Logits `(batch, time, vocab)` from a zero state.
    fn forward(&self, ids: &Tensor) -> Result<Tensor> {
        let (batch, time) = ids.dims2()?;
        let embed = self.config.embedding_degree;
        let mut x = self
            .embedding
            .index_select(&ids.flatten_all()?, 0)?
            .reshape((batch, time, embed))?;
        for layer in 0..self.layers.len() {
            let input = x.dim(2)?;
            // All input projections at once: (batch·time, 4·hidden).
            let proj = x
                .reshape((batch * time, input))?
                .matmul(&self.layers[layer].w_ih.t()?)?
                .broadcast_add(&self.bias(layer)?)?
                .reshape((batch, time, 4 * self.hidden))?;
            let mut h = Tensor::zeros((batch, self.hidden), DType::F32, &self.device)?;
            let mut c = h.clone();
            let mut outputs = Vec::with_capacity(time);
            for t in 0..time {
                let step = proj.narrow(1, t, 1)?.squeeze(1)?;
                let (nh, nc) = self.cell(layer, &step, &h, &c)?;
                h = nh;
                c = nc;
                outputs.push(h.clone());
            }
            x = Tensor::stack(&outputs, 1)?;
        }
        Ok(self.head.forward(&x)?)
    }

    fn ids(&self, tokens: &[usize], batch: usize) -> Result<Tensor> {
        let ids: Vec<u32> = tokens.iter().map(|&t| t as u32).collect();
        Ok(Tensor::from_vec(
            ids,
            (batch, tokens.len() / batch),
            &self.device,
        )?)
    }
}

impl CandleTrainable for LstmLm {
    fn create(config: &ModelConfig, device: &Device) -> Result<Self> {
        Self::new_on(config, device)
    }

    fn load(checkpoint: &Path, device: &Device) -> Result<Self> {
        LstmLm::load_on(checkpoint, device)
    }

    fn save(&self, checkpoint: &Path) -> Result<()> {
        LstmLm::save(self, checkpoint)
    }

    fn model_config(&self) -> &ModelConfig {
        &self.config
    }

    fn vars(&self) -> Vec<candle_core::Var> {
        self.varmap.all_vars()
    }

    fn loss(
        &mut self,
        inputs: &[usize],
        _ticks: &[u64],
        targets: &[usize],
        batch: usize,
    ) -> Result<Tensor> {
        let logits = self.forward(&self.ids(inputs, batch)?)?;
        let targets = self.ids(targets, batch)?.flatten_all()?;
        Ok(cross_entropy(
            &logits.reshape(((), self.config.vocab_size))?,
            &targets,
        )?)
    }
}

impl LanguageModel for LstmLm {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// From a zero state over the last `num_tokens` tokens, as in training.
    fn next_logits(&mut self, tokens: &[usize]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "no tokens");
        let window = &tokens[tokens.len().saturating_sub(self.config.num_tokens)..];
        let logits = self.forward(&self.ids(window, 1)?)?;
        let time = logits.dim(1)?;
        Ok(logits.narrow(1, time - 1, 1)?.flatten_all()?.to_vec1()?)
    }
}

impl IncrementalModel for LstmLm {
    fn reset(&mut self) {
        self.reset_state().expect("zero state");
    }

    /// One token through every layer, keeping the state. Constant cost.
    fn push(&mut self, token: usize) -> Result<Vec<f32>> {
        let mut x = self
            .embedding
            .index_select(&Tensor::from_vec(vec![token as u32], 1, &self.device)?, 0)?;
        for layer in 0..self.layers.len() {
            let proj = x
                .matmul(&self.layers[layer].w_ih.t()?)?
                .broadcast_add(&self.bias(layer)?)?;
            let (h, c) = self.state[layer].clone();
            let (h, c) = self.cell(layer, &proj, &h, &c)?;
            self.state[layer] = (h.clone(), c);
            x = h;
        }
        Ok(self.head.forward(&x)?.flatten_all()?.to_vec1()?)
    }
}

/// Train (or resume) an LSTM; see [`candle_train::train`].
pub fn train(config: &ModelConfig, options: &TrainOptions) -> Result<()> {
    candle_train::train::<LstmLm>(config, options)
}

/// Held-out loss of an LSTM checkpoint.
pub fn evaluate_loss(options: &EvaluateOptions) -> Result<()> {
    candle_train::evaluate_loss::<LstmLm>(options)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::CodecSpec;
    use candle_nn::{AdamW, Optimizer, ParamsAdamW};
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    fn tiny() -> ModelConfig {
        ModelConfig {
            embedding_degree: 16,
            hidden_size: 24,
            num_tokens: 12,
            num_layers: 2,
            num_heads: 2,
            head_size: 8,
            core: Core::Lstm,
            ..ModelConfig::for_codec(CodecSpec::default()).unwrap()
        }
    }

    fn close(a: &[f32], b: &[f32]) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-4)
    }

    #[test]
    fn streaming_matches_the_full_forward_pass() {
        let mut model = LstmLm::new(&tiny()).unwrap();
        let tokens = [0, 5, 9, 140, 3, 17, 42, 42, 7];
        let full = model.next_logits(&tokens).unwrap();
        model.reset();
        let mut step = Vec::new();
        for &t in &tokens {
            step = model.push(t).unwrap();
        }
        assert!(close(&full, &step));
    }

    #[test]
    fn every_parameter_trains_and_it_learns_a_sequence() {
        let config = tiny();
        let mut model = LstmLm::new(&config).unwrap();
        let snapshot = |m: &LstmLm| -> Vec<f32> {
            m.vars()
                .iter()
                .map(|v| v.as_tensor().sum_all().unwrap().to_scalar::<f32>().unwrap())
                .collect()
        };
        let before = snapshot(&model);
        let mut optimizer = AdamW::new(
            model.vars(),
            ParamsAdamW {
                lr: 0.01,
                ..ParamsAdamW::default()
            },
        )
        .unwrap();
        let pattern: Vec<u16> = [10, 20, 30, 40, 50].repeat(20);
        let mut rng = StdRng::seed_from_u64(1);
        let mut last = f32::MAX;
        for _ in 0..120 {
            let (x, t, y) =
                candle_train::sample_windows(&pattern, &[], 4, config.num_tokens, &mut rng);
            let loss = model.loss(&x, &t, &y, 4).unwrap();
            optimizer.backward_step(&loss).unwrap();
            last = loss.to_scalar::<f32>().unwrap();
        }
        let after = snapshot(&model);
        for (index, (a, b)) in before.iter().zip(&after).enumerate() {
            assert!((a - b).abs() > 1e-6, "parameter {index} did not train");
        }
        assert!(last < 0.5, "loss {last}");

        let dir = std::env::temp_dir().join(format!("sp-midi-lstm-{}", std::process::id()));
        let path = dir.join("model.safetensors");
        model.save(&path).unwrap();
        let mut loaded = LstmLm::load(&path).unwrap();
        let prompt = [10, 20, 30];
        assert!(close(
            &model.next_logits(&prompt).unwrap(),
            &loaded.next_logits(&prompt).unwrap()
        ));
        fs::remove_dir_all(dir).ok();
    }
}
